"""The unlensed TT, TE and EE power spectra against CLASS, and the time of their batched solve.

The tests run :func:`solve_cmb` for the same cosmologies as
``test_matter_power_spectrum_matches_class`` (one, and a batch of 128 nearby
flat LCDM models): the perturbation solve on modax's Rodas5P kernel over the
CMB wave modes, with the sources evaluated in the kernel, then the batched
line-of-sight projection and the ``C_l`` quadrature, on the default grid. Each
cosmology meets its own CLASS reference, run with CLASS's recfast and no
reionization. The cosmologies here have ``z_re = 0``, and
``tests/test_reionization.py`` checks the spectra with reionization. TT must
lie within :data:`DL_GATE`, EE and TE within :data:`POL_GATE`. TE crosses
zero, so its error counts against ``sqrt(TT EE)`` everywhere and against TE
itself where the two are well correlated.

One internal check backs that up: the projection must reproduce
the analytic transfer functions of a delta-like source, ``Theta_l(k) = j_l(k
chi_rec) + j_l''(k chi_rec)`` from the temperature rows and ``sqrt((l+2)!/(l-2)!)
j_l / x^2`` from the E-mode row, which pins the Bessel tables, their derivative
recurrences and the ``tau`` quadrature independently of any cosmology.

The benchmark times one call of :func:`solve_cmb` at
both batch sizes on a *fresh* batch. The warm-up round runs a distinct batch of
the same shape, so the timed round finds the kernels and JAX programs compiled
but nothing of its own cosmologies cached. It pays what an iteration of an
inference loop pays: the RECFAST thermodynamics, the device tables, the
perturbation solve and the projection. It waits for the device: the call
returns JAX arrays as soon as the launches are queued, so the wall time of the
call alone would be the host's dispatch, not the solve.

A second timing (``test_power_spectra_successive_batches``) is the
inference loop's pattern: one compile, then batch after batch of 128 fresh
cosmologies, each paying its thermodynamics solve and table copy but never a
kernel compilation. It issues four such batches back to back, waits once at
the end, and holds them to four times one fresh batch, with modax's
kernel-build counter checked to be unchanged.

The derivatives of the three spectra with respect to the five background
densities (:func:`solve_cmb` of cosmologies ``replace`` sets them in, the CMB counterpart of
``matter_power_spectrum_jax``) meet central differences and a timing in both
layouts of the sensitivity system, as ``test_matter_power_spectrum_derivatives``
does for ``P(k)``.
"""

import numpy as np
import pytest
from cosmologies import (
    BATCH_SIZE_CASES,
    DENSITY_NAMES,
    REFERENCE_COSMOLOGY,
    _perturbed_cosmologies,
    _successive_batches,
    _wall_time,
    _warmup_cosmologies,
    cosmologies_of,
)

# Multipoles spanning the Sachs-Wolfe plateau, the acoustic peaks and the onset
# of Silk damping.
TT_ELLS = np.asarray(
    [2, 10, 20, 40, 80, 120, 180, 240, 320, 500, 800, 1200], dtype=np.int64
)

DL_GATE = 5.0e-3
"""Relative gate on the TT ``D_l``."""

# TE at l = 30 of the latest reionization sits at 2.02e-2.
POL_GATE = 2.2e-2
"""Gate on EE (relative) and on TE: against ``sqrt(TT EE)`` at every multipole, and
relative to TE itself where ``|TE| > TE_CORRELATION_MIN sqrt(TT EE)``."""

TE_CORRELATION_MIN = 0.3

SPECTRUM_NAMES = ("TT", "TE", "EE")

# Batches of 128-cosmology spectra issued in sequence by
# ``test_power_spectra_successive_batches``, the cosmologies of each batch
# checked against CLASS, and how far past ``SUCCESSIVE_BATCHES`` fresh single
# batches the sequence may run. A fresh batch is dominated by its
# thermodynamics solve and host table work, whose wall time is less steady
# than the kernel's; a recompile would add ~45 s, far outside the tolerance.
SUCCESSIVE_BATCHES = 4
SUCCESSIVE_BATCH_SIZE = 128
SUCCESSIVE_CLASS_CHECKS = 4
SUCCESSIVE_TOLERANCE = 0.25

# Gate on dD_l/d(density) as a fraction of the derivative's largest value over
# the multipoles; see ``test_power_spectra_derivatives``. The central
# differences carry the solve's noise: the worst entry measured 1.2e-3 to
# 2.2e-3 over rounding-level changes of the cosmology, and a steady 2.15e-3
# since the solve runs in the scale factor. From then until 2026-11-19 the
# test stopped at the first density, omega_g: a kink in the resampling
# (transfer.RESAMPLE_STENCIL) and an aliased k quadrature left omega_c and
# omega_b 5 to 10 percent off.
# Since 2026-11-25 the background is solved apart and its sensitivities reach the
# perturbations through the cubic between its nodes. The solve's single-precision rounding,
# 1e-5 of D_l, is the floor of any finite difference, so the gate is the difference's noise.
CL_DERIV_GATE = 3.0e-2

# Relative step of the central differences of ``test_power_spectra_derivatives``.
# The difference carries the solve's rounding, 1e-5 of ``D_l``, over ``2 step``,
# so the step is 1e-2.
FD_STEP = 1.0e-2
CONVERGED = {"rtol": 1.0e-6, "atol": 1.0e-6, "max_steps": 200_000}
"""The solver settings of the converged central differences that the sensitivities meet."""

# A central difference is only checked where the change it measures,
# ``2 step |dD_l/d(density)|``, exceeds this fraction of ``D_l``: a hundred
# times the solve's rounding in ``D_l``, so what remains is a derivative and not the
# noise (the dark-energy density moves EE and TE, which have no late-time
# source without reionization, by at most 1e-6 of themselves at the step).
FD_RESOLVABLE = 1.0e-3
CL_SECOND_DERIV_GATE = 2.0e-2  # of each spectrum's largest second derivative

# CLASS truncates its own line-of-sight k-integration at k_max ~ 2.4 l_max / tau0,
# so l_max_scalars must sit well above the multipoles under test or CLASS itself
# is the inaccurate side of the comparison.
CLASS_LMAX = 2500


def _cuda_available() -> bool:
    """Whether a kernel can launch here: numba-CUDA sees a GPU, or modax compiles for the CPU."""
    try:
        from modax import device

        return bool(device.available())
    # Any failure, a missing driver or a broken import, means no kernel tests.
    except Exception:  # noqa: BLE001
        return False


def _class_massive_neutrinos(param):
    """CLASS's ncdm settings for a cosmology's ``N_mnu`` degenerate species of mass ``m_nu``.

    DISCO-EB's massive species have exactly ``T_nu = (4/11)^(1/3) T_cmb`` (its
    ``omega_nu_flavour`` and ``amnu``), so CLASS gets that ``T_ncdm`` rather
    than its default 0.71611, which folds the 3.046 correction into the
    temperature. ``N_eff`` is the massless count in both codes.
    """

    if not param.get("N_mnu", 0):
        return {"N_ncdm": 0}
    return {
        "N_ncdm": 1,
        "deg_ncdm": param["N_mnu"],
        "m_ncdm": param["m_nu"],
        "T_ncdm": (4.0 / 11.0) ** (1.0 / 3.0),
    }


def _class_unlensed(param, ells):
    """Return CLASS unlensed scalar ``D_ell`` in ``muK^2`` at ``ells``, a dict over ``tt, te, ee``."""

    Class = pytest.importorskip("classy").Class
    h = param["H_0"] / 100.0
    cosmo = Class()
    cosmo.set(
        {
            "output": "tCl,pCl",
            "modes": "s",
            "lensing": "no",
            "l_max_scalars": CLASS_LMAX,
            "h": h,
            "omega_b": param["Omega_b"] * h**2,
            "omega_cdm": (param["Omega_m"] - param["Omega_b"]) * h**2,
            "A_s": param["A_s"],
            "n_s": param["n_s"],
            "k_pivot": param["k_p"],
            "T_cmb": param["T_cmb"],
            "YHe": param["Y_He"],
            "N_ur": param["N_eff"],
            "Omega_k": 0.0,
            "recombination": "recfast",
            "reio_parametrization": "reio_none",
            **_class_massive_neutrinos(param),
        }
    )
    try:
        cosmo.compute()
        raw = cosmo.raw_cl(int(np.max(ells)) + 1)
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()
    ell = raw["ell"]
    norm = (param["T_cmb"] * 1.0e6) ** 2
    factor = ell * (ell + 1.0) * norm / (2.0 * np.pi)
    ells = np.asarray(ells, dtype=np.int64)
    return {name: (raw[name] * factor)[ells] for name in ("tt", "te", "ee")}


def _assert_matches_class(dl_ours, dl_class, ells, who=lambda i: f"cosmology {i}"):
    """Gate a batch's ``D_ell`` (a ``Spectra`` of ``(n_c, n_ell)``) against its CLASS references.

    ``dl_class`` is one :func:`_class_unlensed` dict per cosmology, and
    ``who`` names cosmology ``i`` in the failure message.
    """

    tt_c, te_c, ee_c = (
        np.stack([d[name] for d in dl_class]) for name in ("tt", "te", "ee")
    )
    tt, te, ee = (np.asarray(s) for s in dl_ours)
    assert tt.shape == te.shape == ee.shape == tt_c.shape
    assert np.isfinite(tt).all() and np.isfinite(te).all() and np.isfinite(ee).all()

    def gate(err, limit, name):
        i, j = np.unravel_index(np.argmax(err), err.shape)
        assert float(err[i, j]) < limit, (
            f"{name} off by {err[i, j]:.3g} for {who(i)} at l={ells[j]}"
        )

    gate(np.abs(tt / tt_c - 1.0), DL_GATE, "TT D_ell")
    gate(np.abs(ee / ee_c - 1.0), POL_GATE, "EE D_ell")
    scale = np.sqrt(tt_c * ee_c)
    diff = np.abs(te - te_c)
    gate(diff / scale, POL_GATE, "TE D_ell against sqrt(TT EE)")
    correlated = np.abs(te_c) > TE_CORRELATION_MIN * scale
    assert correlated.any(axis=1).all()
    gate(np.where(correlated, diff / np.abs(te_c), 0.0), POL_GATE, "TE D_ell")


def _grid(batch, **kwargs):
    """The grid of every spectrum here, shaped by the batch's first cosmology.

    The tests build it once and pass it as ``grid``, as an inference
    loop would: every batch then shares the operators, each resampled from
    its own conformal times onto the fiducial's distances.
    """

    from discocmb import Grid

    return Grid.from_fiducial(batch[0], **kwargs)


def _at(dl, ells):
    """``(3, n_c, len(ells))``: TT, TE and EE of the :class:`~discocmb.Spectra` ``dl`` at ``ells``."""

    return np.stack([np.asarray(s)[:, ells] for s in dl[:3]])


def test_projection_reproduces_the_bessel_transfer_of_a_delta_source():
    """A unit-normalized narrow source at tau_rec projects to the Bessel kernels at k chi_rec."""

    import jax.numpy as jnp
    from scipy import special

    from discocmb._numerics import curvature_band
    from discocmb.grids._operators import projection_tables
    from discocmb.transfer._projection import project
    from discocmb.transfer._resample import resample, resample_stencil

    tau0, tau_rec, width = 300.0, 100.0, 0.05
    tau = np.linspace(tau_rec - 20.0 * width, tau_rec + 20.0 * width, 4001)
    k = np.asarray([0.01, 0.05, 0.1])
    ells = np.asarray([2, 8, 20])
    gaussian = np.exp(-0.5 * ((tau - tau_rec) / width) ** 2) / (
        width * np.sqrt(2.0 * np.pi)
    )

    # The j_l channel and the quadrupole channel (j_l'' for the temperature,
    # j_l / x^2 for E) are fed; phi = 0 leaves no ISW term, the quadrature
    # modes are the solved modes and the stretch is one, so the spline in
    # ln k is the identity.
    channels = np.zeros((1, 5, len(k), len(tau)))
    channels[0, 0] = gaussian[None, :]
    channels[0, 2] = gaussian[None, :]
    bessel, bessel_e = projection_tables(ells, k, tau, tau0, dtype=jnp.float64)
    # sampled at the grid's own times: the resampling is the identity
    idx, w = resample_stencil(jnp.asarray(tau)[None], jnp.asarray(tau), tau[-1])
    np.testing.assert_allclose(
        np.asarray(resample(jnp.asarray(gaussian)[None], idx, w))[0],
        gaussian,
        rtol=1e-12,
        atol=1e-300,
    )
    lnk = jnp.log(jnp.asarray(k))
    theta, theta_e = project(
        jnp.asarray(channels),
        jnp.asarray(tau)[None],
        idx,
        w,
        jnp.ones((len(ells), len(k)), dtype=bool),
        jnp.ones(1),
        lnk,
        lnk,
        jnp.asarray(curvature_band(np.log(k))),
        jnp.ones((len(k), len(tau))),
        (bessel,),
        (bessel_e,),
        ((0, len(k), 0, len(tau), 0, len(ells)),),
    )

    x = k * (tau0 - tau_rec)
    expected_t, expected_e = [], []
    for ell in ells:
        jl = special.spherical_jn(int(ell), x)
        jld = special.spherical_jn(int(ell), x, derivative=True)
        jldd = -2.0 / x * jld + (ell * (ell + 1.0) / x**2 - 1.0) * jl
        expected_t.append(jl + jldd)
        expected_e.append(
            np.sqrt((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0)) * jl / x**2
        )
    # project returns (k, l, cosmology)
    np.testing.assert_allclose(
        np.asarray(theta[:, :, 0]).T, np.stack(expected_t), rtol=5e-3, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(theta_e[:, :, 0]).T, np.stack(expected_e), rtol=5e-3, atol=1e-6
    )


@pytest.mark.skipif(
    not _cuda_available(), reason="needs a CUDA GPU or modax's CPU target"
)
@pytest.mark.parametrize("n_cosmologies", BATCH_SIZE_CASES)
def test_power_spectra_match_class(n_cosmologies, benchmark):
    """Batched unlensed scalar TT, TE and EE ``D_ell`` vs CLASS, timed fresh over the batch size."""

    import jax
    from discoeb import LCDM

    from discocmb import solve_cmb

    cosmologies = _perturbed_cosmologies(n_cosmologies)
    grid = _grid(cosmologies_of(LCDM, cosmologies))
    # The warm-up round compiles on other cosmologies; the timed round is
    # fresh. With the benchmark disabled, pedantic runs the target once and
    # skips the warm-up, so the rounds are then the checked batch alone.
    if benchmark.disabled:
        rounds = iter([cosmologies])
    else:
        rounds = iter([_warmup_cosmologies(n_cosmologies), cosmologies])
    ran = []

    def spectrum():
        ran.append(next(rounds))
        return jax.block_until_ready(
            solve_cmb(cosmologies_of(LCDM, ran[-1]), grid=grid)
        )

    _, _, dl_ours = benchmark.pedantic(
        spectrum, rounds=1, warmup_rounds=1, iterations=1
    )
    assert ran[-1] is cosmologies, "the checked spectra are another batch's"
    assert np.asarray(dl_ours.tt).shape == (n_cosmologies, grid.lmax + 1)
    _assert_matches_class(
        _at(dl_ours, TT_ELLS),
        [_class_unlensed(c, TT_ELLS) for c in cosmologies],
        TT_ELLS,
    )


MASSIVE_NEUTRINO_COSMOLOGY = {
    **REFERENCE_COSMOLOGY,
    "N_eff": 2.046,  # massless flavours; the massive one makes up N_eff = 3.046
    "N_mnu": 1.0,
    "m_nu": 0.3,
}
"""The reference cosmology with one 0.3 eV neutrino: DISCO-EB's LCDM_MNU (nvar 98).

Heavy enough (non-relativistic at z ~ 570) to move the unlensed TT by several
percent, so that matching CLASS within the gate checks the neutrino
hierarchy. A 0.06 eV neutrino moves it by 0.8 percent at most.
"""

MASSIVE_DL_GATE = 1.0e-2
"""TT gate with massive neutrinos: three momentum bins against CLASS's full ncdm quadrature."""


@pytest.mark.skipif(
    not _cuda_available(), reason="needs a CUDA GPU or modax's CPU target"
)
def test_power_spectra_match_class_with_massive_neutrinos():
    """Unlensed TT, TE and EE with one massive neutrino against CLASS.

    The massive-neutrino bins enter the sources through the model's sums
    (``delta_rho``, ``momentum`` and the shear ``stress``) and the thermal history's
    ``rhonu`` reaches the hook through the shared tables, so this is the gate
    on the general source path. :func:`test_power_spectra_match_class` covers
    the flat massless case.
    """

    import jax
    from discoeb import LCDM_MNU

    from discocmb import solve_cmb

    cosmologies = [MASSIVE_NEUTRINO_COSMOLOGY]
    batch = cosmologies_of(LCDM_MNU, cosmologies)
    _, _, dl = jax.block_until_ready(solve_cmb(batch, grid=_grid(batch)))
    tt, te, ee = _at(dl, TT_ELLS)
    dl_class = [_class_unlensed(c, TT_ELLS) for c in cosmologies]
    tt_c = dl_class[0]["tt"][None]
    assert np.isfinite(tt).all()
    err = np.abs(tt / tt_c - 1.0)[0]
    # The massive neutrino must matter: against the massless reference's CLASS
    # spectrum the difference is well above the gate, and we follow CLASS across it.
    tt_massless = _class_unlensed(REFERENCE_COSMOLOGY, TT_ELLS)["tt"][None]
    shift = np.abs(tt_c / tt_massless - 1.0)
    assert shift.max() > 3.0 * MASSIVE_DL_GATE, (
        f"the neutrino moves TT by only {shift.max():.3g}"
    )
    assert err.max() < MASSIVE_DL_GATE, (
        f"TT D_ell off by {err.max():.3g} at l={TT_ELLS[np.argmax(err)]}; "
        f"per multipole {np.array2string(err, precision=4)}"
    )
    ee_c, te_c = dl_class[0]["ee"][None], dl_class[0]["te"][None]
    assert np.abs(ee / ee_c - 1.0).max() < POL_GATE
    assert (np.abs(te - te_c) / np.sqrt(tt_c * ee_c)).max() < POL_GATE


def _kernel_builds() -> int:
    """How many kernels modax has built so far in this process."""

    from modax._generated import make_generated_kernel, make_graph_kernel

    return (
        make_graph_kernel.cache_info().misses
        + make_generated_kernel.cache_info().misses
    )


@pytest.mark.skipif(
    not _cuda_available(), reason="needs a CUDA GPU or modax's CPU target"
)
def test_power_spectra_successive_batches(benchmark):
    """One compile, then four fresh batches of 128 cosmologies at the cost of four single ones.

    The pattern of an inference loop: a sampler proposes a new batch of
    cosmologies every iteration and the model must not compile again for it.
    The right-hand side and the source hook are compiled once per layout and
    nothing is uploaded per batch: the recombination history is part of the
    solve, so a fresh batch of any size is a kernel-cache hit.

    A first batch warms up: it compiles the kernel and the projection, and
    primes the JAX programs of the batched thermodynamics solve. A second fresh
    batch, run alone and waited on, is the single-batch reference: its cost is
    the thermodynamics solve, the host table work, the table copy, the launch
    and the projection, everything an iteration pays. The test then issues
    four more fresh batches back to back and waits on them once. They must
    take no longer than four references (within :data:`SUCCESSIVE_TOLERANCE`),
    and modax must have built no kernel since the warm-up. The copy into the slot waits for
    the device, so the four run strictly in sequence, which is what the loop
    does anyway: the sampler needs one batch's spectra before it proposes the
    next.

    Re-running the four afterwards (the benchmark's round, with every host
    table cached) must reproduce the fresh run's spectra, since the slots
    reload batch by batch, and a few cosmologies of each batch must match
    CLASS as in the single-batch test.
    """

    import jax
    from discoeb import LCDM

    from discocmb import solve_cmb

    warm, reference, *batches = _successive_batches(
        2 + SUCCESSIVE_BATCHES, SUCCESSIVE_BATCH_SIZE
    )
    grid = _grid(cosmologies_of(LCDM, warm))

    def alone(cosmologies):
        return jax.block_until_ready(
            solve_cmb(cosmologies_of(LCDM, cosmologies), grid=grid)
        )

    def successive():
        # Every batch is dispatched before any is waited for.
        return jax.block_until_ready(
            [
                solve_cmb(cosmologies_of(LCDM, cosmologies), grid=grid)
                for cosmologies in batches
            ]
        )

    alone(warm)
    builds = _kernel_builds()
    assert builds >= 1

    single, _ = _wall_time(lambda: alone(reference))
    four, fresh = _wall_time(successive)
    assert _kernel_builds() == builds, (
        "a fresh batch of the same shape rebuilt the kernel"
    )
    assert four <= (1.0 + SUCCESSIVE_TOLERANCE) * SUCCESSIVE_BATCHES * single, (
        f"{SUCCESSIVE_BATCHES} successive fresh batches took {four:.3f} s against "
        f"{single:.3f} s for one fresh batch alone ({four / single:.2f}x)"
    )
    dl_fresh = [_at(dl, TT_ELLS) for _, _, dl in fresh]

    results = benchmark.pedantic(successive, rounds=1, warmup_rounds=0, iterations=1)
    assert _kernel_builds() == builds

    checked = np.linspace(0, SUCCESSIVE_BATCH_SIZE - 1, SUCCESSIVE_CLASS_CHECKS).astype(
        int
    )
    for b, (cosmologies, (_, _, dl_ours)) in enumerate(zip(batches, results)):
        dl_ours = _at(dl_ours, TT_ELLS)
        assert dl_ours.shape == (
            len(SPECTRUM_NAMES),
            SUCCESSIVE_BATCH_SIZE,
            len(TT_ELLS),
        )
        assert np.isfinite(dl_ours).all()
        np.testing.assert_allclose(
            dl_ours, dl_fresh[b], rtol=1.0e-6, err_msg=f"batch {b} re-run vs fresh"
        )
        _assert_matches_class(
            dl_ours[:, checked],
            [_class_unlensed(cosmologies[i], TT_ELLS) for i in checked],
            TT_ELLS,
            who=lambda i, b=b: f"cosmology {checked[i]} of batch {b}",
        )


@pytest.mark.skipif(
    not _cuda_available(), reason="needs a CUDA GPU or modax's CPU target"
)
def test_power_spectra_derivatives(benchmark):
    """Time and check dD_l/d(background densities) of TT, TE and EE by forward sensitivity.

    The CMB counterpart of ``test_matter_power_spectrum_derivatives``: the five
    densities enter the hierarchy and the source algebra, and both paths are in
    the total derivative. Timed as there, ``jax.jacfwd`` of the summed
    spectra (modax differentiates in forward mode only); checked per multipole
    by one forward solve per density against central differences of the same
    function, and the gradient against the summed forward derivatives (five
    directions in one launch against one launch each).

    The error counts against the largest ``|dD_l/d(density)|`` of each
    spectrum over the multipoles, not multipole by multipole: ``dD_l/domega_b`` changes sign across
    the acoustic peaks (it passes through zero near ``l ~ 100``) and its sum
    over these multipoles cancels threefold, so neither a relative error at a
    single ``l`` nor the summed derivative of the ``P(k)`` test is
    well-conditioned here. The test compares the sensitivity at the default
    rtol = atol = 1e-4 with a converged central difference (:data:`CONVERGED`,
    step :data:`FD_STEP`), within 1.3e-3 of that scale for every density. A
    central difference at the default tolerance is no reference: the solve's
    own error, a few 1e-5 of D_l and different on the two sides of a 1e-3
    step, is 1-5 percent of the derivative's scale (the recombination block
    steps on its own, at the tolerance it is given, and the joint one-block solve
    over-resolved the hierarchy and with it the noise). The grid is in
    float64, since float32 rounding (2.6e-4 in ``D_l``) would swamp any
    finite difference, and project onto :data:`TT_ELLS` alone.
    Entries whose central difference is below the noise floor
    (:data:`FD_RESOLVABLE`) stay out of the comparison. The dark-energy
    density changes the polarization spectra, which have no late-time source
    here, by no more than the solve's noise at the step, and the other four
    densities validate the sensitivity rule for those spectra.
    """

    import jax
    import jax.numpy as jnp
    from discoeb import LCDM, derived_parameters

    from discocmb import solve_cmb

    cosmology = _perturbed_cosmologies(1)[0]
    grid = _grid(cosmologies_of(LCDM, [cosmology]), ells=TT_ELLS, dtype=jnp.float64)
    own = derived_parameters(cosmologies_of(LCDM, cosmology))
    densities = jnp.stack([own[name][0] for name in DENSITY_NAMES])
    assert densities.shape == (len(DENSITY_NAMES),)

    def spectrum(d, **tolerances):
        # the three parameters and the two derived densities, set by replace;
        # one direction a thread, or five columns a thread fill 9 GB
        _, _, dl = solve_cmb(
            cosmologies_of(LCDM, cosmology).replace(**dict(zip(DENSITY_NAMES, d))),
            grid=grid,
            split_derivatives=True,
            **tolerances,
        )
        return jnp.stack(dl[:3])[:, 0, TT_ELLS]  # (3, n_ell): TT, TE, EE

    def summed_spectrum(d):
        total = jnp.sum(spectrum(d))
        return total, total

    value_and_grad = jax.jacfwd(summed_spectrum, has_aux=True)

    def run():
        grad, value = value_and_grad(densities)
        return float(value), np.asarray(jax.block_until_ready(grad))

    value, grad = benchmark.pedantic(run, rounds=1, warmup_rounds=1, iterations=1)
    assert np.isfinite(value) and np.isfinite(grad).all(), f"non-finite gradient {grad}"

    summed = np.empty_like(grad)
    for i, name in enumerate(DENSITY_NAMES):
        unit = jnp.zeros_like(densities).at[i].set(1.0)
        _, sens = jax.jvp(spectrum, (densities,), (unit,))
        sens = np.asarray(jax.block_until_ready(sens))
        summed[i] = sens.sum()

        step = FD_STEP * abs(float(densities[i]))
        plus = np.asarray(spectrum(densities.at[i].add(step), **CONVERGED))
        minus = np.asarray(spectrum(densities.at[i].add(-step), **CONVERGED))
        finite = (plus - minus) / (2.0 * step)
        # against each spectrum's own scale: TE crosses zero, where any
        # difference is "resolvable" relative to the value there
        resolvable = 2.0 * step * np.abs(finite) > FD_RESOLVABLE * np.abs(plus).max(
            axis=1, keepdims=True
        )
        assert resolvable[0].any(), (
            f"dD_l^TT/d{name} below the finite-difference resolution everywhere"
        )
        scale = np.max(np.abs(np.where(resolvable, finite, 0.0)), axis=1, keepdims=True)
        err = np.where(
            resolvable, np.abs(sens - finite) / np.where(scale > 0.0, scale, 1.0), 0.0
        )
        s, worst = np.unravel_index(np.argmax(err), err.shape)
        assert err[s, worst] < CL_DERIV_GATE, (
            f"dD_l^{SPECTRUM_NAMES[s]}/d{name} at l={TT_ELLS[worst]}: sensitivity {sens[s, worst]:.8e} "
            f"against central difference {finite[s, worst]:.8e}, "
            f"{err[s, worst]:.3g} of the derivative's scale {scale[s, 0]:.3e}"
        )
    # Five directions beside copies of the trajectories in one launch, against
    # one launch each: 2e-5 apart on modax 0.5.0 (1e-6 before it, when a
    # differentiated launch had the fp64 LU).
    np.testing.assert_allclose(grad, summed, rtol=1.0e-4, err_msg="grad vs summed jvp")


@pytest.mark.skipif(not _cuda_available(), reason="numba-CUDA requires a CUDA GPU")
def test_power_spectra_second_derivatives():
    """``d2 D_l`` of TT, TE and EE in ``omega_b`` and ``omega_c``, by a derivative of the forward sensitivity.

    ``jax.jvp`` of ``jax.jvp`` integrates, beside the two directions'
    columns, the column of their pair, and the projection carries its
    tangent. The reference is a central difference of the first derivative
    at converged tolerances, as in :func:`test_power_spectra_derivatives`,
    on the same float64 grid. The two agree within 1.2 percent of each
    spectrum's largest second derivative (EE; TT and TE within 0.4 percent),
    and a step three times larger moves the difference by as much, so that
    is the reference's own error. The pair ``(omega_b, omega_c)`` taken in
    either order is one number.
    """

    import jax
    import jax.numpy as jnp
    from discoeb import LCDM, derived_parameters

    from discocmb import solve_cmb

    cosmology = _perturbed_cosmologies(1)[0]
    grid = _grid(cosmologies_of(LCDM, [cosmology]), ells=TT_ELLS, dtype=jnp.float64)
    own = derived_parameters(cosmologies_of(LCDM, cosmology))
    names = ("omega_b", "omega_c")
    densities = jnp.stack([own[name][0] for name in names])

    def spectrum(d, **tolerances):
        _, _, dl = solve_cmb(
            cosmologies_of(LCDM, cosmology).replace(**dict(zip(names, d))),
            grid=grid,
            split_derivatives=True,
            **tolerances,
        )
        return jnp.stack(dl[:3])[:, 0, TT_ELLS]  # (3, n_ell): TT, TE, EE

    def first(d, u, **tolerances):
        return jax.jvp(lambda d: spectrum(d, **tolerances), (d,), (u,))[1]

    def second(d, u, v):
        return jax.jvp(lambda d: first(d, u), (d,), (v,))[1]

    unit = jnp.eye(2)
    for i, j in ((0, 0), (0, 1), (1, 1)):
        sens = np.asarray(second(densities, unit[i], unit[j]))
        assert np.isfinite(sens).all()
        step = FD_STEP * abs(float(densities[j]))
        plus, minus = (
            np.asarray(first(densities.at[j].add(sign * step), unit[i], **CONVERGED))
            for sign in (1.0, -1.0)
        )
        finite = (plus - minus) / (2.0 * step)
        scale = np.abs(finite).max(axis=1, keepdims=True)
        err = np.abs(sens - finite) / scale
        s_, worst = np.unravel_index(np.argmax(err), err.shape)
        assert err[s_, worst] < CL_SECOND_DERIV_GATE, (
            f"d2 D_l^{SPECTRUM_NAMES[s_]}/d{names[i]} d{names[j]} at l={TT_ELLS[worst]}: "
            f"{sens[s_, worst]:.8e} against central difference {finite[s_, worst]:.8e}, "
            f"{err[s_, worst]:.3g} of the largest {scale[s_, 0]:.3e}"
        )
        if i != j:
            swapped = np.asarray(second(densities, unit[j], unit[i]))
            asymmetry = (np.abs(swapped - sens) / scale).max()
            assert asymmetry < 1.0e-3, f"the two orders differ by {asymmetry:.3g}"


@pytest.mark.skipif(not _cuda_available(), reason="numba-CUDA requires a CUDA GPU")
def test_projection_in_chunks_is_the_projection():
    """``transfer_functions(values, grid, chunk=2)`` of five cosmologies against each pair projected as a batch of two.

    The last group holds one cosmology and a copy of it. A forward-mode
    derivative goes through the loop with the values, here along the
    direction from each cosmology's sources to the next one's, conformal
    times included. The reference is a batch of the chunk's size: the
    projection's products run at the default matmul precision, and those of
    a batch of two and of five differ by 3e-4 of the largest ``Theta_l``.
    """

    import discoeb as eb
    import jax
    import jax.numpy as jnp
    from discoeb import LCDM

    from discocmb import LineOfSightSources, error_weights, transfer_functions

    batch = cosmologies_of(LCDM, _perturbed_cosmologies(5))
    grid = _grid(batch, ells=TT_ELLS)
    values = eb.solve_eb(
        batch,
        grid.k_values,
        grid.a_save,
        extra=[LineOfSightSources],
        keep=[LineOfSightSources.keep],
        error_weights=error_weights(LCDM),
    )
    direction = jnp.roll(values, 1, axis=0) - values

    def projected(values, direction, chunk=None):
        def transfers(values):
            out = transfer_functions(values, grid, chunk=chunk)
            return out.theta, out.theta_e

        return jax.jvp(transfers, (values,), (direction,))

    in_chunks = projected(values, direction, chunk=2)
    for group in ([0, 1], [2, 3], [4, 4]):
        index = np.asarray(group)
        apart = projected(values[index], direction[index])
        for what, one, other in zip(("values", "derivative"), apart, in_chunks):
            for name, a, b in zip(("Theta_l", "E_l"), one, other):
                a, b = np.asarray(a), np.asarray(b)[..., index]
                assert np.isfinite(b).all()
                worst = np.abs(a - b).max() / np.abs(a).max()
                assert worst < 1.0e-6, (
                    f"{name} {what} of cosmologies {group}: {worst:.3g} of the largest"
                )


# ---------------------------------------------------------------------------
# The line-of-sight sources derived from the component model (host, no GPU)
# ---------------------------------------------------------------------------


def _reference_sources(index, y, k, a, densities):
    """The CAMB-form sources of flat LambdaCDM with massless neutrinos, written out."""

    import jax.numpy as jnp
    from discoeb import H100

    # CAMB's densities, 8 pi G rho a^2 today, and its metric and velocity
    # variables, from the model's physical densities and its eta and theta_b.
    grhog, grhor, grhoc, grhob, grhov = (3.0 * H100**2 * d for d in densities)
    k = k[:, None]
    a = a[None, :]
    etak = k * y[..., index["eta"]]
    clxc, clxb, vb = (
        y[..., index["delta_c"]],
        y[..., index["delta_b"]],
        y[..., index["theta_b"]] / k,
    )
    clxg, qg, pig = (
        y[..., index["F_0"]],
        y[..., index["F_1"]],
        y[..., index["F_2"]],
    )
    e2 = y[..., index["E_0"]]
    clxr, qr, pir = (
        y[..., index["N_0"]],
        y[..., index["N_1"]],
        y[..., index["N_2"]],
    )
    a2 = a * a
    grhog_t, grhor_t, grhoc_t, grhob_t, grhov_t = (
        grhog / a2,
        grhor / a2,
        grhoc / a,
        grhob / a,
        grhov * a2,
    )
    adotoa = jnp.sqrt((grhog_t + grhor_t + grhoc_t + grhob_t + grhov_t) / 3.0)
    dgrho = grhob_t * clxb + grhoc_t * clxc + grhog_t * clxg + grhor_t * clxr
    dgq = grhob_t * vb + grhog_t * qg + grhor_t * qr
    dgpi = grhog_t * pig + grhor_t * pir
    k2 = k * k
    phi = -(dgrho + 3.0 * dgq * adotoa / k + dgpi) / (2.0 * k2)
    z = (0.5 * dgrho / k + etak) / adotoa
    sigma = z + 1.5 * dgq / k2
    polter = pig / 10.0 + 9.0 / 15.0 * e2
    monopole = -etak / k + 2.0 * phi + 0.25 * clxg
    return jnp.stack(
        [monopole + 0.625 * polter, sigma + vb, 1.875 * polter, phi], axis=0
    )


def test_sources_come_from_the_component_model():
    """Host path and generated device function agree with the written-out flat-LCDM sources."""

    from types import SimpleNamespace

    import jax.numpy as jnp
    from cosmologies import REFERENCE_COSMOLOGY
    from discoeb import LCDM, joint_model

    # White-box: the kernel's parameter rows, which the interface does not expose.
    from discoeb.models._model import _batch_of
    from discoeb.solver._kernel import _columns, _pack, parameter_layout

    from discocmb import LineOfSightSources

    model = joint_model(LCDM, extra=(LineOfSightSources,))
    rng = np.random.default_rng(3)
    n_k, n_tau = 4, 5
    y = rng.normal(size=(n_k, n_tau, model.nvar))
    k = np.geomspace(1e-3, 0.3, n_k)
    a = np.geomspace(1e-3, 1e-2, n_tau)
    spec, dicts = _batch_of(cosmologies_of(LCDM, REFERENCE_COSMOLOGY))
    columns = _columns(dicts, spec)
    params = np.asarray(_pack(LCDM.resolved(), (), tuple(k.tolist()), columns)[0])
    columns = parameter_layout(LCDM).columns
    # a time with every mode outside k tau = 45, where the radiation is not
    # yet replaced by its streaming solution and the written-out sources
    # hold. The conformal time is a state of the joint model.
    y[..., model.index["tau"]] = 10.0
    row = {name: float(params[0, column]) for name, column in columns.items()}
    densities = [row[name] for name in DENSITY_NAMES]

    reference = _reference_sources(model.index, y, k, a, densities)
    base = dict(row)
    base.update(model.state_values(jnp.asarray(y), xp=jnp))
    base.update(k=jnp.asarray(k)[:, None], a=jnp.asarray(a)[None, :])
    channels = jnp.stack(
        model.evaluate("m0", "m1", "m2", "phi", math=jnp, **base), axis=0
    )
    np.testing.assert_allclose(np.asarray(channels), np.asarray(reference), rtol=1e-12)

    # The device function, run as plain Python, point by point, with ``a`` given.
    host = {
        "jit": lambda f: f,
        "cuda": SimpleNamespace(
            local=SimpleNamespace(array=lambda shape, dtype: np.zeros(shape))
        ),
        "float64": np.float64,
    }
    quantities = model.build_function(
        ("m0", "m1", "m2", "phi"),
        inputs=("y", "a"),
        params=columns,
        **host,
    )
    for i in range(n_k):
        for j in range(n_tau):
            p = params[i].copy()
            out = quantities(tuple(y[i, j]), float(a[j]), tuple(p))
            np.testing.assert_allclose(
                np.asarray(out), np.asarray(channels[:, i, j]), rtol=1e-12
            )


def test_massive_neutrinos_are_out_of_step_control():
    """Every ``psi`` state has error weight zero at the CMB modes, and the radiation of the lensing modes a small one."""

    from discoeb import LCDM_MNU

    from discocmb import error_weights
    from discocmb.sources._component import K_MAX_CMB, LENSING_RADIATION_WEIGHT

    weights = error_weights(LCDM_MNU)
    psi = [n for n in LCDM_MNU.state_names() if n.startswith("psi_")]
    assert psi
    k = np.array([1.0e-4, 0.1, K_MAX_CMB])
    above = np.array([1.0, 3.0])
    for name in psi:
        assert not np.any(weights[name](k))
        np.testing.assert_array_equal(weights[name](above), LENSING_RADIATION_WEIGHT)
    # the photon quadrupole keeps its low-k weight
    assert np.all(weights["F_2"](k[:2]) > 1.0)
    np.testing.assert_array_equal(weights["F_2"](above), LENSING_RADIATION_WEIGHT)
    # overrides go under the lensing modes' weight
    weights = error_weights(LCDM_MNU, {"psi_0_3": 0.1})
    np.testing.assert_array_equal(weights["psi_0_3"](k), 0.1)
    np.testing.assert_array_equal(weights["psi_0_3"](above), LENSING_RADIATION_WEIGHT)


def test_named_massive_neutrinos_are_out_of_step_control_too():
    """The bins of a species a model lists under a name (``nu1_psi``) weigh as ``psi`` does."""

    from discoeb import LCDM
    from discoeb.components.species import MassiveNeutrinos

    from discocmb import error_weights
    from discocmb.sources._component import (
        K_MAX_CMB,
        LENSING_RADIATION_WEIGHT,
        _state_of,
    )

    assert [_state_of(n) for n in ("F_2", "psi_0_3", "nu1_psi_0_3", "delta_c")] == [
        "F",
        "psi",
        "psi",
        "c",
    ]
    model = LCDM.add(
        MassiveNeutrinos.named("nu1"), MassiveNeutrinos.named("nu2"), name="LCDM+2nu"
    )
    weights = error_weights(model)
    psi = [n for n in model.state_names() if "_psi_" in n]
    assert {n.split("_")[0] for n in psi} == {"nu1", "nu2"}
    k = np.array([1.0e-4, 0.1, K_MAX_CMB])
    above = np.array([1.0, 3.0])
    for name in psi:
        assert not np.any(weights[name](k))
        np.testing.assert_array_equal(weights[name](above), LENSING_RADIATION_WEIGHT)
    # the other states weigh as in the model without the species
    rest = error_weights(LCDM)
    assert {n for n in weights if "_psi_" not in n} == set(rest)
