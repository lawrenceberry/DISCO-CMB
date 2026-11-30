"""Lensing of the temperature and polarization spectra against CLASS.

Two checks of :mod:`discocmb.lensing`:

* the lensing convolution alone: CLASS's own unlensed TT, TE, EE and lensing
  potential spectra through :func:`~discocmb.lensing.lens` must reproduce
  CLASS's lensed TT, TE, EE and BB (both use the full-sky
  correlation-function method), to 5e-4 for ``l <= 2000`` and 1e-3 up to
  2508 for TT and EE, 3e-4 of ``sqrt(TT EE)`` for TE and 1 percent for the
  lensing BB up to 1500 (the sums run to ``l = 3400``). This check runs on
  any device.
* end to end: :func:`~discocmb.solve_cmb` on the default grid and
  :func:`~discocmb.lensed_spectra`, whose quadrature and stretched distance
  grid holds the damping tail. Every unlensed and lensed spectrum and the
  lensing potential lie within :data:`GATE` of CLASS (TE of ``sqrt(TT
  EE)``) from ``l = 2`` to :data:`L_CHECK`, and the lensing corrections
  themselves, lensed over unlensed, within 1e-3 for TT and 5e-3 for EE to
  ``l = 1500``.
"""

import numpy as np
import pytest
from cosmologies import _perturbed_cosmologies, cosmologies_of

LMAX_CLASS = 3500
LMAX = 3400

UNLENSED = ("tt", "te", "ee")
LENSED = ("tt", "te", "ee", "bb")


def _cuda_available() -> bool:
    """Whether a kernel can launch here: numba-CUDA sees a GPU, or modax compiles for the CPU."""
    try:
        from modax import device

        return bool(device.available())
    # Any failure, a missing driver or a broken import, means no kernel tests.
    except Exception:  # noqa: BLE001
        return False


def _class_spectra(param, lmax=LMAX_CLASS):
    """CLASS unlensed ``(tt, te, ee, pp)`` and lensed ``(tt, te, ee, bb)`` spectra, ``l = 0..lmax``.

    Two dicts of ``C_l`` in muK^2 (``pp`` dimensionless).
    """

    Class = pytest.importorskip("classy").Class
    h = param["H_0"] / 100.0
    cosmo = Class()
    cosmo.set(
        {
            "output": "tCl,pCl,lCl",
            "lensing": "yes",
            "l_max_scalars": lmax,
            "h": h,
            "omega_b": param["Omega_b"] * h**2,
            "omega_cdm": (param["Omega_m"] - param["Omega_b"]) * h**2,
            "A_s": param["A_s"],
            "n_s": param["n_s"],
            "k_pivot": param["k_p"],
            "T_cmb": param["T_cmb"],
            "YHe": param["Y_He"],
            "N_ur": param["N_eff"],
            "N_ncdm": 0,
            "Omega_k": 0.0,
            "recombination": "recfast",
            "reio_parametrization": "reio_none",
            # CLASS's default time sampling of the sources (0.1) puts its own
            # C_2^{pp} 1.2 percent low; 0.01 is converged to 1e-4
            "perturbations_sampling_stepsize": 0.01,
        }
    )
    try:
        cosmo.compute()
        raw = cosmo.raw_cl(lmax)
        lensed = cosmo.lensed_cl(lmax)
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()
    norm = (param["T_cmb"] * 1.0e6) ** 2
    unlensed = {name: raw[name] * norm for name in UNLENSED}
    unlensed["pp"] = raw["pp"]
    return unlensed, {name: lensed[name] * norm for name in LENSED}


def _te_error(te, te_ref, tt_ref, ee_ref):
    """The TE error against ``sqrt(TT EE)``, the scale TE's zero crossings do not spoil."""

    return np.abs(te - te_ref) / np.sqrt(tt_ref * ee_ref)


def test_lensed_spectra_match_class_convolution():
    """CLASS's unlensed spectra and C_l^pp through lensed_spectra reproduce CLASS's lensed spectra."""

    import jax
    import jax.numpy as jnp

    from discocmb.grids._wigner import lensing_tables
    from discocmb.lensing._lensed import lens

    jax.config.update("jax_enable_x64", True)
    unlensed, lensed = _class_spectra(_perturbed_cosmologies(1)[0])
    tables = lensing_tables(LMAX, dtype=jnp.float64)
    cut = slice(None, LMAX + 1)
    mine = lens(
        unlensed["tt"][None, cut],
        unlensed["te"][None, cut],
        unlensed["ee"][None, cut],
        unlensed["pp"][None, cut],
        tables,
    )
    mine = {name: np.asarray(getattr(mine, name))[0] for name in LENSED}
    check = slice(30, 2509)
    ell = np.arange(30, 2509)
    for name in ("tt", "ee"):
        rel = mine[name][check] / lensed[name][check] - 1.0
        assert np.abs(rel[ell <= 2000]).max() < 5.0e-4, name
        assert np.abs(rel).max() < 1.0e-3, name
    te = _te_error(
        mine["te"][check], lensed["te"][check], lensed["tt"][check], lensed["ee"][check]
    )
    assert te.max() < 3.0e-4
    bb = mine["bb"][check] / lensed["bb"][check] - 1.0
    assert np.abs(bb[ell <= 1500]).max() < 1.0e-2
    # lensing is a several percent effect at these multipoles, so the checks are not vacuous
    assert (
        np.abs(unlensed["tt"][1500:2509] / lensed["tt"][1500:2509] - 1.0).max() > 0.02
    )
    assert (
        np.abs(unlensed["ee"][1000:2509] / lensed["ee"][1000:2509] - 1.0).max() > 0.05
    )


L_CHECK = 2500
GATE = 5.0e-3


@pytest.mark.skipif(
    not _cuda_available(), reason="needs a CUDA GPU or modax's CPU target"
)
def test_spectra_match_class():
    """Unlensed, lensed and lensing potential spectra of two cosmologies against CLASS to l = 2500."""

    import jax
    from discoeb import LCDM

    from discocmb import Grid, lensed_spectra, solve_cmb

    jax.config.update("jax_enable_x64", True)
    params = _perturbed_cosmologies(2)
    batch = cosmologies_of(LCDM, params)
    grid = Grid.from_fiducial(batch[0])
    _, cl, _ = solve_cmb(batch, grid=grid)
    lensed = lensed_spectra(cl, grid)
    norm = np.asarray([(p["T_cmb"] * 1.0e6) ** 2 for p in params])[:, None]
    ours = {
        "unlensed": {name: np.asarray(getattr(cl, name)) * norm for name in UNLENSED},
        "lensed": {name: np.asarray(getattr(lensed, name)) * norm for name in UNLENSED},
    }
    pp = np.asarray(cl.pp)
    check = slice(2, L_CHECK + 1)
    ell = np.arange(2, L_CHECK + 1)
    for i, param in enumerate(params):
        reference = dict(zip(("unlensed", "lensed"), _class_spectra(param)))
        for kind in ("unlensed", "lensed"):
            for name in UNLENSED:
                mine, theirs = ours[kind][name][i][check], reference[kind]
                if name == "te":
                    err = _te_error(
                        mine,
                        theirs["te"][check],
                        theirs["tt"][check],
                        theirs["ee"][check],
                    )
                else:
                    err = np.abs(mine / theirs[name][check] - 1.0)
                assert err.max() < GATE, (
                    f"cosmology {i}: {kind} {name} off by {err.max():.3g} at l={ell[np.argmax(err)]}"
                )
        err = np.abs(pp[i][check] / reference["unlensed"]["pp"][check] - 1.0)
        assert err.max() < GATE, (
            f"cosmology {i}: pp off by {err.max():.3g} at l={ell[np.argmax(err)]}"
        )
        corrected = slice(2, 1501)
        for name, gate in (("tt", 1.0e-3), ("ee", 5.0e-3)):
            correction = (
                ours["lensed"][name][i][corrected]
                / ours["unlensed"][name][i][corrected]
            ) / (
                reference["lensed"][name][corrected]
                / reference["unlensed"][name][corrected]
            ) - 1.0
            assert np.abs(correction).max() < gate, (
                f"cosmology {i}: {name} lensing correction off by {np.abs(correction).max():.3g}"
            )
