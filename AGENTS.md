# AGENTS.md

DISCO-CMB computes CMB angular power spectra -- unlensed TT, TE and EE by
line-of-sight integration, the lensing potential and the lensed TT, TE, EE and
BB -- for batches of cosmologies on the GPU, from DISCO-EB's
Einstein-Boltzmann solve. It was split out of DISCO-EB (`src/discoeb/cmb.py`
and `lensing.py`, whose history this repository keeps) on 2026-11-11.

## The boundary with DISCO-EB

`discocmb` imports from DISCO-EB's interface, the `discoeb` package itself
(as `import discoeb as eb`), and nothing else (`tests/test_boundary.py` checks the import statements and that
every name used is in `discoeb.__all__`).
The contract is `eb.solve_eb(cosmologies, k, a, extra=components,
keep=names)`: named quantities evaluated in the kernel at the saved
scale factors, the line-of-sight sources being the `LineOfSightSources` component
(`sources/`) passed as `extra`; error weights by state name; differentiable in
every parameter of the cosmologies, in forward mode (`jax.jvp`,
`jax.jacfwd`) and, since disco-eb 2.2.0, reverse mode (`jax.grad`; `jax.grad`
of `solve_cmb` through `lensed_spectra` matches `jax.jacfwd` to 3e-5,
2026-11-29), or in columns of the parameter
row the model derives from its parameters, which `cosmology.replace` sets
(disco-eb 2.4.0, which removed `solve_eb(inputs=)`; read as attributes since 2.5.0; `eb.derived_parameters`
gives a cosmology's columns; the derivative test sets the five densities). DISCO-EB integrates in the scale factor with no
background pass (2026-11-17), so nothing here reads a background function:
the conformal time is a kept state, `tau` (the seventh of `LineOfSightSources.keep`),
and its last value a cosmology's conformal age. A change
here that seems to need a private DISCO-EB name should add to DISCO-EB's
`__init__.py` instead. Only the white-box test
`test_sources_come_from_the_component_model` reads `discoeb.kernel`
directly.

Since 2026-11-15 a DISCO-EB model is a class and a cosmology an instance of
it, `discoeb.LCDM(omega_b=..., omega_c=..., omega_de=..., ...)` in physical
densities, or `LCDM.from_density_parameters(Omega_m=..., Omega_b=..., H_0=...,
...)` (also `LCDM_MNU`, `W0WACDM`,
`W0WACDM_MNU` or a user's class), and every solve takes one cosmology or a
list of one model's. So do the entry points here: `solve_cmb` and
`cmb_power_spectrum` take the list (`_cosmology.as_cosmologies` checks
it), `Grid.from_fiducial`, `k_grid` and `tau_grid` one cosmology
(`_cosmology.fiducial` gives its parameters as a sorted tuple, which the
grid caches key on, and its class; `_cosmology.cosmology_of` turns the
pair back into a cosmology). `error_weights` takes the model class. Tests holding parameter dictionaries
go through `tests/cosmologies.cosmologies_of(model, params)`, which converts
a dictionary in `Omega_m`, `Omega_b` and `H_0` (`spec.physical_parameters`)
and is `model.from_dict` over one or a list.

## Development

The project has its own uv environment (`.venv`, Python 3.13 from
`.python-version`). DISCO-EB comes from PyPI as `disco-eb`, and
modax-solvers and numba-enzyme-cuda through it (disco-eb 2.6.1 requires
0.8.0 and 0.4.0, the first to differentiate the solve twice). To work on both at once,
point a local `[tool.uv.sources]` entry at a DISCO-EB checkout and leave it
uncommitted. The dev group brings pytest, `classy`, ruff, ty,
pre-commit, and for the notebooks matplotlib, ipykernel, nbclient and, on
Python 3.11+, blackjax, clipy-like and anesthetic (Planck 2018 example).
Ruff ignores F821 in `examples/*.ipynb`: `%time x = ...` assigns names
it cannot see.

```bash
uv sync --extra cuda13          # or cuda12; without one JAX runs on the CPU
uv run pytest tests --benchmark-disable
uv run ruff format && uv run ruff check --fix
uv run ty check                 # scoped to src/discocmb by [tool.ty.src]
uv run pre-commit install       # ruff, ty, and conventional commit messages
```

The ruff and ty versions are pinned three times: in `uv.lock`, as the `rev`s
in `.pre-commit-config.yaml` and in the `env` of `lint.yml` and `types.yml`.
Bump them together.

Docs (Sphinx, MyST-NB, autodoc, sphinx-book-theme) build in their own
environment, without the dev group; autodoc imports `discocmb` without a GPU:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-docs
uv sync --no-default-groups --group docs
uv run --no-sync sphinx-build -W docs docs/_build/html
```

`docs/` includes the README's sections between its `start:` and `end:`
markers, so edit those in the README. Keep the site's prose under 2000
words, not counting the notebooks or the docstrings autodoc renders.
Since 2026-11-28 it mirrors DISCO-EB's: `motivations.md`, `design.md`,
`usage/` (spectra with lensing, derivatives), the notebooks of
`examples/` through the symlink `docs/examples` (batched spectra,
comparison with CLASS, Planck 2018 inference, and the three of the paper's
Applications below), and `api/`, one page per
stage in the order sources, grids, transfer, spectra, lensing, documenting
only the names the DISCO-DJ III paper's pipelines or the Usage and
Examples pages use (2026-11-29). The Planck
notebook downloads plik_lite, simall and the legacy chains from the PLA
into `~/.cache/disco-cmb` (`DISCO_CMB_DATA`), wraps clipy's FITS reader
to convert big-endian arrays (upstream clipy 0.15 still returns them), and
samples massless-neutrino LCDM with RSA on (128 live points, 64 replaced)
in 90 s after 42 s of compilation; H0 sits above the chains', which have a
0.06 eV neutrino. Since 2026-12-21 the inference, extensions and neutrino
mass notebooks compile the whole sampling loop into one program: `run` is a
`jax.lax.while_loop` over blackjax's step, with the dead points of every
iteration in a buffer of `MAX_ITERATIONS`, and the same keys give the same
points as the old Python loop. disco-eb 2.6 warns when JAX starts before it
is imported, and clipy starts it, so every notebook that imports clipy sets
`XLA_PYTHON_CLIENT_PREALLOCATE` in its first code cell.
Three shorter notebooks (2026-12-16) each answer one question and save
their figure into the folder `DISCO_CMB_FIGURES` names, for the paper's
Applications section, whose text their prose follows (2026-12-21).
`planck_2018_extensions` compares LCDM with `A_L` (a factor on `cl.pp`
before `lensed_spectra`), `N_eff`, the sum of three equal neutrino masses
and the running (a `primordial` function) by nested sampling on plik_lite
and simall, 512 live points and 128 replaced: 18 to 19 minutes a run with
compilation, 93 for the notebook. `ln B` is +1.77, -0.07, -1.77 and -2.45,
each +- 0.27, as in the paper's table, and the Savage-Dickey ratio of each
run agrees within 0.25. `A_L` is 1.171 +- 0.065, `N_eff` 2.73 +- 0.23 and
the mass below 0.28 eV at 95 percent, where Planck has 2.92 +- 0.19 and
0.26 eV with low-l TT and the helium fraction from nucleosynthesis. Which
of these moves `N_eff` is untested. A constant `w` was dropped,
degenerate with `H_0` in the CMB.
`neutrino_mass_profile` profiles the sum of three equal masses on
plik_lite, simall's cubic spline and the DESI DR2 BAO (Aubourg's fit of
`r_d`) by a full Newton optimiser (2026-12-21): every step takes the value,
the gradient and the Hessian of each point from the solve, `jax.jvp` of
`jax.jacfwd` along each parameter, one launch per parameter for eight
points. 16 points a launch did not fit 12 GB: the allocator waited
forever for 4.65 GiB. The best fit takes 84 s, the 16 masses from 0.01 to
0.16 eV 185 s and three massless neutrinos at zero mass 33 s, after
which another step would gain at most 3e-3 in `ln L`. 0.06 eV lies at
`Delta chi^2` = 3.45 above zero mass, a parabola's minimum at -0.085 +-
0.061 eV, and the posterior limits are 0.075, 0.119 and 0.166 eV for
priors from 0, 0.06 and 0.10 eV (256 live points, 43 iterations, 6.6
minutes, and 15 minutes for the notebook). The posterior curves use twice
Scott's bandwidth, which leaves no ripples in the sparse tails. It reads
simall's table through each row's natural cubic spline, where clipy reads
a staircase with zero gradient and a linear interpolant has no Hessian.
`neff_h0_forecast` (`light_relics_forecast` until
2026-12-21) is the Fisher forecast of `N_eff` and `H_0` in seven
parameters, with plik_lite's own Fisher matrix (`jax.jvp` of `jax.grad` in
the spectra) beside the telescope's and `sigma(tau)` = 0.01 on both:
0.231 and 0.076 in `N_eff`, 1.66 and 0.62 km/s/Mpc in `H_0`, so SH0ES lies
2.9 and 4.7 sigma from the fiducial `H_0`. The 49 second derivatives take
3.5 s, and four errors below and above the fiducial the Fisher matrix,
the expansion and a batch give 16.0, 18.3, 17.9 and 16.0, 16.9, 16.2.
The expansion gave 17.2 and 15.8 before numba-enzyme-cuda 0.4.0 fixed
nested jvp sweeps. It downloads three noise curves from
`simonsobs/so_noise_models` into the cache.
The build renders the notebooks'
stored outputs (`nb_execution_mode = "off"`), so rerun a notebook on the GPU
(nbclient, in `.venv`) after a change that moves its numbers. `conf.py`
reads a stage's re-exported constants' docstrings from its private modules
and drops NamedTuple fields' "Alias for field number" stubs. The
returned NamedTuples (`Spectra`, `Transfers`, `LensedSpectra`) use
sphinx-toolbox's `.. autonamedtuple::`, their fields documented by `#:`
comments. `conf.py` registers `docutils_tab_width` (8), which
sphinx-toolbox sets only while parsing reStructuredText pages.
`self_dragged_dark_radiation` (2026-12-17) is the paper's listing 1 as a
notebook: a subclass of DISCO-EB's `Fluid` with `w = cs2 = 1/3` as new
defaults and a second `@derivative("theta")` method, `-gamma theta`, listed
as `named("dr")`, against the same fluid without drag in one mode,
`P(k)` and the lensed TT and EE (2.0, 2.5 and 2.9 percent at
`gamma = 1e-2 / Mpc`, `omega_dr = 2e-6`). It needs disco-eb 2.6.1
or later: earlier releases ignore a named subclass's new parameter
defaults, so the fluid comes out cold and the drag does nothing.

CI (`.github/workflows/`) mirrors modax's: `lint`, `types`, `tests`, `docs`
(GitHub Pages) and `publish` (python-semantic-release on every push to
`main`, then PyPI by trusted publishing as `disco-cmb`; in
`cosmo-sims/DISCO-CMB` only, so a push to a fork's `main` releases
nothing). `tests` runs on the runner named
by the variable `GPU_RUNNER` (else `ubuntu-latest`, where the GPU tests
skip) and writes `discocmb-coverage.json` to the gist `COVERAGE_GIST_ID`
with the secret `GIST_TOKEN`.

The package has no device code of its own: on modax's CPU target
(`MODAX_TARGET=cpu JAX_PLATFORMS=cpu`, with DISCO-EB's and modax's `cpu-amd`
branches until a release carries them, and numba 0.61 for the solver's
Enzyme derivatives, as DISCO-EB's AGENTS.md sets up) the solve runs on
every core in single precision, as on a GPU, and the rest in JAX on the
CPU. The kernel tests run there too, `_cuda_available` asking
`modax.device.available()`.

The same branches carry modax's HIP target for AMD GPUs
(`MODAX_TARGET=hip`). With no device code here there is nothing to port:
DISCO-EB's solve compiles through `numba.hip` in single precision, and the
projection and lensing are JAX. The test suite passes on an MI300X
(`gfx942`), second derivatives included.

The tests need a CUDA GPU or that CPU target, and `classy` for the CLASS
references; host-only:
`tests/test_boundary.py`, `tests/test_lensing.py::test_lensed_spectra_match_class_convolution`,
`tests/test_cmb.py::test_projection_reproduces_the_bessel_transfer_of_a_delta_source`,
`::test_sources_come_from_the_component_model` and
`::test_massive_neutrinos_are_out_of_step_control`. The suite takes about
100 s on an RTX 4070 SUPER.
`tests/cosmologies.py` holds the cosmologies shared with DISCO-EB's
`tests/helpers.py`. Keep the two identical. Benchmark on the GPU
only, when it is idle.

## Layout

As in DISCO-EB, the public API is what `discocmb/__init__.py` exports, nine
names since 2026-11-29: the three steps of a batch and what they take,
`Grid`, `LineOfSightSources`, `error_weights`, `transfer_functions` and
`cmb_power_spectrum`; `solve_cmb`, which runs them; `Spectra`; and
`lensed_spectra`. A batch is

```python
values = eb.solve_eb(
    batch,
    grid.k_values,
    grid.a_save,
    extra=[LineOfSightSources],
    keep=[LineOfSightSources.keep],
    error_weights=error_weights(model),
)
cl, dl = cmb_power_spectrum(transfer_functions(values, grid), batch)
```

and `solve_cmb(batch, grid=grid)` returns `(ells, cl, dl)` the same.
There is one projection since 2026-11-29: `Pipeline`, the DISCO-DJ III
paper's validation and inference pipeline (moved here on 2026-11-28 from
its `scripts/common/disco_spectra.py`), and `cmb_power_spectra` merged into
these steps on `Pipeline`'s numerics. The steps reproduce `Pipeline`'s
spectra to 5e-7 (unlensed), 3e-6 (lensed) and 1e-15 (`C_l^pp`), with and
without its inference settings, with the every-ell spline in double (see
4. for the single-precision steps since). The paper's scripts compose the steps
(`scripts/common/disco_spectra.py`), and `ns-new/run.py --check-basis 256`
reproduced its recorded numbers on them.

Each step is a subpackage of private `_` modules whose `__init__.py` exports
only the names the API pages document (2026-11-29); other stages and the
tests import building blocks from the private modules that define them. `_cosmology.py` and
`_numerics.py` serve every stage. Imports run one way: `grids` imports
`sources`, `transfer` imports `sources`, `spectra` imports `grids`,
`transfer` and `sources`, and `lensing` imports nothing of the package.
`transfer` and `lensing` read the grid they are given without importing
`grids`. Names follow DISCO-EB's style: what a function returns
(`transfer_functions`, `k_grid`), a verb only for a solve (`solve_cmb`), no
`compute_` or `_batch`.

1. **sources/** - The line-of-sight sources, kept by DISCO-EB's solve
   - Sources in CAMB form (monopole + ISW against `j_l`, Doppler against `j_l'`,
     quadrupole/polarization against `j_l''`), evaluated *inside* the modax
     Rodas5P launch: `LineOfSightSources` is a component, passed to
     `eb.solve_eb` as `extra`, and `keep=[LineOfSightSources.keep]` (`m0, m1,
     m2, phi, opacity, kappa, tau`) keeps seven numbers per save and
     trajectory instead of the 50-component state, so a whole batch is one
     launch with no chunking. The list is a class attribute of the component
     (the constant `SOURCE_KEEP` until 2026-11-29): the component has no
     states, since DISCO-EB takes only stateless `extra` components, its
     `provided_names()` include the intermediate `monopole`, and `opacity`,
     `kappa` and `tau` belong to the model's recombination history. `weighted_channels` weights them by the visibility on the
     device, and `cmb_sources` adds the ISW `phi'` as a centered difference
     of the saved potential: the analytic RHS derivative is exact algebra but
     amplifies the solver's state error tenfold at l=2
   - The grid summary's visibility comes from a cubic spline of the
     tabulated opacity whose integral gives kappa (`visibility`). A
     trapezoid of kappa' on the ~3 Mpc save grid was 0.2 percent too large
     through recombination and lowered every C_l by 0.5 percent -- this, not
     RECFAST, was the "1 percent discrepancy" with CLASS (the gauge-invariant
     photon shear matches CLASS to 1e-4 at z=1100; P(k) to 1e-4)
   - `LineOfSightSources` provides `phi` from the sums `delta_rho`,
     `momentum`, `stress` (DISCO-EB's plain convention: densities in units of
     `omega`, Ma & Bertschinger variables) and the three CAMB-form sources
     from `Pi`, `alpha`, `theta_b`, `g`. `solve_eb` compiles them into its
     keep hook, for the batch and for the differentiable path alike (the
     tangent is formed in the kernel, with no history saved), so there is
     one copy of the algebra and every species a model includes enters it.
     Gated against CLASS with one 0.3 eV neutrino
     (`test_power_spectra_match_class_with_massive_neutrinos`: TT within 1
     percent, EE/TE within 2 percent; CLASS gets `T_ncdm = (4/11)^(1/3)`,
     our exact neutrino temperature, and `N_ur` = the massless `N_eff`)
   - `error_weights(model, overrides)`, by state name, is three weights.
     The photon quadrupole and `E_2` take `clip(1/k, 1, 1e4)`: at low k those
     moments are below the scalar `atol = 1e-4`, and without the weights the
     low multipoles of EE and TE are 10 to 40 percent low. They slow only
     the low-k trajectories, which are not the launch's critical path (10
     percent on a batch of 128). The weight was `clip(0.1/k, 1, 1000)` until
     2026-11-03 and left EE at l = 2 1.2 percent low (grid and save grid do
     not move it; only the error control does). Scalar `rtol = atol = 1e-5`
     reaches the same accuracy at 1.8x the cost, a scalar `atol = 1e-8` at
     6x. Every massive-neutrino state `psi` takes zero (2026-11-28): on 32
     `LCDM_MNU` cosmologies (`m_nu` 0.03 to 0.3 eV) the batch went 122 to 69
     ms, the spectra moved by 4e-4 at most, and against CLASS at 0.3 and
     0.06 eV, with and without reionization, every error stayed where it
     was. disco-eb 2.2.0 leaves unnamed states at one. Above `K_MAX_CMB` =
     0.4/Mpc, modes that feed only the lensing potential, every photon and
     neutrino state takes `LENSING_RADIATION_WEIGHT` = 0.01 (2e-5 in
     `C_l^pp`, 58 ms of a batch in place of 73). `overrides` go over the
     first two, and the third over all

2. **grids/** - The grids, shaped by a fiducial cosmology, and every operator on them
   - The grid summary (`tau_star`, `r_s`, `k_D`, ...) reads the opacity and
     the conformal time from one trajectory of the spectra's solve, on a
     logarithmic grid of the scale factor, so it compiles nothing new and
     integrates nothing beside the solve; that is why `grids` imports
     `sources`
   - `Grid.from_fiducial(fiducial, ...)` is `Pipeline.__init__`: `n_k` = 128
     modes of `k_grid` to `K_MAX_CMB`, with uniform steps of 2e-4 below
     0.01/Mpc (`solve_modes`; EE at l < 30 was 1.5 percent off on
     logarithmic modes), plus 16 `LENSING_MODES` to 3/Mpc; the `C_l`
     quadrature on `quadrature_modes` of step 1.9e-4 (2664 modes, uniform in
     k, off the period `pi / chi_star` of `Theta_l^2`; 1500 logarithmic
     modes left TT 3 percent off at l = 2500); 600 saves at `a_save`, the
     scale factors where the fiducial has the conformal times `tau_save`;
     `ELL_NODES`, 125 multipoles to `L_MAX` = 3400 (every l to 30, steps of
     10 to 260 for the first EE trough, which steps of 40 miss by 1.3
     percent). About 12 s, mostly the Bessel rows on the host;
     `cache_dir` pickles the result under a digest of the settings and the
     sources of DISCO-CMB, DISCO-EB and modax. `extrapolate_above` leaves
     the modes past it unsolved and continues `k^2 phi` in `ln k` for the
     Limber integral (the paper's inference uses 1.2)
   - `Grid` is a pytree: the leaves are `Operators` (the Bessel tables in
     chunks of `K_CHUNK` modes with the saves and multipoles each needs,
     `spans`; the band of the ln k spline's curvature operator; `k_band`;
     the late-time taper; the lensing potential's exact and Limber
     operators; the Wigner tables at `LENSING_BETA_MAX` = pi/16; the spline
     matrices onto every multipole), the static aux data `Layout`, NumPy
     arrays compared by identity. A jitted function takes the grid as an
     argument and reads the gigabytes of tables in place; one that closed
     over them would compile them in as constants. Each chunk of the tables
     is a device buffer of its own: a compiled program copies a slice of an
     argument, and a copy of half the table does not fit beside it
   - A short list of `ells` leaves high-k chunks with no multipole in band;
     `spans` gives them `l0 = l1 = 0` (2026-11-29, found by the derivative
     test's ten multipoles to l = 1200)

3. **transfer/** - Line-of-sight integration: `Theta_l(k)`, `E_l(k)` and the lensing potential's
   - `transfer_functions(values, grid)`: each cosmology reaches conformal
     times of its own at the saves, kept as `tau`, and
     `resample_stencil` (JAX, on the device, differentiable in the times)
     puts its sources on the fiducial's `chi` grid stretched by `scale =
     chi_star / chi_star_fiducial`, by a 5-point Lagrange stencil through
     its own points, centred on the point nearest each target
     (`RESAMPLE_STENCIL`; 4 points until 2026-11-19). The fiducial's targets
     sit on its own points, where an even stencil changes sides and leaves a
     kink in the times: the two slopes differed by 15 percent of
     `dD_l/domega_b`, `jax.jvp` returned one and a central difference their
     mean, which is the 5-point slope. `chi_star` is the distance to the
     save of the fiducial's visibility peak, smooth in the parameters. On
     the unstretched shared grid TT came out 2 percent high at l = 2500 for
     a cosmology 1 percent further away
   - `project`: the spline in ln k applied by the band of its curvature
     operator (`_numerics.curvature_band`, `banded`) at `k_fine / scale`,
     then batched products against the table chunks in single precision.
     The tables are stored `(n_k_fine, n_ell, 3, n_chi)`, the operand layout;
     `(n_ell, 3, n_k_fine, n_chi)` made XLA transpose gigabytes per call.
     Modes above `K_LATE` = 0.02 keep their sources until `Z_LATE` = 40 only:
     a reionization Doppler source aliased on the coarse late saves put 2
     percent into TT at l = 2500
   - `lensing_transfer`: the saved Weyl potential against the lensing kernel
     on the unstretched grid, exact below `LIMBER_L_MIN` = 30 (modes to
     `K_MAX_EXACT` = 1.2), Limber above
   - `transfer_functions(values, grid, chunk=4)` (2026-12-14) projects four
     cosmologies at a time in a `jax.lax.map` loop, as `lens` does. A
     compiled program holds the temporaries of every chunk of modes at once,
     and a forward-mode derivative multiplies them by its tangents. For a
     second derivative of 16 cosmologies in seven parameters, 14 tangents
     each, the program's temporaries (`compile().memory_analysis()`) take
     11.7 GiB with `lensed_spectra`'s chunk at 16, 3.7 with it at 4 and 2.0
     with both at 4, at the same time per launch. The test compares a chunk
     with a batch of its size: `project`'s two `einsum`s run at the default
     matmul precision and are 4e-5 (`Theta_l`, 3e-4 for a batch of five)
     and 1e-4 (`E_l`) of the largest off the host's float64 for any batch
     of two or more, 3e-7 for a batch of one or with `precision="highest"`,
     which costs 2 percent of a batch of 128 and moves `D_l` by 1.4e-4. Not
     changed yet
   - Rejected after measurement: FFTLog projection (needs 32768 log-chi points
     to resolve recombination and is an order of magnitude more work than the
     table contraction); in-kernel `Theta_l` accumulation (must solve on the
     fine k grid, 10 s at N=128); piecewise-in-tau solves; a saved history
     with host-side sources

4. **spectra/** - `cmb_power_spectrum` and `solve_cmb`
   - `cmb_power_spectrum(transfers, cosmologies, primordial=None)` returns
     `(cl, dl)`, each a `Spectra` (`tt, te, ee, pp`) at every l from 0 to
     `grid.lmax`: `weighted_spectra` (single-precision products, 12 ms of a
     batch in double after a transpose) at `grid.ells`, then the spline
     matrices, `TT, TE, EE`'s in the grid's dtype and `pp`'s in double.
     The grid's dtype also sets the Limber tilt's (`power_law` takes the
     precision of `k`), and `resample`'s stencil weights take the
     sources'. A double operand promotes a product to double, at a 64th of
     the rate on consumer GPUs. With `v3`'s gathers, banded Limber weights
     and visibility once per cosmology they took the paper's 128-cosmology
     validation case from 141 to 120 ms (2026-11-29), its recorded time,
     and moved the spectra by 1.4e-5. `cl` is in units of `T_cmb^2`, `dl`
     in muK^2 (`pp` as `[l(l+1)]^2 C/2pi`). `primordial(k)` is any function, a
     `power_law` by default from the cosmologies' `A_s`, `n_s`, `k_p`: the
     paper's nested sampling expands in `n_s`. The E-mode transfer is the
     quadrupole source `S_j2` against a fourth Bessel row
     `sqrt((l+2)!/(l-2)!) j_l(x)/x^2` (CAMB's `sources(2)`), tabulated as
     `j_l/x^2` directly so it interpolates through `x = 0`
   - `solve_cmb(cosmologies, grid=None, **solve_kwargs)`;
     without a grid the first cosmology's is built and the last kept
     (`lru_cache(1)`). It runs the three steps as one `jax.jit` program
     with the grid an argument, keyed on `solve_kwargs` (unhashable ones
     run the steps eagerly), and stacks the cosmologies into one array
     per parameter first: a list goes in as one argument per parameter
     and cosmology. With `lensed_spectra`, at B = 128 on the RTX 4070
     SUPER, eager steps took 2.65 ms per cosmology, the list 0.83 and the
     stack 0.43, as the paper's jitted script, plus 0.19 for DISCO-EB to
     build the cosmologies (2026-12-05). The GRAVITAX paper's DISCO times (78.9
     ms at B = 1 on an H200) match the eager path.
     Gated against CLASS at l = 2..1200 (TT 0.5 percent,
     EE and TE 2.2 percent, `tests/test_cmb.py`, with reionization in
     `tests/test_reionization.py`) and, with `lensed_spectra`, every unlensed
     and lensed spectrum and `C_l^pp` within 0.5 percent to l = 2500
     (`tests/test_lensing.py::test_spectra_match_class`)
   - Derivatives: `jax.jacfwd` of a function of the cosmologies, a pytree,
     differentiates in every parameter, and `cosmology.replace` sets the
     derived columns such as `omega_g` for a derivative in them. Many
     directions need `split_derivatives=True` (five columns a thread
     reserved 9 GB and ran the suite out of memory), and every derivative a
     grid in float64 on a short list of `ells`. The uniform quadrature needs no
     finer grid for them: `dD_l/domega_c` is within 0.6 percent of each
     spectrum's largest value of a CLASS central difference at every l to
     1200 (2026-11-29). The old logarithmic quadrature needed 6000 modes; at
     1500 it aliased `j_l(k chi)` and was 27 percent off at l = 1200. A
     finite difference of the same pipeline has the same error, so only
     CLASS shows it, and CLASS needs a relative step of 1e-2: at 1e-3 its own
     noise is 6 to 14 percent of the derivative
   - Second derivatives (2026-12-13, on the modax, numba-enzyme and
     DISCO-EB releases with second-order sensitivities): `jax.jvp` of
     `jax.jvp`, or `jax.jacfwd` of `jax.jacfwd`, exact and with no finite
     difference in the solve. On a float64 grid `d2 D_l` in `omega_b` and
     `omega_c` is within 0.4 percent (TT, TE) and 1.2 percent (EE) of each
     spectrum's largest value of a central difference of the first
     derivative, the difference's own error
     (`test_power_spectra_second_derivatives`). On the float32 grid a pair
     takes 0.31 s and central differences of the first derivative are
     noise. `sources` writes `1 / k^2` as `inv_k * inv_k`: a second sweep
     of `1.0 / (k * k)` divides by `k^8`, below float32 at the five lowest
     modes, and `m0`, `m1` and `phi` were NaN there
   - `--benchmark-disable` makes `benchmark.pedantic` call its target once
     with no warm-up round, so a test that deals its warm-up batch and its
     checked batch out of one iterator checks the wrong batch; the TT test
     reads `benchmark.disabled` and records the batch it ran
   - `test_power_spectra_derivatives` differences at a relative step of 1e-2
     against converged solves (rtol = atol = 1e-6), with a resolvability
     floor of 1e-3 of `D_l`; the dark-energy density moves EE by no more
     than the solve's noise, so its polarization entries are not compared

5. **lensing/** - Lensed TT, TE, EE, BB
   - `lensed_spectra(cl, grid, chunk=32)` is `lens(tt, te, ee, pp, tables)`
     on the grid's Wigner tables: the full-sky correlation-function method
     in the form of CAMB's `CorrFuncFullSky` (isotropic deflection to all
     orders, anisotropic to second order in `C_gl,2`). Only the lensing
     correction enters the quadrature, so the tables keep the angles below
     pi/16 (5e-5) and run in single precision (2e-6, 55 ms of a batch of
     128 saved)
   - The convolution alone reproduces CLASS's lensed TT and EE from CLASS's
     inputs to 5e-4, TE to 3e-4 of `sqrt(TT EE)`, BB to 1 percent. CLASS
     references need `perturbations_sampling_stepsize = 0.01`: at the default
     0.1 CLASS's own `C_2^{pp}` is 1.2 percent low

6. **_numerics.py** - `array_cache`, `trapezoid_weights`, `every_ell` and
   `Spline`, the natural cubic spline on any grid, batched over `y`'s columns
   (`Spline(x, y).evaluate(x_new)`; moved from DISCO-EB on 2026-11-12).
   `curvature_band` and `banded` apply its second-derivative operator as a
   band. `array_cache` keeps two argument sets: the uniform Bessel rows,
   on the host
