<p align="center">
  <img alt="DISCO-CMB logo" src="docs/assets/disco-cmb.png" width="600">
</p>

<h1 align="center">DISCO-CMB</h1>

<!--
The coverage badge reads a gist that the `tests` workflow rewrites on every
push to main; the id below is the repository variable COVERAGE_GIST_ID.
These badges sit above the `overview` snippet marker, so the documentation
site does not repeat them.
-->
<p align="center">
  <a href="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/tests.yml"><img alt="coverage" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fgist.githubusercontent.com%2Flawrenceberry%2Fb451e14a9620fabb0d49c345f13b5414%2Fraw%2Fdiscocmb-coverage.json"></a>
  <a href="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/lint.yml"><img alt="lint" src="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/lint.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/types.yml"><img alt="types" src="https://github.com/cosmo-sims/DISCO-CMB/actions/workflows/types.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/disco-cmb/"><img alt="PyPI" src="https://img.shields.io/pypi/v/disco-cmb"></a>
  <a href="https://pypi.org/project/disco-cmb/"><img alt="Downloads" src="https://img.shields.io/pypi/dm/disco-cmb"></a>
  <a href="https://pypi.org/project/disco-cmb/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/disco-cmb"></a>
  <a href="https://docs.jax.dev/"><img alt="JAX" src="https://img.shields.io/badge/JAX-compatible-3f51b5"></a>
  <a href="https://arxiv.org/abs/2311.03291"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2311.03291-b31b1b.svg"></a>
  <a href="https://www.conventionalcommits.org/en/v1.0.0/"><img alt="Conventional Commits" src="https://img.shields.io/badge/Conventional%20Commits-1.0.0-%23FE5196?logo=conventionalcommits&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="https://cosmo-sims.github.io/DISCO-CMB/">Documentation</a> •
  <a href="https://arxiv.org/abs/2311.03291">DISCO-EB paper</a> •
  <a href="#citation">Citation</a>
</p>

<!-- start:overview -->

DISCO-CMB computes CMB angular power spectra for batches of cosmologies on the GPU. It builds on the Einstein-Boltzmann solver of [DISCO-EB](https://github.com/cosmo-sims/DISCO-EB) and adds line-of-sight integration, the unlensed TT, TE and EE spectra, the lensing potential and the lensed TT, TE, EE and BB spectra.

A single GPU launch evolves every wave mode of every cosmology in a batch, with the line-of-sight sources evaluated inside the solver's kernel. The unlensed TT spectrum agrees with CLASS to 0.25 percent for multipoles 2 to 1200, and JAX can differentiate the spectra with respect to the cosmological parameters.

<!-- end:overview -->

The [documentation](https://cosmo-sims.github.io/DISCO-CMB/) covers the API
and explains how the pipeline fits together.

## Installation

<!-- start:install -->

DISCO-CMB runs on an NVIDIA GPU. Install it from PyPI, which also installs DISCO-EB:

```bash
pip install "disco-cmb[cuda13]"   # or [cuda12], which Python 3.10 needs
```

Without a GPU everything runs on the CPU: DISCO-EB's solve through [modax](https://github.com/lawrenceberry/modax)'s CPU target, one thread per core in single precision as on a GPU, and the projection and lensing in JAX. The solver's derivatives there need numba 0.61:

```bash
pip install disco-cmb "numba==0.61.2" "llvmlite==0.44.0" "numpy<2.3"
export MODAX_TARGET=cpu JAX_PLATFORMS=cpu   # beside an installed CUDA stack
```

AMD GPUs go through modax's HIP target (`MODAX_TARGET=hip`), in single precision too. The test suite passes on an MI300X.

<!-- end:install -->

## Quickstart

<!-- start:quickstart -->

This example computes the spectra of three flat LCDM cosmologies that differ in their spectral index. A cosmology is an instance of a DISCO-EB model, and a batch of cosmologies is a list of such instances. `Grid` holds the wave modes, save times and multipoles, shaped by a fiducial cosmology, with the tables the projection needs. `solve_cmb` computes the unlensed spectra of a batch on it:

```python
from discoeb import LCDM
from discocmb import Grid, solve_cmb

planck = LCDM.from_density_parameters(
    Omega_m=0.3144,
    Omega_b=0.04939,
    H_0=67.32,
    A_s=2.1e-9,
    n_s=0.966,
    T_cmb=2.7255,
    Y_He=0.2454,
    N_eff=3.046,
)
batch = [planck.replace(n_s=n_s) for n_s in (0.95, 0.966, 0.98)]

grid = Grid.from_fiducial(planck)
ells, cl, dl = solve_cmb(batch, grid=grid)
dl.tt  # (3, 3401) in muK^2, from l = 0
```

<!-- end:quickstart -->

## Development

<!-- start:development -->

The repository uses [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cosmo-sims/DISCO-CMB.git
cd DISCO-CMB && uv sync --extra cuda13   # or --extra cuda12
uv run pytest tests         # needs a CUDA GPU
uv run ruff format && uv run ruff check --fix
uv run ty check
uv run pre-commit install   # the checks above, and a commit-message check
```

The documentation (Sphinx with MyST and autodoc) builds in an environment of its own, the package plus the docs group:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-docs
uv sync --no-default-groups --group docs
uv run --no-sync sphinx-autobuild docs docs/_build/html   # live preview
uv run --no-sync sphinx-build -W docs docs/_build/html    # what CI runs
```

<!-- end:development -->

## Citation

<!-- start:citation -->

If you use DISCO-CMB in your research, please cite this repository (see
[CITATION.cff](https://github.com/cosmo-sims/DISCO-CMB/blob/main/CITATION.cff))
and the DISCO-EB article it builds on:

```bibtex
@article{DISCO-EB:2024,
    author = "Hahn, Oliver and List, Florian and Porqueres, Natalia",
    title = "{DISCO-DJ I: a differentiable Einstein-Boltzmann solver for cosmology}",
    eprint = "2311.03291",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    doi = "10.1088/1475-7516/2024/06/063",
    journal = "JCAP",
    volume = "06",
    pages = "063",
    year = "2024"
}
```

<!-- end:citation -->

## License

<!-- start:license -->

DISCO-CMB is released under the
[MIT License](https://github.com/cosmo-sims/DISCO-CMB/blob/main/LICENSE).

<!-- end:license -->
