<p align="center">
  <img src="https://raw.githubusercontent.com/Ilya-Garanov-WorkingAcc/PANDA_Package/main/assets/panda-logo.png" alt="PANDA — Predicting Angle from Nanoscale Density Analysis" width="640">
</p>

# PANDA: Contact angles from molecular dynamics

[![Documentation](https://img.shields.io/badge/docs-online-0072B2?style=flat-square&logo=readthedocs&logoColor=white)](https://vandyshge.github.io/PANDA_Package/)
[![CI](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/panda-md?style=flat-square&logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/panda-md/)
[![Method paper](https://img.shields.io/badge/DOI-10.1016%2Fj.colsurfa.2024.135994-A63D40?style=flat-square)](https://doi.org/10.1016/j.colsurfa.2024.135994)

**P**redicting **A**ngle from **N**anoscale **D**ensity **A**nalysis — a Python library that determines the
contact angle and the interface shape of liquids confined in pores from one-dimensional density profiles
of molecular simulations.

PANDA supports slit, triangular, square and cylindrical pores. It combines profile fitting, time-block
analysis, morphology comparison and stability diagrams, with a Python API and the `panda` command line.

[Documentation](https://vandyshge.github.io/PANDA_Package/) ·
[Quick start](https://vandyshge.github.io/PANDA_Package/quickstart.html) ·
[Examples](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/tree/main/examples) ·
[Method paper](https://doi.org/10.1016/j.colsurfa.2024.135994) ·
[Changelog](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/blob/main/CHANGELOG.md)

## Installation

Requires Python 3.10 or later.

```bash
pip install panda-md
```

For reading MD trajectories and producing figures, install the optional dependencies:

```bash
pip install "panda-md[md,plot]"
```

## Quick start

Fit a synthetic density profile to recover its contact angle:

```python
import panda_md as panda

pore = panda.SlitPore(width_nm=8.0, length_nm=16.0)
roll = pore.interface("roll")
profile = panda.synthetic_profile(roll, {"theta": 120.0, "delta": 0.03, "phi": 0.4}, density_bulk_per_nm3=30.0)
result = roll.fit(profile, optimize=["theta", "delta"], density_bulk_per_nm3=30.0)
print(result)
```

For a real-trajectory walkthrough, open [demo.ipynb](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/blob/main/examples/demo.ipynb).
The [test notebook](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/blob/main/examples/test_panda.ipynb) exercises the full analysis workflow.

The synthetic and saved MD roll listings from the PANDA CPC article can be reproduced with the
[article examples](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/tree/main/examples#reproduce-the-cpc-article).

### From an MD trajectory

```python
import panda_md as panda
traj = panda.load_trajectory("system.tpr", "system.xtc")
pore = panda.SlitPore.from_trajectory(traj, walls="resname GRAPHITE")
profiles = panda.density_profile(traj, pore, "resname WATER and name OW", start="2 ns", block="1 ns")
result = pore.interface("roll").fit(profiles.mean(), density_bulk_per_nm3=33.1)
spec = panda.FitSpec(density_bulk_per_nm3=33.1)
print(panda.fit_blocks(pore.interface("roll"), profiles, spec))  # θ over blocks, mean ± error
print(panda.compare_shapes(pore, profiles.mean(), spec))  # all shapes of the pore ranked by fit loss
water_map = panda.density_map(traj, pore, "resname WATER and name OW", shape="roll")  # roll axis at x = 0
```

Any format MDAnalysis reads works: GROMACS (`.tpr`/`.gro` + `.xtc`/`.trr`), LAMMPS (`.data` + `.lammpstrj`) and
others; see the [trajectory guide](https://vandyshge.github.io/PANDA_Package/trajectories.html).

### From a phase-field snapshot

`panda run phase-field.toml` reads a JPhaseField slit-pore density file and its sibling `case.toml`.
The raw field is little-endian float32 in kg/m³, with x varying fastest. PANDA reads `shape_xyz`, `h_um`
and `time_ms` from the sidecar, averages each xy plane, and divides by the supplied pure-phase density.
Set the bulk density for your simulation and choose the fitted morphology.

```toml
[pore]
type = "slit"

[profile]
phase_field = "case/rho2.raw"
bulk_density_kg_m3 = 800.0
output = "profiles.npz"
pore_output = "pore.json"

[fit]
shape = "roll"
optimize = ["theta"]
fixed = { delta = 0.0 }
blocks = true
output = "result.json"
```

For a series from the same simulation and grid, list the raw files in increasing time order in `phase_field`
and set `block` as for MD. Times and block lengths can be given in ps or with units such as `"75 us"`.
One snapshot gives one block. The standard error over blocks requires enough independent blocks from a stationary
portion of the run. `panda_md.phase_field_profile(..., bulk_density_kg_m3=800.0)` returns the slit and its
`ProfileSet` for the Python workflow. For an API fit or a later `panda fit` on the saved profile, use an equivalent
bulk density of `1.0` (`density_bulk_per_nm3=1.0` or `--rho-bulk 1`).

Plots (`pip install 'panda-md[plot]'`): `from panda_md.plotting import plot_fit, plot_density_map` — and the
accuracy of the method on synthetic data is in the [validation report](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/blob/main/validation/REPORT.md).

## Command line

The same pipeline from the shell (`panda --help`, `panda COMMAND --help`):

```bash
panda shapes --pore slit      # pore fields, shapes, their parameters, bounds, regimes, symmetry axes
# profiles by time blocks; without -g/--pore-file the pore (slit, cylinder) is measured from the wall atoms
panda profile system.tpr system.xtc --walls "resname GRAPHITE" --select "resname WATER and name OW" \
      --start "2 ns" --block "1 ns" -o water.npz --pore-output pore.json
panda fit water.npz --pore-file pore.json --shape roll --rho-bulk 33.1 --blocks -o result.json --plot fit.png
panda fit water.npz --pore-file pore.json --shape auto --rho-bulk 33.1    # every shape of the pore, best first
panda run panda.toml          # profile + fit from one settings file
```

Model parameters are set the same way for every shape: `--optimize theta,delta`, `--fix phi=0.5`,
`--bounds theta=100:180`. Pore dimensions: `--pore-file pore.json` or `-g width_nm=8 -g length_nm=16`.
`-o result.json` holds `{"fit": …, "blocks": …, "comparison": …}`: the fit of the (block-averaged) profile, the
fit of every block with `--blocks`, the shape ranking with `--shape auto`. A `.csv` profile from another program
needs no header: columns are coordinate (nm), density (nm⁻³) and, optionally, its error.
Exit code: 0 — success, 1 — input error, 2 — the fit finished but raised problem flags (at a bound, outside the
shape's existence domain, θ at 90°, optimizer failure).

`panda.toml` (paths are relative to the file):

```toml
[pore]
type = "slit"
wall_selection = "resname GRAPHITE"   # no dimensions: measured from the walls

[profile]
topology = "system.tpr"
trajectory = ["system.xtc"]
select = "resname WATER and name OW"
start = "2 ns"
block = "1 ns"
output = "water.npz"
pore_output = "pore.json"

[fit]                                 # every FitSpec field, plus shape, blocks, output, plot
shape = "roll"
density_bulk_per_nm3 = 33.1
blocks = true
output = "result.json"
```

## Method

Two immiscible liquids in a pore form one of a few interface shapes (droplet, doughnut, worm, roll,
perforation, layer). For each shape the density profile across the pore is described as a
function of the contact angle θ, the wetting-layer thickness δ and the volume fraction φ. PANDA fits this
model profile to the profile measured in a simulation, so the position of the interface never has to
be located explicitly.

References:

- A. Semenchuk, N. Kondratyuk, I. Kopanichuk, *PANDA: Predicting angle from nanoscale density analysis*,
  Colloids Surf. A 708 (2025) 135994. https://doi.org/10.1016/j.colsurfa.2024.135994
- A. Semenchuk, N. Kondratyuk, K. Gerke, I. Kopanichuk, *Towards reproducible wetting studies: Automated
  contact angle determination by molecular simulations*, Colloids Surf. A 725 (2025) 137586.
  https://doi.org/10.1016/j.colsurfa.2025.137586

## Supported models and scope

The package is alpha software. Supported geometries and their shape-specific profiles, surface areas and
existence conditions are described in the [documentation](https://vandyshge.github.io/PANDA_Package/).
Formulas for the wetting regime θ < 90° are not derived for the slit and cylinder shapes.

## Development

The project is managed with [uv](https://docs.astral.sh/uv/).

```bash
make install     # create .venv with the package and the dev tools
make check       # black + ruff + mypy + pytest (the same checks CI runs)
make test-env    # run tests in a separate clean environment (package + test group only)
make build       # build sdist and wheel into dist/
make wheel-check # install the built wheel into an isolated environment and import it
make help        # all commands
```

Dependency groups in `pyproject.toml`: `test` (pytest), `lint` (black, ruff, mypy), `dev` (both, installed by
default). They are not part of the published package.

## Repository layout

```
src/panda_md/   the package (typed, ships py.typed)
tests/          pytest tests (what each suite checks: tests/README.md)
examples/       runnable scripts and a settings file for `panda run`
validation/     accuracy of the method on synthetic data (REPORT.md, figures)
docs/manual/    user documentation (mkdocs)
```

## Previous version

The original research code lives at https://github.com/FlufffyMelon/PANDA.

## How to cite

Cite the method paper (Semenchuk, Kondratyuk, Kopanichuk, Colloids Surf. A 708 (2025) 135994) and the software;
metadata for both are in [CITATION.cff](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/blob/main/CITATION.cff).

## License

MIT, see [LICENSE](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_Package/blob/main/LICENSE).
