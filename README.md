# The Bottleneck of Depolarization

This repository contains Python implementations of an opinion-polarization model, a Friedkin–Johnsen (FJ) control baseline, four exposure strategies, repeated statistical comparisons, network visualization, and scripts for the main and supplementary figures.

## Model workflow

1. `01_initialize_polarization.py` generates a polarized population with a small set of stubborn neutral agents.
2. `02_S0_control.py` adds the S0 FJ baseline on a Watts–Strogatz network.
3. `03_S1_local_neutral.py` applies local neutral exposure to selected agents at low, medium, and high budgets.
4. `04_S2_global_neutral.py` applies global neutral exposure at three mixing strengths.
5. `05_S3_heterogeneous_connection.py` rewires the baseline network at three fractions to increase cross-camp contact.
6. `06_S4_targeted_outreach.py` applies dynamic targeted external outreach to a fixed high-risk candidate set.
7. `07_S4_mechanism_control.py` defines a minimal S4 mechanism-control replay.
8. `08_statistical_tests.py` contains the 30-run S0–S3 comparison and paired Wilcoxon tests with Holm correction.
9. `09_figure_generation/` contains standalone or adapted scripts for the manuscript and SI figures.

`network_generation.py` is a separate utility for drawing a Watts–Strogatz network colored by the F0 opinions and for exporting the F0 opinion histogram.

## Repository layout

```text
.
├── 01_initialize_polarization.py
├── 02_S0_control.py
├── 03_S1_local_neutral.py
├── 04_S2_global_neutral.py
├── 05_S3_heterogeneous_connection.py
├── 06_S4_targeted_outreach.py
├── 07_S4_mechanism_control.py
├── 08_statistical_tests.py
├── network_generation.py
└── 09_figure_generation/
    ├── Fig1.py/
    └── FigS1.py/ ... FigS13.py/
```

The `Fig*.py` entries under `09_figure_generation` are directories, not Python files. Their names are retained exactly as supplied.

## Installation

Use a recent Python 3 environment and install the imported third-party packages:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

The code directly imports NumPy, pandas, SciPy, Matplotlib, and NetworkX. Some S2 scripts attempt an optional Excel export through `pandas.DataFrame.to_excel`; that export also requires a pandas-compatible Excel writer such as `openpyxl`, but failure is caught and CSV output remains available.

## Running the code

Scripts use `if __name__ == "__main__"` entry points and can be launched individually, for example:

```bash
python 01_initialize_polarization.py
python 02_S0_control.py
python 04_S2_global_neutral.py
python 06_S4_targeted_outreach.py
```

Figure scripts must be invoked by their full path, for example:

```bash
python "09_figure_generation/FigS1.py/Figure_S1_local_neutral_exposure_PNAS.py"
```

Several scripts run long simulations and generate plots or large CSV traces. Review their constants and output paths before execution. No model parameters or experimental logic were changed while preparing this repository metadata.

## Important reproducibility and portability notes

The current source tree is not yet fully self-contained:

- `03_S1_local_neutral.py`, `05_S3_heterogeneous_connection.py`, and several SI figure scripts directly import `S0_FJ`, but `S0_FJ.py` is not present in this repository.
- `network_generation.py` searches for `开始极化.py` or `8开始极化.py`; neither file is present. It does not currently reference `01_initialize_polarization.py`.
- `07_S4_mechanism_control.py` points to an obsolete nested path for the S4 source file and therefore cannot load the current top-level `06_S4_targeted_outreach.py`.
- Some figure scripts contain machine-specific paths under `C:\Users\柏秀佩\...` or default output locations on the user's Desktop.
- S2 scripts can fall back to a synthetic bimodal initial state when neither `S0_FJ.py` nor saved Stage A arrays are found. That fallback is operational but is not identical to the manuscript's Stage A realization.

See `REPOSITORY_CHECK_REPORT.md` for the file-by-file audit, missing inputs, random seeds, invalid imports, and GitHub-readiness assessment.

## Static syntax check

The permitted repository-wide static check is:

```bash
python -m compileall .
```

This checks Python syntax only. It does not execute imports, simulations, statistical tests, or plotting workflows.

## License status

A software license has not yet been selected by all manuscript authors. See `LICENSE_PENDING.txt`.
