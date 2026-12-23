# Protection Evaluation Framework

[![Tests](https://github.com/julianoelhaf/protection-eval-framework/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/julianoelhaf/protection-eval-framework/actions/workflows/verify.yml)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-10.1016%2Fj.ijepes.2026.112169-blue.svg)](https://doi.org/10.1016/j.ijepes.2026.112169)

A research framework for evaluating fault classification and localization methods on voltage and current
waveforms. It provides the code and study configurations for
[**A Standardized Framework for Machine Learning in Power System Protection**](https://doi.org/10.1016/j.ijepes.2026.112169)
and a [controlled comparison of fault classification and localization models](runs/README.md#controlled-comparison-of-fault-classification-and-localization).

The studies use [PROTECT-90](https://doi.org/10.5281/zenodo.21109169) and
[GridWaveforms](https://github.com/julianoelhaf/GridWaveforms) to prepare and read waveform windows.
The evaluation groups windows by simulation episode and fits preprocessing separately on each training fold.
This prevents windows from the same episode from being split across training and test folds.

## What you can do

- Train and evaluate classification and localization models with a shared, episode-grouped protocol.
- Run the framework paper's conventional baselines, observability studies and measurement perturbations.
- Run the controlled-comparison study configurations on prepared PROTECT-90 windows.
- Reproduce the 20 ms reference experiment from the original dataset files and trace published tables to
  committed results.

## Installation

Clone the repository and install it from the checkout. Python 3.12.4 is the paper's reference environment;
`scikit-learn==1.8.0` and a GridWaveforms Git revision are pinned by the framework. Git is required for the
GridWaveforms dependency.

```bash
git clone https://github.com/julianoelhaf/protection-eval-framework.git
cd protection-eval-framework
python -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-lock.txt -e ".[dev]"
```

The installable distribution is `protection-eval-framework`; its Python import is `protection_eval`. With
this editable installation, the commands below read the checkout's `config/` directory; an installed wheel or
source archive bundles the same configuration tree. The paper's other dependency versions are recorded in
[`requirements-lock.txt`](requirements-lock.txt). The CNN and MOMENT baselines need separate environments;
see the [reproduction guide](runs/README.md).

## Run a model

Download [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169) and prepare a directory containing
`preprocessed_data/` with the episode pickles and `labels.csv` with the comma-separated scenario labels. The
following builds 10 ms windows with a 5 ms step. Choose an **absolute path that does not yet exist** for the
window directory; the builder creates it outside the input directory.

```bash
DATA=/absolute/path/to/prepared-protect90
WINDOWS=/absolute/path/to/new-windows
BUILD10="$DATA" OUT10="$WINDOWS" python runs/harnesses/build_windows_10ms.py
```

Run a classifier from the controlled-comparison profile:

```bash
python runs/harnesses/controlled_comparison.py \
  --task classification --model ridge_classifier \
  --window-ms 10 --windows "$WINDOWS"
```

The command uses five episode-grouped folds, disables online tracking, and writes predictions and evaluation
outputs under `outputs/` in the current directory. Use a partition with at least five distinct episodes and
suitable class examples for the chosen model. This 10 ms example shows the workflow; it is **not** the paper's
20 ms reference experiment.

Localization and other fault-only runs write a temporary filtered copy of the windows to the system temporary
directory. Set `TMPDIR` to an existing scratch directory with enough free space; a run stops before writing if
the space is insufficient. The copy is removed on normal process exit; an interrupted or killed job may leave
it behind.

For localization, available models and window lengths, or a partition built with the recorded-timestamp crop,
see the [controlled-comparison guide](runs/README.md#controlled-comparison-of-fault-classification-and-localization).
The 20 ms reference recipe below specifies its own data preparation and crop settings.

## Reproduce the studies

| What you want to do | Start here |
| --- | --- |
| Recompute the framework paper's 20 ms MLP result from the original PROTECT-90 files | [20 ms reference recipe](runs/README.md#reproduce-the-20-ms-mlp-cell-from-protect-90) |
| Run the controlled-comparison classification or localization configurations | [Controlled-comparison profile](runs/README.md#controlled-comparison-of-fault-classification-and-localization) |
| Find the framework paper's harnesses, cluster drivers and recorded results | [Reproduction harnesses](runs/README.md) |
| Regenerate manuscript tables from committed evidence | [Table generators](paper/tables/README.md) |
| Check a release against the original data and cluster environments | [Release validation procedure](docs/release-validation.md) |

The framework paper's reference protocol uses five unshuffled episode-grouped folds, train-only scaling,
10–50 ms windows and fault-inception windows for localization. Published results and cross-validation summaries
are stored under [`reports/`](reports/). Exact numerical results can depend on the data preparation and
numerical environment; the reference recipe documents the conditions used for the reported 20 ms result.

## Configuration and tests

The checkout's [Hydra configuration](config/main-config.yaml) controls the dataset, window length, target,
model and tracking. Model implementations and their names are in
[`model_utils.py`](src/protection_eval/models/model_utils.py). Cluster scripts under `hpc/` and `runs/drivers/`
contain site-specific placeholders that must be adapted. The legacy `hpc/` launchers default to the existing
`fcl_psp` Conda environment; set `FRAMEWORK_CONDA_ENV` to use another environment.

```bash
python -m pytest -q
```

The dataset-free tests include synthetic window construction and grouped training checks. The public
[GitHub Actions workflow](.github/workflows/verify.yml) runs the suite on pull requests and pushes to `main`.
The test suite does not rerun every full-data experiment or GPU baseline.

## Citation

If you use the framework, please cite the [framework paper](https://doi.org/10.1016/j.ijepes.2026.112169) and
[PROTECT-90](https://doi.org/10.5281/zenodo.21109169). Machine-readable citations for both are provided in
[`CITATION.cff`](CITATION.cff). The controlled-comparison profile also links to its paper in the
[study guide](runs/README.md#controlled-comparison-of-fault-classification-and-localization).

Funded by the Deutsche Forschungsgemeinschaft (DFG), project 535389056.

## Migration

The package formerly imported as `fcl_psp` is now `protection_eval`. Update imports in scripts and notebooks,
uninstall the old distribution, and reinstall this checkout. There is no old-name alias; archived reports retain
their historical content.

## Contact and license

Julian Oelhaf · [julian.oelhaf@fau.de](mailto:julian.oelhaf@fau.de) ·
[Website](https://lme.tf.fau.de/persons/julian-oelhaf/)

Released under the [MIT License](LICENSE).
