# Histogram gradient boosting under fault-resistance shift

Supplement version **1.0.0** extends Table C.1 of *A Standardized Framework for Machine Learning in Power System Protection*. The public reference tag v1.0.0 contains the framework, the original one-seed GB results, the MLP results and the five-fold in-distribution (ID) reference. This supplement adds 20 GB results for seeds 0–4 and four separate seed-42 controls. [Paper](https://doi.org/10.1016/j.ijepes.2026.112169) · [Framework v1.0.0 source tag](https://github.com/julianoelhaf/protection-eval-framework/tree/v1.0.0)

## Results and interpretation

See the [generated table](tables/table_c1.md), [full GB aggregation](tables/gb_summary.csv) and [seed-42 comparison](tables/seed42_check.csv). All four seed-42 controls match the archived results to four decimal places. For fault classification (FC), each sweep seed produced a lower macro-F1 than seed 42 in the same split. Relative to the archived GB ID reference of 0.7447, the mean macro-F1 decreased by 0.0263 on the high-resistance holdout and 0.0344 on the low-resistance holdout. For fault localization (FL), the directional pattern persists, with higher MAE on the high-resistance holdout. The ID results come from episode-grouped five-fold cross-validation and provide a descriptive comparison.

## Dataset and protocol

The experiment used 9,022 PROTECT-90 v1.0.0 simulation episodes. The inputs were 20 ms windows with a 5 ms stride, 6.4 kHz sampling and 48 channels. FC uses all eligible windows and FL uses the valid fault-onset windows. A StandardScaler fitted to each outer training set transforms the associated test windows. The dataset, episode labels and upstream documentation are available from the release record. [PROTECT-90 v1.0.0](https://doi.org/10.5281/zenodo.21109169)

| Test split | Threshold in ohms | Train episodes | Test episodes | FC train/test windows | FL train/test windows |
|---|---:|---:|---:|---:|---:|
| High Rf, strictly above p80 | 7.968498750378663 | 7,217 | 1,805 | 209,293 / 52,345 | 21,651 / 5,415 |
| Low Rf, strictly below p20 | 2.115373565617462 | 7,217 | 1,805 | 209,293 / 52,345 | 21,651 / 5,415 |

Thresholds are linearly interpolated empirical percentiles of episode resistances. The complement of each test set is its training set. Each split has zero train–test episode overlap, and its episode assignments are fixed across tasks and seeds. The split digests hash sorted episode IDs encoded as signed little-endian 64-bit integers.

With scikit-learn 1.8.0, early stopping used a seed-dependent internal validation sample of 10% of the outer training windows. FC uses class stratification with 20,930 validation windows and 188,363 fitting windows. FL uses 2,166 validation windows and 19,485 fitting windows without stratification. These samples are drawn at window level within the outer training set. Both fitting sizes are below the 200,000-window binning subsample threshold. FC used 12–31 boosting iterations across all 12 fits. All 12 FL fits reached 100 iterations. [Estimator settings, split evidence and software versions](protocol.json)

The GB aggregate uses the five rows per task and split in `seeds_0_4.csv`. The population SD is the square root of the sum of squared deviations from the mean divided by 5. It describes variation across model seeds on each fixed test set. `seed_42_controls.csv` provides the four control runs separately. The `n_iterations` column records the number of boosting iterations. `reference_values.json` contains the inherited ID and MLP values and the historical GB controls, with checksums for their public source files. [Historical OOD metrics](https://raw.githubusercontent.com/julianoelhaf/protection-eval-framework/v1.0.0/reports/runs/b4_generalization_seeds_results.txt) · [FC ID reference](https://raw.githubusercontent.com/julianoelhaf/protection-eval-framework/v1.0.0/reports/runs/repro_fc.txt) · [FL ID reference](https://raw.githubusercontent.com/julianoelhaf/protection-eval-framework/v1.0.0/reports/runs/repro_fl.txt)

## Regenerate and verify

Run from the package root with Python 3.12. The scripts use the standard library and read the included CSV and JSON files. Table generation is offline and requires neither waveform downloads nor model training.

```sh
python -B aggregate.py --out regenerated
python -B verify.py
```

The first command creates a new directory containing `gb_summary.csv`, `seed42_check.csv` and `table_c1.md`. The second verifies SHA-256, regenerates the same three files in a temporary directory, compares them byte for byte with `tables/` and independently recalculates the means and population SDs using exact rational variance. Expected control and classification values are recorded in [VERIFICATION.txt](VERIFICATION.txt).

For an optional split and source check, download the episode-label CSV from PROTECT-90 v1.0.0 and obtain the public v1.0.0 framework source. Replace the argument values with the paths to those downloads. The check uses the episode labels only. The waveforms remain at the dataset publisher.

```sh
python -B verify.py --episode-labels hv_double_line_90kv_labels.csv --reference-repo framework-v1.0.0
```

## Licences

The supplement's analysis and verification code follows the source project's [BSD 3-Clause licence](LICENSE). The public v1.0.0 framework source has its own [MIT licence](https://raw.githubusercontent.com/julianoelhaf/protection-eval-framework/v1.0.0/LICENSE). PROTECT-90 is distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The package carries derived numerical results and attributed published reference values.
