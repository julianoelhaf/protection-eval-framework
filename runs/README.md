# Reproduction harnesses

These are the exact scripts that (re)generate the paper's reported numbers under the **pinned environment**
(`scikit-learn==1.8.0`, `requirements-lock.txt`), the deterministic episode-grouped `GroupKFold` split, and the
per-fold train-only `StandardScaler`. They are committed as **provenance**: every regenerated number can be
traced from the metric-computing line in these files to the output file under `reports/runs/` that the value
was read from.

The historical cluster harnesses use the path placeholders listed below. The 20 ms
reproduction command accepts explicit paths from a fresh checkout.

## Reproduce the 20 ms MLP cell from PROTECT-90

Install the framework under Linux with Python 3.12.4 and the
[paper's dependency lock](../requirements-lock.txt):

```sh
python -m pip install -c requirements-lock.txt -e .
```

Download the original waveform ZIP and scenario CSV from
[PROTECT-90 v1.0.0 on Zenodo](https://zenodo.org/records/21109169). Keep both files
in one directory and choose a separate work directory. The ZIP is about 12 GB
and the 20 ms waveform is about 6.4 GB. Allow additional space for extracted
episodes and intermediate batches.

```sh
DATA=/absolute/path/to/PROTECT-90-downloads
WORK=/absolute/path/to/reference-20ms-work
python runs/harnesses/reproduce_reference_20ms.py build --data-dir "$DATA" --work-dir "$WORK"
python runs/harnesses/reproduce_reference_20ms.py verify --work-dir "$WORK"
python runs/harnesses/reproduce_reference_20ms.py run --work-dir "$WORK" --threads 32
```

Request 32 CPUs for the reference run and run these commands on a compute
node. The archived 20 ms MLP run took about 45 minutes in that environment.
The verification run matched all five archived fold scores to four decimals
with 32 threads and both OpenBLAS libraries using the Haswell kernel.

Fold scores can differ with the thread count, OpenBLAS kernel, and numerical
environment even when the input digests match. On another node, forcing the
Haswell kernel reproduced the first fold. Portability across all five folds
under that setting remains unverified. The run records the numerical stack
and actual thread pools in `run.json`.

The build uses 20 ms sliding windows, a 5 ms stride, the legacy alignment, and
an inclusive crop based on recorded timestamps 80 ms before and after the
event. It verifies the complete waveform, label, and fold digests in
[`reference_20ms_mlp.json`](../config/paper/reference_20ms_mlp.json).
The label digest uses those columns in their listed order followed by
`fault_class`, preserving waveform row order. The fold digest uses
`sample_id,fold` sorted by `sample_id`. Both use UTF-8 CSV with a header, LF
line endings, and no index column. The label CSV uses `%.17g` for floats.

The MLP evaluates all 261,638 windows, including 27,066 fault-inception
windows. Each episode belongs to one test fold and each scaler is fitted on
that fold's training windows. The run writes `episode_folds.csv`,
`oof_predictions.parquet`, `scores.json`, and `run.json` in `$WORK/run`.
It compares all five macro-F1 scores, the mean, and population standard
deviation with the [archived log](../reports/runs/repro_fc.txt). The expected
paper cell is **0.991 ± 0.001**. A successful comparison writes
`comparison.json`. To verify saved predictions and scores again, rerun
`verify` with that work directory.

The [table generator](../paper/tables/table_reference_20ms.py) formats the
archived reports. Use the workflow above to recompute the 20 ms MLP result
from the release files.

## Layout
- `harnesses/` — the Python that loads windows, runs the pinned CV pipeline, computes the metric, and appends a
  tagged line to a results file under `reports/runs/`.
- `drivers/` — the SLURM `sbatch` launchers + `*_cmds.txt` / `*_joblist.txt` job lists that invoked them.

## Environment variables (harnesses)
- `WINDIR` — window directory (default `/path/to/datasets/PROTECT-90/windows/PROTECT-90`).
- `RUN_OUT` — results file to append to (see map below).
- `CFG_DIR` — hardcoded to the repo `config/` (Hydra config root) inside each harness.

## Tag → paper table → output file map
| Harness | Driver | Output (`reports/runs/`) | Tags | Paper table(s) |
|---|---|---|---|---|
| `smoke_reproduce.py` | `slurm_fc_repro.sbatch`, `slurm_fl.sbatch` | `repro_fc.txt`, `repro_fl.txt` | `=== <target> <model> W=<w>` | `tab:reference_20ms`; timing 20/50 ms |
| `run_fc.py` | `run_fc.sbatch` + `run_joblist.txt` | `run_fc_results.txt` | `tim_{mlp,gb}_W{30,40}`, `abl_*` | `tab:fc_timing_sensitivity` (30/40 ms); App-B ablations |
| `run_fc.py` | `run_tim10.sbatch` + `tim10_cmds.txt` | `run_tim10_results.txt` | `tim10_{fc,fl}_{mlp,gb,knn,ridge}` | timing 10 ms row (FC+FL) |
| `run_obs.py` | `run_obs.sbatch` + `obs_cmds.txt` | `run_obs_results.txt` | `obs_{task}_{model}_{s#\|p#-#}_W{w}` | `tab:fc_observability`, `tab:fl_observability` |
| `run_runtime.py` | `run_runtime.sbatch` | `run_runtime_results.txt` | `rt_{fc,fl}_{mlp,gb}_W{20,50}` | `tab:fc_runtime_compact`, `tab:fl_runtime_compact` |
| `b4_generalization.py` | `b4.sbatch` + `b4_joblist.txt` | `b4_generalization_results.txt` | `b4_{fc,fl}_{mlp,gb}_{hi,lo}` | `tab:generalization_shift` |
| `build_windows_10ms.py` | `run_build10.sbatch` | `BUILD10` prepared episodes and `OUT10` new output directory | — | prerequisite for `tim10_*` |
| `plot_perturbation.py` | — | (fidelity figures) | — | `tab:fidelity_*` figures |

The reduced-observability rows are **derived**: the paper's "single relay" cell is the mean of the 8
single-relay `obs_*_s0..s7` runs, and "relay pair" the mean over the same-line terminal pairs
(`[(0,2),(4,6),(1,3),(5,7)]`). The dashboard recomputes these aggregates and asserts they match the printed
value.

## Run logs (`logs/`)
The raw SLURM per-job console logs are retained in the authors' internal repository — the audit chain is only
complete if the run itself is inspectable, not just its parsed result. Each log records the run's tag, the full
Hydra override string, timestamps, the execution node, and any traceback. **They are not part of this public
release** (they carry site-specific hostnames and absolute scratch paths); the aggregated results they produced
are the `reports/` files published here. The campaign map below documents that chain.

| `logs/` subdir | Campaign | Driver | → results file |
|---|---|---|---|
| `run_fc/` | timing 30/40 ms + App-B ablations | `drivers/run_fc.sbatch` | `reports/runs/run_fc_results.txt` |
| `b4/` | operating-point-shift generalization | `drivers/b4.sbatch` | `reports/runs/b4_generalization_results.txt` |
| `obs/` | reduced-observability sweep | `drivers/run_obs.sbatch` | `reports/runs/run_obs_results.txt` |
| `runtime/`, `tim10/` | runtime + 10 ms timing | `run_runtime.sbatch` / `run_tim10.sbatch` | added on completion |

**Policy:** raw per-run logs are recorded as each run finishes; parsed/aggregated result files are committed
once their array completes (so no partial aggregate is ever shown). The tag on line _N_ of a driver's
`*_cmds.txt` maps to array task _N_ → `logs/<campaign>/<name>_<N>.out`.

**Lifecycle logging.** The harnesses log the full run to stdout (→ the committed `.out`):
`RUN`/`ENV` (overrides, sklearn/python version, seed, folds) → `LOAD` → `DATA` (shapes, N, features, classes) →
per-fold `FOLD` (train/test sizes, scaler/fit/predict seconds, per-fold metric) → the parsed metric line →
`DONE`. The metric line alone is appended to the results file, so the dashboard parser is unaffected.
_Note:_ the **initial** campaign (`run_fc`, `b4`, `obs`) ran on the earlier lean harnesses, so its committed
logs show data-loading + the aggregate only; the lifecycle logging above applies to all subsequent runs
(the Phase-2 stride / FL-50 ms-ablation / diagnostics harnesses and any re-runs).

## Controlled comparison of fault classification and localization

The controlled-comparison study evaluates classical and neural-network models on
PROTECT-90 windows at 10, 20, 30, 40, and 50 ms. The profile uses five
episode-grouped folds, a 5 ms stride, and training-fold-only scaling. Classification
uses the fault class target. Localization uses fault-inception windows and reports
mean absolute error in percent of line length. See the [paper](https://arxiv.org/abs/2510.00831v2).

Install the framework as described in the main README and prepare GridWaveforms
partitions for the desired window lengths using the [GridWaveforms guide](https://github.com/julianoelhaf/GridWaveforms/blob/c20d6a3b56666690f7880e6a5a3c3097bc0349e3/docs/guide.md#prepare-a-protect-90-partition). For example, the 20 ms reference build
above creates a recorded-timestamp partition. Pass `--crop-boundary recorded_timestamps`
when using that build. The default `fitted_grid` selects the standard GridWaveforms
partition. Point `WINDOWS` at the directory containing
the `X_*.raw` and `y_*.parquet` files. Then run one model and window length:

```bash
WINDOWS=/absolute/path/to/windows
python runs/harnesses/controlled_comparison.py --task classification \
  --model mlp_classifier --window-ms 20 --windows "$WINDOWS" --crop-boundary recorded_timestamps
python runs/harnesses/controlled_comparison.py --task localization \
  --model mlp_regressor --window-ms 20 --windows "$WINDOWS" --crop-boundary recorded_timestamps
```

Run `python runs/harnesses/controlled_comparison.py --help` for the interface.
The script lists the supported paper model names in `MODELS` and invokes the standard
framework training entry point with tracking disabled. Predictions and evaluation
outputs are written under `outputs/` in the current directory. The profile makes the
study methods available using the current public data and framework. Numerical
results can vary with data preparation, library versions, and numerical environment.
