"""Exercise conventional baseline commands on synthetic four-line recordings."""

import json
import os
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from test_model_entry_point import training_partition  # noqa: F401


@pytest.fixture(scope="module")
def four_line_partition(tmp_path_factory, training_partition):  # noqa: F811
    root = tmp_path_factory.mktemp("four-line")
    source = root / "episodes"
    shutil.copytree(training_partition.parent / "episodes", source)
    labels = pd.read_csv(source / "labels.csv")
    labels["fault_target"] = "Line_1_2_a"
    for prefix in ("line_1_2_a", "line_1_2_b", "line_2_3_a", "line_2_3_b"):
        for suffix, value in (("length", 10.0), ("rline", 0.1), ("xline", 0.4),
                              ("rline0", 0.2), ("xline0", 1.0),
                              ("cline", 0.01), ("cline0", 0.01)):
            labels[f"{prefix}_{suffix}"] = value
    labels.to_csv(source / "labels.csv", index=False)
    labels.to_csv(source / "hv_double_line_90kv_labels.csv", index=False)
    for path in (source / "preprocessed_data").glob("*.pkl"):
        original = pd.read_pickle(path)
        columns = {"time_s": original["time_s"]}
        for left, right in ((1, 2), (2, 3)):
            for circuit in ("A", "B"):
                for terminal, source_bus in ((left, 1), (right, 2)):
                    for quantity, unit in (("cur", "A"), ("vol", "V")):
                        for phase in (1, 2, 3):
                            name = f"Bus_{terminal}_Line_{left:02d}_{right:02d}{circuit}_{quantity}_L{phase}_{unit}"
                            old = f"Bus_{source_bus}_Line_01_02A_{quantity}_L{phase}_{unit}"
                            columns[name] = original[old]
        pd.DataFrame(columns).to_pickle(path)
    workspace = root / "workspace"
    workspace.mkdir()
    run = subprocess.run([
        sys.executable, "-m", "gridwaveforms.create_windows", "dataset=protect90",
        f"paths.benchmark_root={workspace}", f"dataset.tmp_data_directory={source}",
        "window_extraction.window_length=0.020", "window_extraction.step_length_seconds=0.005",
    ], cwd=root, env=dict(os.environ, WANDB_MODE="disabled"), text=True, capture_output=True, timeout=180)
    assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"
    raw, = workspace.rglob("X_*.raw")
    return raw.parent, source / "labels.csv"


@pytest.mark.parametrize("task,target,metric", [
    ("fc", "event_type", "macro_f1"),
    ("fl_two_ended", "y_fault_location", "mae_percent_line"),
])
def test_conventional_runner_writes_grouped_fold_results(tmp_path, four_line_partition, task, target, metric):
    windows, labels = four_line_partition
    output = tmp_path / "baseline"
    run = subprocess.run([
        sys.executable, "-m", "protection_eval.baselines.run_conventional_baselines",
        "dataset.topology=hv_double_line_90kv", f"dataset.dataset_directory={tmp_path}",
        f"window_extraction.windows_local_dir={windows}",
        "window_extraction.window_length=0.020", "window_extraction.step_length_seconds=0.005",
        f"training.target_label={target}", "training.n_splits=2", "tracking.mode=disabled",
        f"+baseline.task={task}", f"+baseline.out_dir={output}",
        f"+baseline.labels_csv_path={labels}", f"hydra.run.dir={tmp_path / 'hydra'}",
    ], cwd=tmp_path, env=dict(os.environ, WANDB_MODE="disabled"), text=True, capture_output=True, timeout=180)
    assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"
    result = output / f"{task}_W20ms"
    summary = json.loads((result / "cv_summary.json").read_text())
    folds = pd.read_csv(result / "cv_results.csv")
    assert summary["task"] == task and summary["metric"] == metric
    assert folds["fold"].tolist() == [1, 2]
    if task == "fl_two_ended":
        assert folds["n_episodes"].sum() == 6
