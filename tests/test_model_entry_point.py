"""Run classification and localization through the framework's training command."""

import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys

from gridwaveforms import open_windows
from gridwaveforms.constants import FAULT_LABEL_TO_ID
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "runs" / "harnesses" / "build_windows_10ms.py"


def run_command(args, cwd, **overrides):
    result = subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        env=dict(os.environ, **overrides),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.fixture(scope="module")
def training_partition(tmp_path_factory):
    work = tmp_path_factory.mktemp("grouped-training")
    source = work / "episodes"
    run_command(["-m", "gridwaveforms.example", source], work)

    recordings = source / "preprocessed_data"
    original = recordings / "1_sample_hv_double_line_90kv.pkl"
    waveform = pd.read_pickle(original)
    annotation = pd.read_csv(source / "hv_double_line_90kv_labels.csv").iloc[0].to_dict()
    labels = []
    for sample_id in range(1, 7):
        episode = waveform.copy()
        episode.iloc[:, 1:] *= 1 + sample_id / 10
        episode.to_pickle(recordings / f"{sample_id}_sample_hv_double_line_90kv.pkl")
        labels.append(dict(annotation, sample_id=sample_id, sc_location=10 * sample_id))
    pd.DataFrame(labels).to_csv(source / "labels.csv", index=False)

    output = work / "windows"
    run_command([HARNESS], work, BUILD10=str(source), OUT10=str(output))
    return output


@pytest.mark.parametrize(
    ("target", "model"),
    [
        ("event_type", "decision_tree_classifier"),
        ("y_fault_location", "decision_tree_regressor"),
    ],
)
def test_grouped_model_command(tmp_path, training_partition, target, model):
    # Both runs can read the fixture. The localization run writes a filtered
    # memmap alongside its input, so give each run its own working partition.

    partition = tmp_path / "windows"
    copytree(training_partition, partition)
    raw, = partition.glob("X_*.raw")
    windows = open_windows(raw)
    assert windows.x.shape == (6 * 31, 64, 12)

    run_command(
        [
            "-m", "protection_eval.models.run_model",
            "dataset.topology=hv_double_line_90kv",
            f"dataset.dataset_directory={tmp_path}",
            f"window_extraction.windows_local_dir={partition}",
            "window_extraction.window_length=0.010",
            "window_extraction.step_length_seconds=0.005",
            "window_extraction.fault_start_only=true",
            "training.n_splits=2",
            f"training.target_label={target}",
            f"model.model_name={model}",
            "tracking.mode=disabled",
            f"hydra.run.dir={tmp_path / 'hydra'}",
        ],
        tmp_path,
        WANDB_MODE="disabled",
    )
    predictions_path, = tmp_path.glob("outputs/**/oof_predictions.parquet")
    predictions = pd.read_parquet(predictions_path)
    metrics = json.loads(predictions_path.with_name("fold_metrics.json").read_text())
    assert len(metrics) == 2

    expected = windows.labels
    if target == "y_fault_location":
        expected = expected.loc[expected["status"] == "fault_start"]
        assert len(expected) == 6
        assert not list(partition.glob("X_fault_only_*.raw"))
        expected_targets = expected["sample_id"] * 10
    else:
        expected_targets = expected["status"].map(
            lambda status: FAULT_LABEL_TO_ID["flt_3ph_shc_ABC" if status == "fault_start" else "no_fault"]
        )

    # Fit a reference model on the known waveform rows, using only training
    # groups in each fold. Compare predictions from the real command.
    estimator = DecisionTreeRegressor if target == "y_fault_location" else DecisionTreeClassifier
    features = windows.x[expected.index.to_numpy()].reshape(len(expected), -1)

    assert len(predictions) == len(expected)
    assert predictions.groupby("sample_id")["fold"].nunique().eq(1).all()
    assert np.isfinite(predictions["y_pred"]).all()
    folds = GroupKFold(n_splits=2).split(expected, groups=expected["sample_id"])
    for fold, (train, test) in enumerate(folds, start=1):
        held_out = predictions.loc[predictions["fold"] == fold]
        reference = expected.iloc[test]
        assert set(held_out["sample_id"]).isdisjoint(expected.iloc[train]["sample_id"])
        for column in ("sample_id", "status", "event_type"):
            assert held_out[column].tolist() == reference[column].tolist()
        np.testing.assert_array_equal(held_out["y_true"], expected_targets.iloc[test])
        scaler = StandardScaler().fit(features[train])
        reference_model = estimator(random_state=42).fit(
            scaler.transform(features[train]), expected_targets.iloc[train]
        )
        np.testing.assert_array_equal(
            held_out["y_pred"], reference_model.predict(scaler.transform(features[test]))
        )
        if target == "y_fault_location":
            assert metrics[fold - 1]["mae"] == pytest.approx(
                mean_absolute_error(held_out["y_true"], held_out["y_pred"])
            )
        else:
            assert metrics[fold - 1]["f1_score"] == pytest.approx(
                f1_score(held_out["y_true"], held_out["y_pred"], average="macro", zero_division=0)
            )


def test_localization_uses_scratch_with_readonly_windows(tmp_path, training_partition):
    import hashlib

    partition = tmp_path / "readonly"
    copytree(training_partition, partition)
    files = [p for p in partition.rglob("*") if p.is_file()]
    before = {p.relative_to(partition): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    partition.chmod(0o555)
    try:
        run_command(
            ["-m", "protection_eval.models.run_model", "dataset.topology=hv_double_line_90kv",
             f"dataset.dataset_directory={tmp_path}", f"window_extraction.windows_local_dir={partition}",
             "window_extraction.window_length=0.010", "window_extraction.step_length_seconds=0.005",
             "window_extraction.fault_start_only=true", "training.n_splits=2",
             "training.target_label=y_fault_location", "model.model_name=decision_tree_regressor",
             "tracking.mode=disabled", f"hydra.run.dir={tmp_path / 'hydra'}"],
            tmp_path, TMPDIR=str(scratch), WANDB_MODE="disabled",
        )
    finally:
        partition.chmod(0o755)
    after = {p.relative_to(partition): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in partition.rglob("*") if p.is_file()}
    assert after == before
    assert not list(scratch.glob("filtered_windows*.raw"))
    assert len(list(tmp_path.glob("outputs/**/oof_predictions.parquet"))) == 1
