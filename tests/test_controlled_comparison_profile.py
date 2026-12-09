"""Check the paper profile selects runnable framework configurations."""

import importlib.util
from pathlib import Path

import pytest
from test_model_entry_point import training_partition  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "controlled_comparison", ROOT / "runs/harnesses/controlled_comparison.py"
)
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


@pytest.mark.parametrize("task,model,target", [
    ("classification", "mlp_classifier", "event_type"),
    ("localization", "mlp_regressor", "y_fault_location"),
])
def test_profile_selects_framework_study_configuration(tmp_path, task, model, target):
    result = PROFILE.command(task, model, 20, tmp_path)
    assert f"training.target_label={target}" in result
    assert f"model.model_name={model}" in result
    assert "window_extraction.window_length=0.020" in result
    assert "window_extraction.step_length_seconds=0.005" in result
    assert "window_extraction.fault_start_only=true" in result
    assert "training.n_splits=5" in result
    assert f"window_extraction.windows_local_dir={tmp_path}" in result


def test_profile_rejects_wrong_model_for_task(tmp_path):
    with pytest.raises(ValueError, match="not available"):
        PROFILE.command("classification", "mlp_regressor", 20, tmp_path)


def test_profile_rejects_unknown_window(tmp_path):
    with pytest.raises(ValueError, match="Window length"):
        PROFILE.command("classification", "mlp_classifier", 25, tmp_path)


@pytest.mark.parametrize("task,model", [
    ("classification", "ridge_classifier"),
    ("localization", "decision_tree_regressor"),
])
def test_profile_runs_training_on_grouped_waveforms(tmp_path, training_partition, task, model):
    import json
    import os
    import shutil
    import subprocess
    import sys

    import pandas as pd

    windows = tmp_path / "windows"
    shutil.copytree(training_partition, windows)
    script = ROOT / "runs/harnesses/controlled_comparison.py"
    result = subprocess.run(
        [sys.executable, str(script), "--task", task, "--model", model,
         "--window-ms", "10", "--windows", str(windows)],
        cwd=tmp_path, env=dict(os.environ, WANDB_MODE="disabled", PYTHONPATH=str(ROOT / "src")),
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    predictions_path, = tmp_path.glob("outputs/**/oof_predictions.parquet")
    predictions = pd.read_parquet(predictions_path)
    metrics = json.loads(predictions_path.with_name("fold_metrics.json").read_text())
    assert len(metrics) == 5
    assert predictions.groupby("sample_id")["fold"].nunique().eq(1).all()
    if task == "localization":
        assert len(predictions) == 6
        assert predictions.status.eq("fault_start").all()
    else:
        assert len(predictions) == 6 * 31
        assert predictions.status.eq("fault_start").sum() == 6
