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
        cwd=tmp_path, env=dict(os.environ, WANDB_MODE="disabled", PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")),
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


def test_recorded_timestamp_partition_uses_pinned_gridwaveforms(tmp_path, training_partition):
    import json
    import os
    import shutil
    import subprocess
    import sys
    import gridwaveforms

    import pandas as pd

    checkout = Path(gridwaveforms.__file__).resolve().parents[2]
    if (checkout / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
    else:
        from importlib.metadata import distribution

        provenance = distribution("gridwaveforms").read_text("direct_url.json")
        assert provenance is not None, "Install GridWaveforms from the pinned Git revision"
        revision = json.loads(provenance)["vcs_info"]["commit_id"]
    assert revision == "c20d6a3b56666690f7880e6a5a3c3097bc0349e3"
    source = tmp_path / "source"
    shutil.copytree(training_partition.parent / "episodes", source)
    shutil.copyfile(source / "labels.csv", source / "hv_double_line_90kv_labels.csv")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = dict(os.environ, WANDB_MODE="disabled", PYTHONPATH=(
        str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    ))
    build = subprocess.run(
        [sys.executable, "-m", "gridwaveforms.create_windows", "dataset=protect90",
         f"paths.benchmark_root={workspace}", f"dataset.tmp_data_directory={source}",
         "window_extraction.window_length=0.010", "window_extraction.step_length_seconds=0.005",
         "window_extraction.crop_boundary=recorded_timestamps"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=180,
    )
    assert build.returncode == 0, f"{build.stdout}\n{build.stderr}"
    partition, = workspace.rglob("X_*_recorded_timestamps.raw")
    for task, model in (("classification", "ridge_classifier"),
                        ("localization", "decision_tree_regressor")):
        run = subprocess.run(
            [sys.executable, str(ROOT / "runs/harnesses/controlled_comparison.py"),
             "--task", task, "--model", model, "--window-ms", "10",
             "--windows", str(partition.parent), "--crop-boundary", "recorded_timestamps"],
            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=180,
        )
        assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"
        predictions_path, = tmp_path.glob(f"outputs/**/{model}/**/oof_predictions.parquet")
        predictions = pd.read_parquet(predictions_path)
        assert predictions.groupby("sample_id")["fold"].nunique().eq(1).all()
        if task == "localization":
            assert predictions.status.eq("fault_start").all()


def test_all_advertised_models_are_constructible():
    from hydra import compose, initialize_config_dir
    from sklearn.base import is_classifier, is_regressor
    from protection_eval.models.model_utils import create_model_from_name

    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        for task, models in PROFILE.MODELS.items():
            for name in models:
                cfg = compose(config_name="main-config", overrides=[
                    f"model.model_name={name}", f"training.target_label={PROFILE.TARGETS[task]}",
                ])
                model = create_model_from_name(cfg)
                assert (is_classifier(model) if task == "classification" else is_regressor(model)), name
