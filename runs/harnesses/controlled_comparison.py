"""Run one controlled-comparison study model on prepared PROTECT-90 windows."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "classification": (
        "mlp_classifier", "hist_gradient_boosting_classifier", "k_neighbors_classifier",
        "random_forest_classifier", "extra_trees_classifier", "ridge_classifier",
        "logistic_regression",
    ),
    "localization": (
        "stacking_regressor", "mlp_regressor", "voting_regressor",
        "hist_gradient_boosting_regressor", "k_neighbors_regressor",
        "decision_tree_regressor", "extra_trees_regressor",
    ),
}
TARGETS = {"classification": "event_type", "localization": "y_fault_location"}


def command(task, model, window_ms, windows, crop_boundary="fitted_grid"):
    """Build the framework entry-point command for one study configuration."""
    if task not in MODELS or model not in MODELS[task]:
        raise ValueError(f"Model {model!r} is not available for {task!r}")
    if window_ms not in (10, 20, 30, 40, 50):
        raise ValueError("Window length must be 10, 20, 30, 40, or 50 ms")
    if not windows.is_dir():
        raise ValueError(f"Window directory does not exist: {windows}")
    if crop_boundary not in ("fitted_grid", "recorded_timestamps"):
        raise ValueError(f"Unknown crop boundary: {crop_boundary}")
    overrides = [
        sys.executable, str(ROOT / "src/protection_eval/models/run_model.py"),
        f"training.target_label={TARGETS[task]}", f"model.model_name={model}",
        f"window_extraction.window_length={window_ms / 1000:.3f}",
        f"window_extraction.windows_local_dir={windows.resolve()}",
        "window_extraction.step_length_seconds=0.005", "training.n_splits=5",
        "window_extraction.fault_start_only=true", "tracking.mode=disabled",
    ]
    if crop_boundary == "recorded_timestamps":
        overrides.append("+window_extraction.crop_boundary=recorded_timestamps")
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=MODELS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--window-ms", type=int, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--crop-boundary", choices=("fitted_grid", "recorded_timestamps"),
                        default="fitted_grid", help="Crop rule used to build the window partition")
    args = parser.parse_args()
    try:
        args_for_run = command(args.task, args.model, args.window_ms, args.windows, args.crop_boundary)
    except ValueError as exc:
        parser.error(str(exc))
    return subprocess.call(args_for_run)


if __name__ == "__main__":
    raise SystemExit(main())
