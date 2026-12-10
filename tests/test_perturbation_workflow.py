"""Exercise the perturbation runner through its real command interface."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from test_model_entry_point import training_partition  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def test_noise_sweep_is_seeded_and_has_clean_controls(tmp_path, training_partition):  # noqa: F811
    windows = tmp_path / "windows"
    shutil.copytree(training_partition, windows)
    results = []
    for run_index in (1, 2):
        output = tmp_path / f"run{run_index}"
        command = [
            sys.executable, "-m", "protection_eval.models.run_perturbation_eval",
            "dataset.topology=hv_double_line_90kv", f"dataset.dataset_directory={tmp_path}",
            f"window_extraction.windows_local_dir={windows}",
            "window_extraction.window_length=0.010", "window_extraction.step_length_seconds=0.005",
            "training.target_label=event_type", "training.n_splits=2",
            "model.model_name=decision_tree_classifier", "tracking.mode=disabled",
            "+perturbation.axes=[noise]", "+perturbation.noise.snr_db=[clean,20]",
            "+perturbation.n_realizations=2", "+perturbation.seed_global=42",
            f"+perturbation.out_dir={output}", f"hydra.run.dir={tmp_path / f'hydra{run_index}'}",
        ]
        process = subprocess.run(command, cwd=tmp_path, env=dict(os.environ, WANDB_MODE="disabled"),
                                 text=True, capture_output=True, timeout=180)
        assert process.returncode == 0, f"{process.stdout}\n{process.stderr}"
        directory = output / "decision_tree_classifier_event_type_W10ms"
        rows = pd.read_parquet(directory / "perturbation_metrics.parquet")
        meta = json.loads((directory / "perturbation_run_meta.json").read_text())
        assert meta["seed_global"] == 42 and meta["n_splits"] == 2
        assert rows.groupby(["fold", "level"]).size().to_dict() == {
            (1, "20"): 2, (1, "clean"): 1, (2, "20"): 2, (2, "clean"): 1,
        }
        assert rows.loc[rows.level.eq("clean"), "identity"].all()
        assert not rows.loc[rows.level.eq("20"), "identity"].any()
        results.append(rows)
    pd.testing.assert_frame_equal(results[0], results[1])
