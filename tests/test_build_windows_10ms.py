"""Exercise the public framework builder and loader on a generated recording."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from gridwaveforms import open_windows
from gridwaveforms.windows_helper import load_windows_and_labels
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "runs" / "harnesses" / "build_windows_10ms.py"


def test_public_build_and_load(tmp_path):
    source = tmp_path / "input"
    output = tmp_path / "output"
    subprocess.run([sys.executable, "-m", "gridwaveforms.example", source], cwd=tmp_path, check=True)
    shutil.copyfile(source / "hv_double_line_90kv_labels.csv", source / "labels.csv")
    env = dict(os.environ, BUILD10=str(source), OUT10=str(output))

    result = subprocess.run(
        [sys.executable, HARNESS], cwd=tmp_path, env=env, capture_output=True, text=True, check=True
    )
    raw, = output.glob("X_*.raw")
    assert f"BUILD10_DONE -> {raw}" in result.stdout
    windows = open_windows(raw)
    assert windows.x.shape == (31, 64, 12)
    assert windows.labels["sample_id"].eq(1).all()
    assert list(windows.labels.iloc[14:17]["status"]) == ["clean", "fault_start", "in_fault"]

    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        config = compose(config_name="main-config", overrides=[
            "dataset.topology=hv_double_line_90kv",
            "window_extraction.window_length=0.010",
            "window_extraction.step_length_seconds=0.005",
            "training.target_label=y_fault_present",
        ])
    OmegaConf.set_struct(config, False)
    config.dataset.dataset_directory = str(source)
    config.window_extraction.windows_local_dir = str(output)
    waveform, labels, indices = load_windows_and_labels(config)
    assert indices is None
    assert waveform.shape == windows.x.shape
    assert labels["window_idx"].tolist() == windows.labels["window_idx"].tolist()
    assert labels["y_fault_present"].tolist() == windows.labels["y_fault_present"].tolist()

    repeated = subprocess.run(
        [sys.executable, HARNESS], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert repeated.returncode != 0
    assert "OUT10 must be a new directory" in repeated.stderr


def test_rejects_missing_input(tmp_path):
    result = subprocess.run(
        [sys.executable, HARNESS],
        cwd=tmp_path,
        env=dict(os.environ, BUILD10=str(tmp_path / "missing"), OUT10=str(tmp_path / "output")),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "BUILD10 must contain preprocessed_data/ and labels.csv" in result.stderr
    assert not (tmp_path / "output").exists()
