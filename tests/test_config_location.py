"""Configuration resolution works in editable and installed environments."""

from pathlib import Path
import shutil

import pytest

from protection_eval._configuration import _resolve_config, config_directory

ROOT = Path(__file__).resolve().parents[1]


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_active_config_matches_checkout():
    assert files(config_directory()) == files(ROOT / "config")


def test_bundled_config_takes_precedence(tmp_path):
    package = tmp_path / "lib" / "protection_eval"
    bundled = package / "_config"
    shutil.copytree(ROOT / "config", bundled)
    assert _resolve_config(package) == bundled


def test_editable_checkout_config(tmp_path):
    package = tmp_path / "src" / "protection_eval"
    package.mkdir(parents=True)
    shutil.copytree(ROOT / "config", tmp_path / "config")
    assert _resolve_config(package) == tmp_path / "config"


def test_missing_config_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="reinstall the distribution"):
        _resolve_config(tmp_path / "site-packages" / "protection_eval")


def test_secondary_config_loaders_use_resolved_tree(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from protection_eval.baselines import run_conventional_baselines as baseline
    from protection_eval.models import run_perturbation_eval as perturbation

    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline" / "default.yaml").write_text("task: fc\n")
    (tmp_path / "perturbation").mkdir()
    (tmp_path / "perturbation" / "default.yaml").write_text("seed_global: 9876\n")
    monkeypatch.setattr(baseline, "config_directory", lambda: tmp_path)
    monkeypatch.setattr(perturbation, "config_directory", lambda: tmp_path)
    assert baseline._load_baseline_cfg(OmegaConf.create({})).task == "fc"
    assert perturbation._load_perturbation_cfg(OmegaConf.create({})).seed_global == 9876
