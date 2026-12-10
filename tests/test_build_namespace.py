"""Distribution builds must not retain an obsolete package across a rename."""

from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def test_wheel_rebuild_drops_legacy_namespace(tmp_path):
    """Rebuild in the same tree after switching from the old source layout."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for name in ("pyproject.toml", "setup.py", "README.md"):
        shutil.copy2(ROOT / name, checkout / name)
    shutil.copytree(ROOT / "src" / "protection_eval", checkout / "src" / "fcl_psp",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "config", checkout / "config")

    def build(out):
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
             "--wheel-dir", str(out), str(checkout)],
            check=True, capture_output=True, text=True,
        )
        with zipfile.ZipFile(next(out.glob("*.whl"))) as archive:
            return archive.namelist()

    assert any(name.startswith("fcl_psp/") for name in build(tmp_path / "before"))
    shutil.move(checkout / "src" / "fcl_psp", checkout / "src" / "protection_eval")
    names = build(tmp_path / "after")
    assert any(name.startswith("protection_eval/") for name in names)
    assert not any(name.startswith("fcl_psp/") for name in names)
