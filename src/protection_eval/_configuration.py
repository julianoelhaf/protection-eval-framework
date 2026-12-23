"""Locate the framework's bundled or editable-checkout Hydra configuration."""

from pathlib import Path


def _resolve_config(package_dir: Path) -> Path:
    bundled = package_dir / "_config"
    if (bundled / "main-config.yaml").is_file():
        return bundled
    root = package_dir.parent.parent
    checkout = root / "config"
    if (root / "src" / "protection_eval").resolve() == package_dir.resolve() and (
        checkout / "main-config.yaml"
    ).is_file():
        return checkout
    raise FileNotFoundError(
        f"Framework configuration not found in {bundled} or editable checkout {checkout}; "
        "reinstall the distribution or restore the checkout's config directory."
    )


def config_directory() -> Path:
    """Return the bundled config, or the root config of an editable checkout."""
    return _resolve_config(Path(__file__).resolve().parent)
