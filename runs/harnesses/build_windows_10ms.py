"""Build the framework's 10 ms PROTECT-90 partition from prepared episodes."""

import os
from pathlib import Path

from gridwaveforms.contract_check import sidecars_for, validate_window_set
from gridwaveforms.create_windows import create_windows
from gridwaveforms.windows_helper import generate_paths
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def main() -> None:
    try:
        source = Path(os.environ["BUILD10"]).resolve()
        output = Path(os.environ["OUT10"]).resolve()
    except KeyError as exc:
        raise SystemExit(f"Set {exc.args[0]} before running the 10 ms builder.") from None

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(
            config_name="main-config",
            overrides=[
                "dataset.topology=hv_double_line_90kv",
                "window_extraction.window_length=0.010",
                "window_extraction.step_length_seconds=0.005",
            ],
        )

    # The published labels are comma-separated and indexed by sample_id.
    OmegaConf.set_struct(config, False)
    config.dataset.index_col = "sample_id"
    config.dataset.seperator = ","
    config.dataset.raw_foldername = config.dataset.get("raw_foldername", "")
    config.dataset.tmp_data_directory = str(source)
    config.dataset.dataset_directory = str(source)
    config.dataset.data_directory = str(source)
    config.window_extraction.windows_local_dir = str(output)

    episodes = source / "preprocessed_data"
    labels = source / config.dataset.labels_filename
    if not episodes.is_dir() or not labels.is_file():
        raise SystemExit(f"BUILD10 must contain {episodes.name}/ and {labels.name}: {source}")
    if output.is_relative_to(source):
        raise SystemExit(f"OUT10 must be outside BUILD10: {output}")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"OUT10 must be a new directory: {output}") from None

    create_windows.__wrapped__(config)

    raw = Path(generate_paths(config, create_directory=False)[0])
    artifacts = sidecars_for(raw)
    artifacts["completion marker"] = raw.with_suffix(raw.suffix + ".manifest.done")
    missing = [str(path) for path in artifacts.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"BUILD10_FAILED: missing {', '.join(missing)}")
    errors = validate_window_set(raw)
    if errors:
        raise SystemExit(f"BUILD10_FAILED: {errors}")
    print(f"BUILD10_DONE -> {raw}", flush=True)


if __name__ == "__main__":
    main()
