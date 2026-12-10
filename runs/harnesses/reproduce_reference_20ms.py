"""Reproduce the paper's 20 ms MLP fault-classification result from PROTECT-90."""

import argparse
import ast
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
import platform
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from filelock import FileLock, Timeout
from gridwaveforms import open_windows
from gridwaveforms.contract_check import validate_window_set
from gridwaveforms.create_windows import create_windows
from gridwaveforms.windows_helper import generate_paths
from hydra import compose, initialize_config_dir, initialize_config_module
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_info, threadpool_limits

from protection_eval.models.model_utils import create_model_from_name
from protection_eval.models.reference_cv import grouped_splits, predict_folds
from protection_eval.models.run_model import get_sample_ids_and_fault_targets

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "config/paper/reference_20ms_mlp.json"
SCORES = ROOT / "reports/runs/repro_fc.txt"
ARCHIVE = "hv_double_line_90kv_preprocessed_data.zip"
LABELS = "hv_double_line_90kv_labels.csv"
EPISODE_FILE = re.compile(r"(\d+)_sample_hv_double_line_90kv\.pkl")
SCORE_LINE = re.compile(
    r"=== event_type mlp_classifier W=0\.020: macroF1 mean=([\d.]+)"
    r" std=([\d.]+) per_fold=(\[[^\]]+\]) \(\d+s\)"
)


def _digests(path, release_file=False):
    hashes = {"sha256": hashlib.sha256()}
    if release_file:
        hashes["md5"] = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            for digest in hashes.values():
                digest.update(chunk)
    return {name: digest.hexdigest() for name, digest in hashes.items()}


def _csv_digest(frame):
    csv = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def _write_json(path, value):
    with TemporaryDirectory(prefix=".receipt-", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staged.replace(path)


def _metadata_ids(path, reference):
    ids = pd.read_csv(path, usecols=["sample_id"])["sample_id"]
    if not pd.api.types.is_integer_dtype(ids) or not ids.is_unique or ids.isna().any():
        raise ValueError(f"{path}: expected unique integer sample IDs")
    if len(ids) != reference["episodes"]:
        raise ValueError(f"{path}: expected {reference['episodes']} episodes, found {len(ids)}")
    return set(ids)


def _read_stage(source, reference):
    receipt = json.loads((source / "release.json").read_text())
    for name, md5 in reference["release_md5"].items():
        if receipt["files"][name]["md5"] != md5:
            raise ValueError(f"{source}: staged release checksum differs for {name}")
    if _digests(source / LABELS)["sha256"] != receipt["files"][LABELS]["sha256"]:
        raise ValueError(f"{source / LABELS}: staged CSV differs from release receipt")
    return receipt


def _stage_release(data, work, reference):
    files = {}
    for name, expected in reference["release_md5"].items():
        files[name] = _digests(data / name, release_file=True)
        if files[name]["md5"] != expected:
            raise ValueError(f"{data / name}: MD5 differs from the PROTECT-90 v1.0.0 release")
    source = work / "input"
    if source.exists():
        receipt = _read_stage(source, reference)
        if receipt["files"] != files:
            raise ValueError(f"{source}: staged input is from a different release")
        recordings = source / "preprocessed_data"
        episodes = receipt["episodes"]
        if {path.name for path in recordings.glob("*.pkl")} != set(episodes):
            raise ValueError(f"{recordings}: staged episode filenames differ from the receipt")
        for filename, digest in episodes.items():
            if _digests(recordings / filename)["sha256"] != digest:
                raise ValueError(f"{recordings / filename}: staged episode differs from the receipt")
        return

    ids = _metadata_ids(data / LABELS, reference)
    with TemporaryDirectory(prefix=".stage-", dir=work) as temp:
        staged = Path(temp) / "input"
        recordings = staged / "preprocessed_data"
        recordings.mkdir(parents=True)
        with ZipFile(data / ARCHIVE) as archive:
            members = {}
            for entry in archive.infolist():
                match = None if entry.is_dir() else EPISODE_FILE.fullmatch(Path(entry.filename).name)
                if match is None:
                    continue
                sid = int(match[1])
                if sid in members:
                    raise ValueError(f"{data / ARCHIVE}: duplicate episode {sid}")
                members[sid] = entry
            if set(members) != ids:
                raise ValueError(
                    f"{data / ARCHIVE}: episode membership differs from the CSV; "
                    f"missing {sorted(ids - set(members))[:5]}, unexpected {sorted(set(members) - ids)[:5]}"
                )
            episodes = {}
            for sid, entry in members.items():
                target = recordings / f"{sid}_sample_hv_double_line_90kv.pkl"
                digest = hashlib.sha256()
                with archive.open(entry) as src, target.open("xb") as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
                        digest.update(chunk)
                episodes[target.name] = digest.hexdigest()
        shutil.copyfile(data / LABELS, staged / LABELS)
        _write_json(staged / "release.json", {"files": files, "episodes": episodes})
        staged.rename(source)


def _window_config(work, reference):
    recipe = reference["extraction"]
    with initialize_config_module(config_module="gridwaveforms.conf", version_base=None):
        config = compose(config_name="main-config", overrides=[
            "dataset=protect90",
            *(f"window_extraction.{key}={value}" for key, value in recipe.items()
              if key != "sampling_frequency"),
        ])
    config.paths.benchmark_root = str(work)
    config.dataset.tmp_data_directory = str(work / "input")
    return config


def _model_config(reference):
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        return compose(config_name="main-config", overrides=[
            "dataset=hv_double_line_90kv",
            f"training.target_label={reference['target']}",
            f"training.n_splits={reference['n_splits']}",
            f"training.random_state={reference['seed']}",
            f"model.model_name={reference['model']}",
            "tracking.mode=disabled",
        ])


def _installed_revision(reference):
    direct_url = distribution("gridwaveforms").read_text("direct_url.json")
    if direct_url:
        revision = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        if revision is not None and revision != reference["gridwaveforms_revision"]:
            raise ValueError(f"Expected GridWaveforms {reference['gridwaveforms_revision']}, got {revision}")
    if version("scikit-learn") != "1.8.0":
        raise ValueError("The reference workflow requires scikit-learn 1.8.0")


def _runtime_info():
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **{name: version(name) for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy")},
    }


def _partitions(work, reference):
    raw = Path(generate_paths(_window_config(work, reference), create_directory=False)[0])
    return raw, raw.with_suffix(".raw.reference.json")


def _verify_partition(work, raw, reference):
    release = _read_stage(work / "input", reference)
    manifest_path = raw.with_suffix(".raw.manifest.json")
    if not raw.with_suffix(".raw.manifest.done").is_file():
        raise ValueError(f"{raw}: missing completion marker")
    problems = validate_window_set(raw)
    if problems:
        raise ValueError(f"{raw}: {'; '.join(problems)}")
    windows = open_windows(raw)
    if windows.x.shape != tuple(reference["shape"]) or windows.x.dtype != np.dtype("float32"):
        raise ValueError(f"{raw}: unexpected waveform shape or dtype")
    if [channel["name"] for channel in windows.channels] != reference["feature_names"]:
        raise ValueError(f"{raw}: channel order differs from the paper input")
    fingerprint = json.loads(manifest_path.read_text())["config_fingerprint"]
    for key, expected in reference["extraction"].items():
        if key in ("alignment", "mode"):
            # Legacy sliding geometry omits these defaults in its manifest fingerprint.
            actual = windows.timing.get(key, "sliding" if key == "mode" else None)
        else:
            actual = fingerprint.get(key)
        if actual != expected:
            raise ValueError(f"{manifest_path}: expected {key}={expected}, got {actual}")
    labels = windows.labels.loc[:, reference["label_columns"]].copy()
    ids = _metadata_ids(work / "input" / LABELS, reference)
    keys = labels.set_index(["sample_id", "window_idx"]).index
    if set(labels["sample_id"]) != ids or not keys.is_unique or not keys.is_monotonic_increasing:
        raise ValueError(f"{raw}: episode membership or ordered window identities differ")
    model_config = _model_config(reference)
    groups, target, labels = get_sample_ids_and_fault_targets(labels, model_config)
    if np.bincount(target, minlength=len(reference["class_counts"])).tolist() != reference["class_counts"]:
        raise ValueError(f"{raw}: class counts differ from the paper input")

    hashes = {
        "raw_sha256": _digests(raw)["sha256"],
        "ordered_labels_sha256": _csv_digest(labels),
    }
    for key, value in hashes.items():
        if value != reference[key]:
            raise ValueError(f"{raw}: {key} differs from the archived input")

    splits = list(grouped_splits(target, groups, reference["n_splits"]))
    assignments = []
    sizes = []
    for fold, (_, test) in enumerate(splits, start=1):
        ids = np.unique(groups[test])
        sizes.append([len(test), len(ids)])
        assignments.extend((int(sid), fold) for sid in ids)
    episode_folds = pd.DataFrame(sorted(assignments), columns=["sample_id", "fold"])
    hashes["episode_folds_sha256"] = _csv_digest(episode_folds)
    if sizes != reference["fold_sizes"] or hashes["episode_folds_sha256"] != reference["episode_folds_sha256"]:
        raise ValueError(f"{raw}: episode fold assignments differ from the archived input")

    receipt = {
        "dataset_doi": reference["dataset_doi"],
        "source_files": release["files"],
        "gridwaveforms_revision": reference["gridwaveforms_revision"],
        "extraction": reference["extraction"],
        "shape": reference["shape"],
        "class_counts": reference["class_counts"],
        "fold_sizes": sizes,
        **hashes,
    }
    return windows.x, labels, target, episode_folds, splits, model_config, receipt


def _verify_build(work, reference):
    raw, receipt_path = _partitions(work, reference)
    if not receipt_path.is_file():
        raise ValueError(f"{receipt_path}: missing build receipt, run build first")
    verified = _verify_partition(work, raw, reference)
    if json.loads(receipt_path.read_text()) != verified[-1]:
        raise ValueError(f"{receipt_path}: build receipt differs from the current input")
    print(f"Verified the paper's 20 ms partition at {raw}", flush=True)
    return verified


def _build(data, work, reference):
    _stage_release(data, work, reference)
    raw, receipt_path = _partitions(work, reference)
    if receipt_path.is_file():
        _verify_build(work, reference)
        return
    create_windows(_window_config(work, reference))
    *_, receipt = _verify_partition(work, raw, reference)
    _write_json(receipt_path, receipt)
    print(f"Built and verified the paper's 20 ms partition at {raw}", flush=True)


def _score_predictions(output, labels, target, episode_folds, splits, reference):
    preds = pd.read_parquet(output / "oof_predictions.parquet")
    if not preds[["sample_id", "window_idx"]].equals(
        labels[["sample_id", "window_idx"]].astype("int64")
    ) or not np.array_equal(preds["y_true"], target):
        raise ValueError("Out-of-fold predictions do not match the ordered input rows and targets")
    stored_folds = pd.read_csv(output / "episode_folds.csv")
    if not stored_folds.equals(episode_folds):
        raise ValueError("Saved episode assignments differ from the verified split")
    if not preds["fold"].eq(preds["sample_id"].map(episode_folds.set_index("sample_id")["fold"])).all():
        raise ValueError("Out-of-fold predictions have an incorrect test fold")
    if not preds["y_pred"].isin(range(len(reference["class_counts"]))).all():
        raise ValueError("Out-of-fold predictions contain an invalid class")
    scores = [
        float(f1_score(target[test], preds["y_pred"].iloc[test], average="macro", zero_division=0))
        for _, test in splits
    ]
    return {"per_fold": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}


def _check_scores(scores, archive=SCORES):
    matches = [
        match for line in archive.read_text().splitlines()
        if (match := SCORE_LINE.fullmatch(line))
    ]
    if len(matches) != 1:
        raise ValueError(f"{archive}: expected exactly one archived 20 ms MLP result")
    mean, std, folds = matches[0].groups()
    expected = [*ast.literal_eval(folds), float(mean), float(std)]
    actual_values = [*scores["per_fold"], scores["mean"], scores["std"]]
    actual = [f"{value:.4f}" for value in actual_values]
    baseline = [f"{value:.4f}" for value in expected]
    if actual != baseline:
        raise ValueError(
            f"Archived scores differ (folds, mean, std): expected {baseline}, got {actual}"
        )
    cell = f"{scores['mean']:.3f} ± {scores['std']:.3f}"
    expected_cell = f"{float(mean):.3f} ± {float(std):.3f}"
    if cell != expected_cell:
        raise ValueError(f"Expected paper cell {expected_cell}, got {cell}")
    return cell


def _run(work, reference, threads):
    windows, labels, target, episode_folds, splits, config, receipt = _verify_build(work, reference)
    output = work / "run"
    output.mkdir()
    model = create_model_from_name(config)
    preds = labels[["sample_id", "window_idx"]].astype("int64").copy()
    preds["y_true"] = target
    preds["fold"] = 0
    preds["y_pred"] = -1
    episode_folds.to_csv(output / "episode_folds.csv", index=False, lineterminator="\n")
    with threadpool_limits(limits=threads):
        provenance = {
            "inputs": receipt, "environment": _runtime_info(), "threads": threads,
            "threadpools": threadpool_info(), "model": model.get_params(),
        }
        _write_json(output / "run.json", provenance)
        for fold, test, predictions in predict_folds(windows, target, splits, model):
            preds.loc[test, ["fold", "y_pred"]] = np.column_stack(
                (np.full(len(test), fold), predictions)
            )
            score = f1_score(target[test], predictions, average="macro", zero_division=0)
            print(f"Completed fold {fold} of {reference['n_splits']} (macro-F1 {score:.4f})", flush=True)
    preds.to_parquet(output / "oof_predictions.parquet", index=False)
    scores = _score_predictions(output, labels, target, episode_folds, splits, reference)
    _write_json(output / "scores.json", scores)
    cell = _check_scores(scores, SCORES)
    _write_json(output / "comparison.json", {"status": "match", "paper_cell": cell})
    print(f"20 ms MLP matches the archived fold scores and paper cell: {cell}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "verify", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--work-dir", type=Path, required=True)
        if name == "build":
            sub.add_argument("--data-dir", type=Path, required=True)
        if name == "run":
            sub.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    work = args.work_dir.resolve()
    try:
        reference = json.loads(REFERENCE.read_text())
        _installed_revision(reference)
        if args.command == "build":
            if args.data_dir.resolve() == work:
                raise ValueError("Choose a work directory separate from the source directory")
            work.mkdir(parents=True, exist_ok=True)
        if not work.is_dir():
            raise ValueError(f"{work}: work directory is missing, run build first")
        with FileLock(work / ".reference-20ms.lock", timeout=0):
            if args.command == "build":
                _build(args.data_dir.resolve(), work, reference)
            elif args.command == "verify":
                _, labels, target, folds, splits, _, _ = _verify_build(work, reference)
                if (work / "run").exists():
                    scores = _score_predictions(work / "run", labels, target, folds, splits, reference)
                    if scores != json.loads((work / "run/scores.json").read_text()):
                        raise ValueError("Saved scores differ from the out-of-fold predictions")
                    print(f"Verified the reproduced paper cell: {_check_scores(scores, SCORES)}")
            else:
                if args.threads < 1:
                    raise ValueError("--threads must be at least one")
                _run(work, reference, args.threads)
    except Timeout:
        parser.exit(1, f"Another command is using {work}\n")
    except (OSError, KeyError, ValueError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"20 ms reference {args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
