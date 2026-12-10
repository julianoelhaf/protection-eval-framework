"""Check the release-to-reference workflow with independent fixture inputs."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from gridwaveforms import open_windows
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from protection_eval.models import reference_cv
from protection_eval.models.model_utils import create_model_from_name
from runs.harnesses import reproduce_reference_20ms as paper


def _sealed_release(path, reference):
    reference["release_md5"] = {
        name: hashlib.md5((path / name).read_bytes(), usedforsecurity=False).hexdigest()
        for name in (paper.ARCHIVE, paper.LABELS)
    }


@pytest.fixture(scope="module")
def released_episodes(tmp_path_factory):
    root = tmp_path_factory.mktemp("reference20")
    data = root / "release"
    data.mkdir()
    reference = json.loads(paper.REFERENCE.read_text())
    reference["episodes"] = 6
    channels = reference["feature_names"][:6]
    reference["feature_names"] = channels
    time = np.round(np.arange(1, 6401, dtype="float64") / 6400, 6)
    annotation = 0.316250002340377
    first = 1512
    assert time[first - 1] == 0.236250 < annotation - 0.08 < time[first] == 0.236406

    scenario = []
    arrays = []
    rows = []
    with ZipFile(data / paper.ARCHIVE, "w") as archive:
        for sid in range(reference["episodes"]):
            frame = pd.DataFrame({"time_s": time})
            for channel, name in enumerate(channels):
                signal = np.sin(2 * np.pi * 50 * time + channel)
                signal *= 1 + (time >= annotation)
                frame[name] = (signal + sid * (channel + 1)).astype("float32")
            sample = root / f"{sid}_sample_hv_double_line_90kv.pkl"
            frame.to_pickle(sample)
            archive.write(sample, f"original/{sample.name}")
            scenario.append({
                "sample_id": sid, "t_evnt_start": annotation, "sc_type": 0, "phase_select": 0,
                "fault_target": "Line_1_2_a", "sc_location": 50.0, "fault_resistance": 1.0,
            })
            for index in range(29):
                offset = first + index * 32
                arrays.append(frame[channels].iloc[offset:offset + 128].to_numpy())
                status = "clean" if index < 13 else "fault_start" if index < 16 else "in_fault"
                rows.append([
                    sid, index, np.float32(time[offset]), status, "flt_3ph_shc",
                    1, 1, 1, 0, int(index >= 13), 10 if status == "fault_start" else 0,
                ])
    pd.DataFrame(scenario).to_csv(data / paper.LABELS, index=False)
    _sealed_release(data, reference)
    expected = np.stack(arrays).astype("float32")
    known_labels = pd.DataFrame(rows, columns=[*reference["label_columns"], "fault_class"])
    groups = known_labels["sample_id"].to_numpy()
    y = known_labels["fault_class"].to_numpy()
    reference["shape"] = list(expected.shape)
    reference["raw_sha256"] = hashlib.sha256(expected.tobytes()).hexdigest()
    reference["ordered_labels_sha256"] = paper._csv_digest(known_labels)
    reference["class_counts"] = np.bincount(y, minlength=11).tolist()
    split = list(GroupKFold(n_splits=5).split(y, y, groups))
    pairs = [(int(sid), i) for i, (_, test) in enumerate(split, 1) for sid in np.unique(groups[test])]
    reference["episode_folds_sha256"] = paper._csv_digest(
        pd.DataFrame(sorted(pairs), columns=["sample_id", "fold"])
    )
    reference["fold_sizes"] = [[len(test), len(np.unique(groups[test]))] for _, test in split]

    model = create_model_from_name(paper._model_config(reference))
    features = expected.reshape(len(expected), -1)
    original_scores = []
    with threadpool_limits(limits=1):
        for train, test in split:
            scaler = StandardScaler().fit(features[train])
            fitted = copy.deepcopy(model).fit(scaler.transform(features[train]), y[train])
            original_scores.append(f1_score(
                y[test], fitted.predict(scaler.transform(features[test])), average="macro", zero_division=0,
            ))
    scores_file = root / "repro_fc.txt"
    scores_file.write_text(
        f"=== event_type mlp_classifier W=0.020: macroF1 mean={np.mean(original_scores):.4f}"
        f" std={np.std(original_scores):.4f} per_fold={[round(float(s), 4) for s in original_scores]} (1s)\n"
    )
    recipe = root / "reference.json"
    recipe.write_text(json.dumps(reference))
    return data, recipe, scores_file, expected, known_labels, split


@pytest.fixture()
def built(tmp_path, monkeypatch, released_episodes):
    data, recipe, scores, expected, labels, splits = released_episodes
    monkeypatch.setattr(paper, "REFERENCE", recipe)
    monkeypatch.setattr(paper, "SCORES", scores)
    work = tmp_path / "work"
    paper.main(["build", "--data-dir", str(data), "--work-dir", str(work)])
    raw, = (work / "windows" / "PROTECT-90").glob("X_*.raw")
    return work, raw, expected, labels, splits


def test_reproduce_reference_from_release(built, monkeypatch):
    work, raw, expected, labels, splits = built
    np.testing.assert_array_equal(open_windows(raw).x, expected)
    features = expected.reshape(len(expected), -1)
    original_scaler = reference_cv.StandardScaler
    means = []

    class RecordingScaler(original_scaler):
        def fit(self, x, y=None, sample_weight=None):
            result = super().fit(x, y, sample_weight=sample_weight)
            means.append(self.mean_.copy())
            return result

    monkeypatch.setattr(reference_cv, "StandardScaler", RecordingScaler)
    paper.main(["run", "--threads", "1", "--work-dir", str(work)])
    run = work / "run"
    preds = pd.read_parquet(run / "oof_predictions.parquet")
    assert len(means) == 5
    for mean, (train, test) in zip(means, splits):
        np.testing.assert_allclose(mean, features[train].mean(axis=0), rtol=2e-6, atol=2e-6)
        assert set(labels.iloc[train]["sample_id"]).isdisjoint(preds.iloc[test]["sample_id"])
    np.testing.assert_array_equal(preds["y_true"], labels["fault_class"])
    assert preds.loc[labels.status.eq("in_fault"), "y_true"].eq(0).all()
    assert preds.groupby("sample_id").fold.nunique().eq(1).all()
    assert json.loads((run / "comparison.json").read_text())["status"] == "match"
    paper.main(["verify", "--work-dir", str(work)])

    predictions_path = run / "oof_predictions.parquet"
    changed = preds.copy()
    changed.loc[0, "y_pred"] = 1
    changed.to_parquet(predictions_path, index=False)
    with pytest.raises(SystemExit, match="1"):
        paper.main(["verify", "--work-dir", str(work)])
    preds.to_parquet(predictions_path, index=False)

    fold_file = run / "episode_folds.csv"
    assignment = pd.read_csv(fold_file)
    assignment.loc[0, "fold"] = 99
    assignment.to_csv(fold_file, index=False)
    with pytest.raises(SystemExit, match="1"):
        paper.main(["verify", "--work-dir", str(work)])


@pytest.mark.parametrize("problem", ["checksum", "duplicate", "missing"])
def test_invalid_release_is_rejected(tmp_path, monkeypatch, released_episodes, capsys, problem):
    original, recipe, _, _, _, _ = released_episodes
    data = tmp_path / "release"
    shutil.copytree(original, data)
    reference = json.loads(recipe.read_text())
    if problem == "checksum":
        with (data / paper.LABELS).open("ab") as labels:
            labels.write(b"\n")
        expected = "MD5 differs"
    elif problem == "duplicate":
        with ZipFile(data / paper.ARCHIVE, "a") as archive:
            archive.writestr("duplicate/0_sample_hv_double_line_90kv.pkl", b"duplicate")
        _sealed_release(data, reference)
        expected = "duplicate episode"
    else:
        replacement = tmp_path / "missing.zip"
        with ZipFile(data / paper.ARCHIVE) as before, ZipFile(replacement, "w") as after:
            for name in before.namelist():
                if not name.endswith("/0_sample_hv_double_line_90kv.pkl"):
                    after.writestr(name, before.read(name))
        replacement.replace(data / paper.ARCHIVE)
        _sealed_release(data, reference)
        expected = "episode membership differs"
    test_recipe = tmp_path / "reference.json"
    test_recipe.write_text(json.dumps(reference))
    monkeypatch.setattr(paper, "REFERENCE", test_recipe)
    work = tmp_path / "work"
    with pytest.raises(SystemExit, match="1"):
        paper.main(["build", "--data-dir", str(data), "--work-dir", str(work)])
    assert expected in capsys.readouterr().err
    assert not (work / "input").exists()


@pytest.mark.parametrize("problem", ["channel order", "label order", "clock", "completion"])
def test_rejects_damaged_partition(built, capsys, problem):
    work, raw, _, labels, _ = built
    if problem == "channel order":
        path = raw.with_suffix(".raw.meta.json")
        meta = json.loads(path.read_text())
        for field in ("channels", "feature_names"):
            meta[field][0], meta[field][1] = meta[field][1], meta[field][0]
        for i, channel in enumerate(meta["channels"]):
            channel["index"] = i
        path.write_text(json.dumps(meta))
        path = raw.with_suffix(".raw.manifest.json")
        manifest = json.loads(path.read_text())
        manifest["feature_hash"] = hashlib.sha256(
            "".join(name + "\n" for name in meta["feature_names"]).encode()
        ).hexdigest()
        path.write_text(json.dumps(manifest))
        expected = "channel order differs"
    elif problem == "label order":
        path = raw.with_name(raw.stem.replace("X_", "y_", 1) + ".parquet")
        pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
        expected = "ordered window identities differ"
    elif problem == "clock":
        path = raw.with_name(raw.stem.replace("X_", "y_", 1) + ".parquet")
        altered = pd.read_parquet(path)
        altered.loc[0, "window_start_time"] = labels.loc[0, "window_start_time"] - np.float32(0.000156)
        altered.to_parquet(path, index=False)
        expected = "ordered_labels_sha256 differs"
    else:
        raw.with_suffix(".raw.manifest.done").unlink()
        expected = "missing completion marker"
    with pytest.raises(SystemExit, match="1"):
        paper.main(["verify", "--work-dir", str(work)])
    assert expected in capsys.readouterr().err


def test_archived_scores_require_fold_order_and_precision():
    scores = {
        "per_fold": [0.9917, 0.9916, 0.9893, 0.9901, 0.9911],
        "mean": 0.9908, "std": 0.0009,
    }
    assert paper._check_scores(scores) == "0.991 ± 0.001"
    scores["per_fold"][:2] = scores["per_fold"][:2][::-1]
    with pytest.raises(ValueError, match="Archived scores differ"):
        paper._check_scores(scores)
