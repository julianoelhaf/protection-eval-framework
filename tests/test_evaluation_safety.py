"""Regression tests for safe output and memory-aware evaluation."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import f1_score, mean_absolute_error

from protection_eval.models import posthoc_analysis, run_model, run_model_runtime


def config():
    return SimpleNamespace(
        dataset=SimpleNamespace(topology="grid"),
        training=SimpleNamespace(target_label="event_type"),
        model=SimpleNamespace(model_name="model"),
        window_extraction=SimpleNamespace(window_length=0.02, step_length_seconds=0.005),
        ablation=SimpleNamespace(enabled=False),
    )


def test_output_directories_are_unique_at_same_second(tmp_path, monkeypatch):
    class FrozenClock:
        @classmethod
        def now(cls):
            return datetime(2026, 1, 1)

    monkeypatch.chdir(tmp_path)
    with patch.object(posthoc_analysis, "datetime", FrozenClock):
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(lambda _: posthoc_analysis.get_run_out_dir(config()), range(8)))
    assert len(set(paths)) == 8
    for i, path in enumerate(paths):
        (path / "fold_metrics.json").write_text(str(i))
    assert [(p / "fold_metrics.json").read_text() for p in paths] == list(map(str, range(8)))


def test_filtered_windows_default_to_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    source = np.arange(60, dtype=np.float32).reshape(5, 4, 3)
    indices = np.array([4, 0, 3])
    first = run_model.write_filtered_memmap(source, indices)
    second = run_model.write_filtered_memmap(source, indices)
    assert Path(first.filename).parent == tmp_path
    assert first.filename != second.filename
    np.testing.assert_array_equal(first, source[indices])
    np.testing.assert_array_equal(second, source[indices])


def test_explicit_memmap_path_remains_supported(tmp_path):
    source = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    out = run_model.write_filtered_memmap(source, np.array([1]), tmp_path / "chosen.raw")
    assert Path(out.filename).parent == tmp_path
    np.testing.assert_array_equal(out, source[[1]])


@pytest.mark.parametrize("module", [run_model, run_model_runtime])
def test_metrics_reuse_predictions_without_calling_model(module):
    class NoPredict:
        def predict(self, _):
            raise AssertionError("unexpected repeated prediction")

    y = np.array([0, 1, 1, 0])
    pred = np.array([0, 1, 0, 0])
    classification = module.evaluate_classification_model(NoPredict(), None, y, y_pred=pred)
    regression = module.evaluate_regression_model(NoPredict(), None, y, y_pred=pred)
    assert classification[2] == pytest.approx(f1_score(y, pred, average="macro"))
    assert regression[0] == pytest.approx(mean_absolute_error(y, pred))


def test_runtime_benchmark_keeps_warmups_and_repetitions():
    class CountingModel:
        def __init__(self):
            self.batch_sizes = []

        def predict(self, x):
            self.batch_sizes.append(len(x))
            return np.zeros(len(x))

    model = CountingModel()
    result = run_model_runtime.measure_predict_runtime(
        model, np.ones((8, 3)), n_repeats=3, n_warmup=2, max_batch_samples=4
    )
    assert model.batch_sizes == [1, 4, 1, 4, 1, 1, 1, 4, 4, 4]
    assert result["predict_batch_n_samples"] == 4


def test_scratch_failure_is_not_redirected_to_input(tmp_path, monkeypatch):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("x")
    monkeypatch.setenv("TMPDIR", str(blocked))
    with pytest.raises(OSError, match="TMPDIR"):
        run_model.write_filtered_memmap(np.zeros((2, 2, 2)), np.array([0]))


@pytest.mark.parametrize("module", [run_model, run_model_runtime])
def test_fold_models_are_released_and_test_predictions_are_reused(module, tmp_path, monkeypatch):
    import weakref
    import pandas as pd

    previous = []
    prediction_calls = []
    saved = {}

    class CheckedWindows(np.ndarray):
        def __getitem__(self, key):
            if isinstance(key, np.ndarray) and previous and prediction_calls:
                assert previous[-1]() is None, "previous model survived into the next fold allocation"
            return super().__getitem__(key)

    class Model:
        def __deepcopy__(self, _memo):
            return Model()

        def fit(self, x, y):
            assert all(ref() is None for ref in previous), "a previous fold model is still alive"
            self.training_data = x
            previous.append(weakref.ref(self))
            return self

        def predict(self, x):
            prediction_calls.append(len(x))
            return np.zeros(len(x), dtype=int)

    class TrackingConfig:
        def update(self, *_args, **_kwargs):
            pass

    tracking = SimpleNamespace(
        summary={}, config=TrackingConfig(), init=lambda **_: None,
        finish=lambda **_: None, save=lambda *_: None,
    )
    ids = np.arange(6)
    y = np.array([0, 1, 0, 1, 0, 1])
    labels = pd.DataFrame({"sample_id": ids})
    windows = np.arange(24, dtype=float).reshape(6, 2, 2)
    window_data = windows.reshape(6, -1).view(CheckedWindows)
    cfg = SimpleNamespace(
        training=SimpleNamespace(n_splits=3),
        tracking=SimpleNamespace(project="test", entity=None, mode="disabled"),
        model=SimpleNamespace(model_name="test"),
    )
    monkeypatch.setattr(module, "wandb", tracking)
    monkeypatch.setattr(module, "load_windows_and_labels", lambda _: (windows, labels, None))
    monkeypatch.setattr(module, "select_relay_features", lambda x, _: (x, {}))
    monkeypatch.setattr(module, "get_sample_ids_and_fault_targets", lambda *_: (ids, y, labels))
    monkeypatch.setattr(module.data_sparsity, "sparsity_feature_names", lambda *_: None)
    monkeypatch.setattr(module.data_sparsity, "apply_sparsity_transform",
                        lambda x, *_: (window_data, x.shape))
    monkeypatch.setattr(module, "get_task_type", lambda _: "binary")
    monkeypatch.setattr(module, "create_model_from_name", lambda _: Model())
    for name in ("wandb_log_dataset_params", "wandb_log_model_params", "log_dataset_overview",
                 "validate_cv_results", "run_posthoc_from_oof", "print_fold_metrics_tables",
                 "log_cv_summary"):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "get_run_out_dir", lambda _: tmp_path)
    monkeypatch.setattr(module, "save_offline_outputs", lambda **kwargs: saved.update(kwargs))
    monkeypatch.setattr(module, "cv_metric_spec", lambda _: (["f1_score"], "f1_score", "max"))
    monkeypatch.setattr(module, "select_best_fold", lambda *args, **kwargs: 0)
    if module is run_model_runtime:
        monkeypatch.setattr(module, "measure_predict_runtime", lambda *args, **kwargs: {
            "predict_single_mean_s": 1., "predict_batch_per_sample_mean_s": 1.,
            "predict_throughput_samples_per_s": 1.,
        })
    module.main.__wrapped__(cfg)
    assert prediction_calls == [2, 2, 2]
    assert len(previous) == 3
    assert len(saved["oof_df"]) == 6
    if module is run_model_runtime:
        runtime = pd.read_csv(tmp_path / "runtime_per_fold.csv")
        assert len(runtime) == 3
        assert (runtime["predict_full_test_once_s"] >= 0).all()
    for fold, metrics in enumerate(saved["fold_metrics"], 1):
        rows = saved["oof_df"].query("fold == @fold")
        assert metrics["f1_score"] == pytest.approx(
            f1_score(rows.y_true, rows.y_pred, average="macro", zero_division=0)
        )


def test_concurrent_filtered_allocations_are_distinct(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    source = np.arange(60, dtype=np.float32).reshape(5, 4, 3)
    indices = np.array([3, 1])
    with ThreadPoolExecutor(max_workers=4) as pool:
        arrays = list(pool.map(lambda _: run_model.write_filtered_memmap(source, indices), range(8)))
    assert len({a.filename for a in arrays}) == 8
    for array in arrays:
        np.testing.assert_array_equal(array, source[indices])


@pytest.mark.parametrize("module", [run_model, run_model_runtime])
def test_metrics_without_precomputed_predictions_keep_existing_interface(module):
    class Model:
        def __init__(self):
            self.calls = 0

        def predict(self, x):
            self.calls += 1
            return np.zeros(len(x), dtype=int)

    model = Model()
    x = np.ones((4, 2))
    y = np.array([0, 1, 0, 1])
    assert module.evaluate_classification_model(model, x, y)[2] == pytest.approx(
        f1_score(y, np.zeros(4), average="macro", zero_division=0)
    )
    assert model.calls == 1


def test_too_small_scratch_is_reported_before_writing(tmp_path, monkeypatch):
    import errno
    from collections import namedtuple

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    usage = namedtuple("usage", "total used free")
    source = np.zeros((4, 2, 2), dtype=np.float32)
    indices = np.array([0, 1, 2])
    needed = 3 * 2 * 2 * 4
    monkeypatch.setattr(run_model.shutil, "disk_usage", lambda _: usage(100, 100, needed - 1))
    with pytest.raises(OSError, match="Set TMPDIR") as exc:
        run_model.write_filtered_memmap(source, indices)
    assert exc.value.errno == errno.ENOSPC
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(run_model.shutil, "disk_usage", lambda _: usage(100, 100, needed))
    np.testing.assert_array_equal(run_model.write_filtered_memmap(source, indices), source[indices])


def test_full_scratch_error_is_not_hidden(tmp_path, monkeypatch):
    import errno

    monkeypatch.setenv("TMPDIR", str(tmp_path))

    def no_space(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(run_model.np, "memmap", no_space)
    with pytest.raises(OSError) as exc:
        run_model.write_filtered_memmap(np.zeros((2, 2, 2)), np.array([0]))
    assert exc.value.errno == errno.ENOSPC
