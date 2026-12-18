from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from protection_eval.baselines import run_conventional_baselines as runner


def test_location_fold_csv_counts_exclusions_after_episode_selection(tmp_path, monkeypatch):
    params = tmp_path / "params.csv"
    params.write_text("sample_id\n1\n2\n3\n4\n", encoding="utf-8")
    config = runner.BaselineConfig(labels_csv_path=str(params))
    sample_ids = np.repeat([1, 2, 3, 4], 2)
    target = np.repeat([10.0, 20.0, 30.0, 40.0], 2)
    labels = pd.DataFrame({"sample_id": sample_ids})

    # One NaN is on an unselected window. The other is selected despite
    # a defined estimate on the same episode's lower-current window.
    predictions = target + np.array([1.0, np.nan, 2.0, 10.0, 3.0, 10.0, np.nan, 40.0])
    estimator = SimpleNamespace(predict=lambda *_: predictions)
    monkeypatch.setattr(runner, "TwoEndedFaultLocator", lambda *_, **__: estimator)
    monkeypatch.setattr(runner, "faulted_phase_current_mag", lambda *_: np.tile([2.0, 1.0], 4))

    runner._run_fl(
        None,
        config,
        None,
        labels,
        target,
        sample_ids,
        GroupKFold(n_splits=2),
        None,
        128,
        {},
        tmp_path,
        "fl_two_ended",
    )

    folds = pd.read_csv(tmp_path / "cv_results.csv").sort_values("n_episodes_excluded")
    assert folds["n_episodes"].tolist() == [2, 2]
    assert folds["n_episodes_valid"].tolist() == [2, 1]
    assert folds["n_episodes_excluded"].tolist() == [0, 1]
    assert folds["mae_settled"].tolist() == pytest.approx([2.0, 2.0])
    assert folds["mae"].tolist() == pytest.approx([14 / 3, 52 / 3])
    assert folds["coverage"].tolist() == pytest.approx([0.75, 0.75])
