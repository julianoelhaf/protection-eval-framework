"""Memory-lean grouped evaluation used by the paper's reference harness."""

import copy
import gc

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def grouped_splits(y, sample_ids, n_splits):
    """Use the historical unshuffled, episode-grouped split order."""
    return GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=sample_ids)


def predict_folds(windows, y, splits, model):
    """Yield the test positions and predictions after fitting on each training fold."""
    _, samples, channels = windows.shape
    for fold, (train, test) in enumerate(splits, start=1):
        train_x = np.asarray(windows[train]).reshape(len(train), samples * channels)
        scaler = StandardScaler(copy=False)
        train_x = scaler.fit_transform(train_x)
        fitted = copy.deepcopy(model).fit(train_x, y[train])
        del train_x
        gc.collect()
        test_x = scaler.transform(np.asarray(windows[test]).reshape(len(test), samples * channels))
        predictions = fitted.predict(test_x)
        del test_x, fitted
        gc.collect()
        yield fold, test, predictions
