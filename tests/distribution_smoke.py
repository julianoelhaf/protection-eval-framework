"""Exercise an installed archive from a directory outside the checkout."""

import importlib.util
from importlib.metadata import version
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import protection_eval
from protection_eval.baselines import estimators  # noqa: F401
from protection_eval.models.model_utils import create_model_from_name
from protection_eval.perturbation import operators  # noqa: F401


package = Path(protection_eval.__file__).resolve()
environment = Path(sys.prefix).resolve()
assert package.is_relative_to(environment), (package, environment)
assert version("protection-eval-framework")
assert importlib.util.find_spec("fcl_psp") is None

x = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
for name, target, y in (
    ("decision_tree_classifier", "event_type", [0, 0, 1, 1]),
    ("decision_tree_regressor", "y_fault_location", [0.0, 0.2, 0.8, 1.0]),
):
    config = SimpleNamespace(model=SimpleNamespace(model_name=name, n_jobs=None),
                             training=SimpleNamespace(target_label=target, random_state=42))
    predictions = create_model_from_name(config).fit(x, y).predict(x)
    assert predictions.shape == (len(x),)
    assert np.isfinite(predictions).all()
print(f"Installed distribution smoke passed: {package}")
