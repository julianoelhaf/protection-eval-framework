"""The historical launchers must select the requested Conda environment."""

import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = [ROOT / "hpc" / name for name in (
    "classification_runtime_analysis.sh", "regression_runtime_analysis.sh",
    "run_ablation_studies.sh", "run_classifier_model.sh", "run_classifiers_packed.sh",
    "run_regression_models.sh", "run_regressors_packed.sh",
)]


@pytest.mark.parametrize("launcher", LAUNCHERS, ids=lambda path: path.name)
@pytest.mark.parametrize("env_name,fail", [(None, False), ("my-env", False), ("my-env", True)])
def test_launcher_environment_selection(launcher, env_name, fail):
    lines = launcher.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("module load"))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("conda activate"))
    setup = "\n".join(lines[start : end + 1])
    command = (
        'module() { :; }\n'
        'conda() { printf "%s\\n" "$2"; [ "${FAIL_CONDA:-0}" != 1 ]; }\n'
        + setup + '\nprintf "continued\\n"\n'
    )
    env = os.environ.copy()
    env.pop("FRAMEWORK_CONDA_ENV", None)
    env["FAIL_CONDA"] = "1" if fail else "0"
    if env_name is not None:
        env["FRAMEWORK_CONDA_ENV"] = env_name
    result = subprocess.run(["bash", "-c", command], env=env, text=True, capture_output=True)
    assert result.stdout.splitlines()[0] == (env_name or "fcl_psp")
    assert (result.returncode != 0) is fail
    assert ("continued" in result.stdout) is not fail
