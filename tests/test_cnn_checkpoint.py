"""Resumable CNN training: equal results after an interruption, and what a checkpoint refuses.

These tests need PyTorch and POSIX signals. The framework's pinned environment has no PyTorch,
so they are skipped there and run in the CI job that installs it.
"""

import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading

import pytest

torch = pytest.importorskip("torch")
if not hasattr(signal, "SIGUSR1"):
    pytest.skip("the checkpoint uses POSIX signals and file locks", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]
HARNESSES = ROOT / "runs" / "harnesses"
sys.path.insert(0, str(HARNESSES))

import cnn_checkpoint_pilot as pilot  # noqa: E402
from cnn_checkpoint import Checkpoint  # noqa: E402
from test_model_entry_point import training_partition  # noqa: E402,F401

EMPTY = {"completed": [], "active": None, "rng": None}


@pytest.fixture(autouse=True)
def reproducible_torch():
    threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


@pytest.mark.parametrize("boundary", ["epoch", "fold"])
def test_paused_run_continues_to_the_uninterrupted_result(tmp_path, boundary):
    control = pilot.run(tmp_path, "control", "cpu")
    pilot.verify_interruption(tmp_path, boundary, boundary, control)


def test_run_continues_from_periodic_checkpoint_after_hard_stop(tmp_path):
    control = pilot.verify_hard_stop(tmp_path)
    assert [row["fold"] for row in control] == [1, 2, 3, 4, 5]


def test_checkpoint_and_result_reject_another_identity(tmp_path):
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.identity = {"seed": 1}
        checkpoint.advance(dict(EMPTY), fold=1)
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.identity = {"seed": 2}
        with pytest.raises(ValueError, match="Configuration or inputs changed"):
            checkpoint.read_state()
        checkpoint.identity = {"seed": 1}
        assert checkpoint.read_state()["completed"] == []
        checkpoint.publish("summary", [])
    assert not (tmp_path / "resume.pt").exists()
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.identity = {"seed": 2}
        with pytest.raises(ValueError, match="Configuration or inputs changed"):
            checkpoint.read_result()
        checkpoint.identity = {"seed": 1}
        assert checkpoint.read_result()["summary"] == "summary"


def test_directory_has_one_owner(tmp_path):
    with Checkpoint(tmp_path):
        with pytest.raises(RuntimeError, match="Another process owns"):
            with Checkpoint(tmp_path):
                pass


def test_signal_sent_before_the_handler_exists_requests_a_pause(tmp_path):
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    # Sent to this thread: PyTorch's worker threads were started earlier and do not hold the signal.
    signal.pthread_kill(threading.get_ident(), signal.SIGUSR1)
    with Checkpoint(tmp_path) as checkpoint:
        checkpoint.identity = {}
        assert checkpoint.signal_at is not None
        with pytest.raises(pilot.PauseRequested):
            checkpoint.advance(dict(EMPTY), fold=1)
    assert (tmp_path / "resume.pt").is_file()


def python(code, **environment):
    return subprocess.run(
        [sys.executable, "-c", code], env=dict(os.environ, **environment),
        capture_output=True, text=True, timeout=120,
    )


def test_harness_holds_the_signal_while_it_imports(tmp_path):
    code = (
        f"import signal, sys; sys.path.insert(0, {str(HARNESSES)!r}); import cnn_baseline; "
        "print(signal.SIGUSR1 in signal.pthread_sigmask(signal.SIG_BLOCK, []))"
    )
    held = python(code, CNN_CKPT_DIR=str(tmp_path))
    assert held.stdout.strip() == "True", held.stderr
    unsliced = python(code, CNN_CKPT_DIR="")
    assert unsliced.stdout.strip() == "False", unsliced.stderr


def test_harness_imports_without_fcntl():
    code = (
        f"import sys; sys.modules['fcntl'] = None; sys.path.insert(0, {str(HARNESSES)!r}); "
        "import cnn_baseline; print('imported')"
    )
    result = python(code, CNN_CKPT_DIR="")
    assert result.stdout.strip() == "imported", result.stderr


def harness(tag, partition, cwd, *, pending_signal=False, **environment):
    def send_before_start():
        # A blocked signal stays pending across exec, like a warning that arrives during start-up.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
        os.kill(os.getpid(), signal.SIGUSR1)

    return subprocess.run(
        [sys.executable, str(HARNESSES / "cnn_baseline.py"), tag, "y_fault_location", "0.010"],
        cwd=cwd, env=dict(os.environ, WINDIR=str(partition), CUDA_VISIBLE_DEVICES="",
                          WANDB_MODE="disabled", **environment),
        capture_output=True, text=True, timeout=300,
        preexec_fn=send_before_start if pending_signal else None,
    )


def fold_scores(directory):
    return [row["score"] for row in json.loads((directory / "result.json").read_text())["folds"]]


def test_command_gives_the_same_scores_with_and_without_a_checkpoint(tmp_path, training_partition):  # noqa: F811
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    common = {"TMPDIR": str(scratch)}

    unsliced = harness("plain", training_partition, tmp_path, CNN_OUT=str(tmp_path / "plain.txt"), **common)
    assert unsliced.returncode == 0, unsliced.stderr
    line = (tmp_path / "plain.txt").read_text()
    reported = [float(x) for x in re.search(r"per_fold=\[(.*?)\]", line).group(1).split(",")]
    assert len(reported) == 5

    whole = tmp_path / "whole"
    complete = harness("whole", training_partition, tmp_path, CNN_CKPT_DIR=str(whole), **common)
    assert complete.returncode == 0, complete.stderr
    assert [round(score, 4) for score in fold_scores(whole)] == reported
    assert sorted(path.name for path in whole.iterdir()) == ["result.json", "run.lock"]

    sliced = tmp_path / "sliced"
    paused = harness("sliced", training_partition, tmp_path, pending_signal=True,
                     CNN_CKPT_DIR=str(sliced), **common)
    assert paused.returncode == 99, paused.stderr
    assert sorted(path.name for path in sliced.iterdir()) == ["resume.pt", "run.lock"]
    continued = harness("sliced", training_partition, tmp_path, CNN_CKPT_DIR=str(sliced), **common)
    assert continued.returncode == 0, continued.stderr
    assert fold_scores(sliced) == fold_scores(whole)

    repeated = harness("sliced", training_partition, tmp_path, CNN_CKPT_DIR=str(sliced), **common)
    assert repeated.returncode == 0, repeated.stderr
    assert "per_fold=" in repeated.stdout
    assert not list(scratch.iterdir())


def test_command_reports_a_missing_scratch_directory(tmp_path, training_partition):  # noqa: F811
    result = harness("missing", training_partition, tmp_path, TMPDIR=str(tmp_path / "missing"),
                     CNN_OUT=str(tmp_path / "out.txt"))
    assert result.returncode != 0
    assert "TMPDIR is not an existing directory" in result.stderr
    assert not (tmp_path / "out.txt").exists()
