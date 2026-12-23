"""Exercise the real CNN fold loop on a small, read-only grouped fixture."""
import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path

# Hold an early Slurm warning until the checkpoint has installed its handler.
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from cnn_baseline import run_folds
from cnn_checkpoint import Checkpoint, PauseRequested

EPOCHS = 4
LONG_EPOCHS = 40    # enough for early stopping and for a periodic checkpoint
FOLDS = 5
SEED = 42


class HardStop(Exception):
    """Stands in for a job that ends without a pause, after its last periodic checkpoint."""


class PilotCheckpoint(Checkpoint):
    def __init__(self, path, pause):
        super().__init__(path)
        self.pause = pause

    def advance(self, state, *, fold, epoch=None):
        if self.pause == "epoch" and fold == 1 and epoch == 2:
            assert state["active"]["best_epoch"] is not None
            self.request_pause()
        if self.pause == "fold" and fold == 1 and epoch is None:
            self.request_pause()
        if self.pause == "stop" and fold == 1 and epoch == 7:
            raise HardStop
        if self.pause == "signal" and fold == 1 and epoch == 1:
            print("WAITING_FOR_SLURM_SIGNAL", flush=True)
            # Long enough to reach the warning of the five-minute Slurm limit after a fast start.
            until = time.monotonic() + 270
            while self.signal_at is None and time.monotonic() < until:
                time.sleep(0.1)
            if self.signal_at is None:
                raise RuntimeError("Slurm warning did not reach the Python job step")
        super().advance(state, fold=fold, epoch=epoch)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    path = root / "windows.npy"
    if not path.exists():
        data = np.random.default_rng(SEED).normal(size=(600, 16, 3)).astype(np.float32)
        np.save(path, data)
        path.chmod(0o444)
    return path


def run(root, name, device, pause=None, epochs=EPOCHS):
    path = fixture(root)
    source_digest = digest(path)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    groups = np.repeat(np.arange(50), 12)
    y = (groups % 2).astype(np.int64)
    with PilotCheckpoint(root / name, pause) as checkpoint:
        checkpoint.identity = {
            "fixture": source_digest, "seed": SEED, "device": device,
            "epochs": epochs, "folds": FOLDS,
        }
        try:
            if checkpoint.read_result() is None:
                result = run_folds(name, np.load(path, mmap_mode="r"), y, groups, "clf",
                                   device, FOLDS, epochs, checkpoint)
                assert [row["fold"] for row in result] == list(range(1, FOLDS + 1))
                checkpoint.publish(name, result)
        finally:
            assert digest(path) == source_digest
    return json.loads((root / name / "result.json").read_text())["folds"]


def verify_interruption(root, name, pause, control):
    try:
        run(root, name, "cpu", pause)
    except PauseRequested:
        assert (root / name / "resume.pt").is_file()
        assert not (root / name / "result.json").exists()
    else:
        raise AssertionError(f"{name} did not pause")
    assert run(root, name, "cpu") == control
    assert not (root / name / "resume.pt").exists()
    assert run(root, name, "cpu") == control


def verify_hard_stop(root):
    control = run(root, "long-control", "cpu", epochs=LONG_EPOCHS)
    assert min(row["epochs"] for row in control) < LONG_EPOCHS, "no fold stopped early"
    try:
        run(root, "long-stop", "cpu", "stop", LONG_EPOCHS)
    except HardStop:
        saved = torch.load(root / "long-stop" / "resume.pt", weights_only=True)
        # Epochs 6 and 7 were trained after this checkpoint and are lost.
        assert saved["active"]["next_epoch"] == 5
    else:
        raise AssertionError("long-stop did not stop")
    assert run(root, "long-stop", "cpu", epochs=LONG_EPOCHS) == control
    return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["cpu", "gpu-slice", "gpu-resume"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

    if args.phase == "cpu":
        control = run(args.directory, "cpu-control", "cpu")
        verify_interruption(args.directory, "cpu-epoch", "epoch", control)
        verify_interruption(args.directory, "cpu-fold", "fold", control)
        verify_hard_stop(args.directory)
        duplicate = args.directory / "duplicate"
        with Checkpoint(duplicate):
            try:
                with Checkpoint(duplicate):
                    raise AssertionError("duplicate launch obtained the lock")
            except RuntimeError as exc:
                assert "Another process owns" in str(exc)
        print("CPU_PARITY_PASS", json.dumps(control), flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("GPU phase requires a CUDA-enabled PyTorch allocation")
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    if args.phase == "gpu-slice":
        try:
            run(args.directory, "gpu-restart", "cuda", "signal")
        except PauseRequested:
            return 99
        raise AssertionError("GPU slice did not pause")

    assert (args.directory / "gpu-restart" / "resume.pt").is_file()
    resumed = run(args.directory, "gpu-restart", "cuda")
    assert not (args.directory / "gpu-restart" / "resume.pt").exists()
    control = run(args.directory, "gpu-control", "cuda")
    assert resumed == control
    print("GPU_PARITY_PASS", json.dumps(resumed), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
