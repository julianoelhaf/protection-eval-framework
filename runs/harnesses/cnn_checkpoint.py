"""Shared-storage state for a sliced CNN experiment."""
import fcntl
import json
import os
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


class PauseRequested(Exception):
    """The next invocation can continue from the saved checkpoint."""


def rng_state(device):
    np_state = np.random.get_state()
    return {
        "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None,
    }


def restore_rng(state):
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), *np_state[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


class Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "resume.pt"
        self.result_path = self.directory / "result.json"
        self.signal_at = None
        self.identity = None

    def request_pause(self, *_):
        # The signal handler only records the request. Training writes at a safe boundary.
        if self.signal_at is None:
            self.signal_at = time.monotonic()

    def __enter__(self):
        self.lock = (self.directory / "run.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            raise RuntimeError(f"Another process owns {self.directory}") from exc
        self.previous_handler = signal.signal(signal.SIGUSR1, self.request_pause)
        if os.environ.get("SLURM_JOB_ID"):
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1})
        return self

    def __exit__(self, *_):
        signal.signal(signal.SIGUSR1, self.previous_handler)
        self.lock.close()

    def _checked(self, document):
        if document["identity"] != self.identity:
            raise ValueError(f"Configuration or inputs changed for {self.directory}")
        return document

    def read_result(self):
        if self.result_path.exists():
            return self._checked(json.loads(self.result_path.read_text()))
        return None

    def read_state(self):
        if self.state_path.exists():
            return self._checked(torch.load(self.state_path, map_location="cpu", weights_only=True))
        return {"completed": [], "active": None, "rng": None}

    def advance(self, state, *, fold, epoch=None):
        timestamp = self.signal_at
        if timestamp is not None or epoch is None or epoch % 5 == 0:
            atomic_write(self.state_path, lambda handle: torch.save(
                {"identity": self.identity, **state}, handle
            ))
        if timestamp is not None:
            print(f"SLICE_PAUSE fold={fold} epoch={epoch} bytes={self.state_path.stat().st_size} "
                  f"signal_to_checkpoint_s={time.monotonic() - timestamp:.3f}", flush=True)
            raise PauseRequested

    def publish(self, summary, completed):
        result = {"identity": self.identity, "summary": summary, "folds": completed}
        atomic_write(self.result_path, lambda handle: handle.write(
            (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
        ))
        self.cleanup()

    def cleanup(self):
        self.state_path.unlink(missing_ok=True)
        # The filtered copy is written under a process-unique name derived from filtered.raw.
        for leftover in self.directory.glob("filtered*.raw"):
            leftover.unlink(missing_ok=True)
