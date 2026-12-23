"""1D-CNN modern learned baseline, run through the IDENTICAL evaluation pipeline.

Answers the review finding that no modern learned (deep) baseline is reported: the
strongest learner elsewhere is a shallow MLP on flattened windows. This is a fixed,
untuned, representative 1D-CNN over the window (F=48 channels x L samples), trained
under the SAME episode-grouped 5-fold GroupKFold, per-fold train-only StandardScaler
(fit on the flattened features, exactly as the sklearn models see them), onset-only
FL validity, and the SAME metrics (macro-F1 for FC, MAE %line for FL). Reported as
mean +/- std over the 5 folds, matching every other table.

Architecture (fixed a priori, NOT tuned): 3x [Conv1d(k=5,pad=2)->BN->ReLU->MaxPool(2)]
with channel widths 48->64->128->128, global average pool, linear head. Adam lr 1e-3,
batch 256, <=50 epochs, early stop (patience 8) on an episode-grouped 10% train-internal
validation split. CrossEntropy (FC) / MSE (FL).

Run in the py_dl conda env (has torch+cu, sklearn, hydra, gridwaveforms):
    /path/to/conda/envs/py_dl/bin/python runs/harnesses/cnn_baseline.py <tag> <target> <wl>

Set CNN_CKPT_DIR to a unique shared directory per experiment to enable resume.
SIGUSR1 requests a pause at an epoch or fold boundary. Exit 99 indicates a saved
checkpoint. Reuse the same directory to continue, with the same CPU count and
GPU model and unchanged window files: a checkpoint records them and rejects a
continuation under different ones. Its result.json is the
completion record and contains the summary and per-fold results. CNN_OUT is
used for the unsliced invocation. The checkpoint directory holds only the
checkpoint and the result; filtered windows are scratch data under TMPDIR.
"""
import hashlib
import os
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

# A Slurm warning can arrive while the imports below still run and would end the process.
# Hold it until the checkpoint has installed its handler.
if os.environ.get("CNN_CKPT_DIR") and hasattr(signal, "SIGUSR1"):
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from sklearn import __version__ as sklearn_version
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_checkpoint import Checkpoint, PauseRequested, restore_rng, rng_state

CFG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config")
WINDIR = os.environ.get("WINDIR", "/path/to/datasets/PROTECT-90/windows/PROTECT-90")
OUT = os.environ.get("CNN_OUT", "/path/to/scratch/cnn_results.txt")
SEED = int(os.environ.get("CNN_SEED", "42"))
SMOKE = os.environ.get("CNN_SMOKE", "0") == "1"   # 1 fold, subsampled, 3 epochs (validation only)


def p(tag, stage, **kv):
    print(("[%s] %s %s" % (tag, stage, " ".join("%s=%s" % kv_ for kv_ in kv.items()))).rstrip(), flush=True)


def log(line):
    print(line, flush=True)
    with open(OUT, "a") as f:
        f.write(line + "\n")


class CNN1D(nn.Module):
    def __init__(self, n_channels, n_out):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(nn.Conv1d(ci, co, 5, padding=2), nn.BatchNorm1d(co),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(blk(n_channels, 64), blk(64, 128), blk(128, 128))
        self.head = nn.Linear(128, n_out)

    def forward(self, x):                       # x: (B, C, L)
        x = self.features(x)
        x = x.mean(dim=2)                        # global average pool over time
        return self.head(x)


def scale_reshape(windows, idx, sc, L, F, fit):
    X = np.asarray(windows[idx]).reshape(len(idx), L * F)
    X = sc.fit_transform(X) if fit else sc.transform(X)
    return X.reshape(len(idx), L, F).transpose(0, 2, 1).copy()   # (n, F, L)


def train_fold(Xtr, ytr, Xte, task, sids_tr, device, max_epochs, active, save_epoch):
    n_out = (int(ytr.max()) + 1) if task == "clf" else 1
    # episode-grouped internal val split for early stopping
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    tr_i, va_i = next(gss.split(Xtr, ytr, groups=sids_tr))
    yt = torch.tensor(ytr, dtype=(torch.long if task == "clf" else torch.float32))
    ds_tr = TensorDataset(torch.tensor(Xtr[tr_i]), yt[tr_i])
    ds_va = TensorDataset(torch.tensor(Xtr[va_i]), yt[va_i])
    dl_tr = DataLoader(ds_tr, batch_size=256, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=0)
    model = CNN1D(Xtr.shape[1], n_out).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss() if task == "clf" else nn.MSELoss()
    best_val, best_state, patience, wait = np.inf, None, 8, 0
    next_epoch, best_epoch = 0, None
    if active is not None:
        model.load_state_dict(active["model"])
        opt.load_state_dict(active["optimizer"])
        next_epoch = active["next_epoch"]
        best_val, best_state = active["best_val"], active["best_state"]
        best_epoch, wait = active["best_epoch"], active["wait"]
        restore_rng(active["rng"])

    for epoch in range(next_epoch, max_epochs):
        if wait >= patience:
            break
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb) if task == "clf" else lossf(out.squeeze(1), yb)
            loss.backward(); opt.step()
        model.eval(); vloss = 0.0; nb = 0
        with torch.no_grad():
            for xb, yb in dl_va:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vloss += (lossf(out, yb) if task == "clf" else lossf(out.squeeze(1), yb)).item(); nb += 1
        vloss /= max(nb, 1)
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch, wait = epoch + 1, 0
        else:
            wait += 1
        next_epoch = epoch + 1
        if save_epoch is not None:
            save_epoch({
                "next_epoch": next_epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "best_val": best_val,
                "best_state": best_state,
                "best_epoch": best_epoch,
                "wait": wait,
                "rng": rng_state(device),
            })
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            xb = torch.tensor(Xte[i:i + 512]).to(device)
            out = model(xb)
            preds.append((out.argmax(1) if task == "clf" else out.squeeze(1)).cpu().numpy())
    return np.concatenate(preds), next_epoch, best_epoch, va_i


def array_digest(values):
    array = np.ascontiguousarray(values)
    if array.dtype.hasobject:
        array = array.astype(str)
    h = hashlib.sha256(f"{array.dtype}:{array.shape}".encode())
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def run_folds(tag, windows, y, sample_ids, task, device, n_splits, max_epochs, checkpoint,
              *, smoke=False):
    state = checkpoint.read_state() if checkpoint else {"completed": [], "active": None, "rng": None}
    completed = state["completed"]
    if state["rng"] is not None:
        restore_rng(state["rng"])
    _, length, features = windows.shape
    yv = y.astype(np.int64 if task == "clf" else np.float32)
    folds = GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=sample_ids)
    for fold, (tr, te) in enumerate(folds, 1):
        if fold <= len(completed):
            continue
        if smoke:
            tr, te = tr[:3000], te[:800]
        sc = StandardScaler(copy=False)
        Xtr = scale_reshape(windows, tr, sc, length, features, fit=True)
        Xte = scale_reshape(windows, te, sc, length, features, fit=False)

        def save_epoch(active):
            checkpoint.advance(
                {"completed": completed, "active": active, "rng": active["rng"]},
                fold=fold, epoch=active["next_epoch"],
            )

        pred, epochs, best_epoch, va_i = train_fold(
            Xtr, yv[tr], Xte, task, sample_ids[tr], device, max_epochs, state["active"],
            save_epoch if checkpoint else None,
        )
        score = (
            float(f1_score(yv[te], pred, average="macro", zero_division=0))
            if task == "clf" else float(mean_absolute_error(yv[te], pred))
        )
        row = {"fold": fold, "epochs": epochs, "best_epoch": best_epoch, "score": score}
        if checkpoint:
            row.update(
                train=array_digest(tr), validation=array_digest(tr[va_i]), test=array_digest(te),
                predictions=array_digest(pred),
            )
        completed.append(row)
        p(tag, "FOLD", fold=fold, epochs=epochs, score=round(score, 4))
        del Xtr, Xte
        state = {"completed": completed, "active": None, "rng": None}
        if checkpoint:
            state["rng"] = rng_state(device)
            checkpoint.advance(state, fold=fold)
        if smoke:
            break
    return completed


def main():
    tag, target, wl = sys.argv[1:4]
    checkpoint_dir = os.environ.get("CNN_CKPT_DIR")
    if checkpoint_dir and SMOKE:
        raise ValueError("CNN_SMOKE only runs one fold. Use the five-fold pilot for resume checks.")
    context = Checkpoint(checkpoint_dir) if checkpoint_dir else nullcontext()
    with context as checkpoint:
        try:
            run(tag, target, wl, checkpoint)
        except PauseRequested:
            return 99
    return 0


def run(tag, target, wl, checkpoint):
    t_start = time.monotonic()
    with initialize_config_dir(config_dir=CFG_DIR, version_base=None):
        cfg = compose(config_name="main-config", overrides=[
            f"training.target_label={target}",
            f"window_extraction.window_length={wl}",
            f"window_extraction.windows_local_dir={WINDIR}",
            "tracking.mode=disabled"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    p(tag, "RUN", target=target, wl=wl, device=device, torch=torch.__version__, seed=SEED)

    from protection_eval.models.run_model import get_sample_ids_and_fault_targets, write_filtered_memmap
    from gridwaveforms.windows_helper import load_windows_and_labels
    windows, labels, ri = load_windows_and_labels(cfg)
    sample_ids, y, _ = get_sample_ids_and_fault_targets(labels, cfg)
    sample_ids = np.asarray(sample_ids)
    y = np.asarray(y)
    if checkpoint:
        source = Path(windows.filename).resolve()
        source_stat = source.stat()
        checkpoint.identity = {
            "version": 1, "tag": tag, "seed": SEED, "device": device,
            "torch": str(torch.__version__), "sklearn": sklearn_version,
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "windows": [str(source), source_stat.st_size, source_stat.st_mtime_ns],
            "groups": array_digest(sample_ids), "labels": array_digest(y),
            "rows": array_digest(ri) if ri is not None else None,
        }
        result = checkpoint.read_result()
        if result is not None:
            checkpoint.cleanup()
            print(result["summary"], flush=True)
            return
    if ri is not None:
        # The filtered copy is scratch data: it goes to TMPDIR, never to the checkpoint directory.
        windows = write_filtered_memmap(windows, ri)
    task = "clf" if target == "event_type" else "reg"
    N, L, F = windows.shape
    p(tag, "DATA", N=N, L=L, F=F, task=task)

    n_splits = int(cfg.training.n_splits)
    completed = run_folds(tag, windows, y, sample_ids, task, device, n_splits,
                          3 if SMOKE else 50, checkpoint, smoke=SMOKE)

    scores = np.array([row["score"] for row in completed])
    name = "macroF1" if task == "clf" else "MAE"
    summary = (f"[{tag}] {target} cnn1d W={wl} {name} mean={scores.mean():.4f} std={scores.std():.4f} "
               f"per_fold={[round(float(x), 4) for x in scores]} device={device} "
               f"({time.monotonic()-t_start:.0f}s)")
    if checkpoint:
        if [row["fold"] for row in completed] != list(range(1, n_splits + 1)):
            raise RuntimeError("Cannot publish incomplete CNN fold results")
        checkpoint.publish(summary, completed)
        print(summary, flush=True)
    else:
        log(summary)
    p(tag, "DONE", total_s=round(time.monotonic() - t_start))


if __name__ == "__main__":
    sys.exit(main())
