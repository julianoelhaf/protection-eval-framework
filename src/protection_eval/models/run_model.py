import atexit
import copy
import errno
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import hydra
from protection_eval._configuration import config_directory
import numpy as np
import pandas as pd
import wandb
from gridwaveforms.config import MainConfig
from gridwaveforms.constants import FAULT_ID_TO_LABEL, FAULT_LABEL_TO_ID
from gridwaveforms.windows_helper import load_windows_and_labels
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from protection_eval.models import data_sparsity
from protection_eval.models.cv_reporting import (
    cv_metric_spec,
    log_cv_summary,
    log_dataset_overview,
    print_fold_metrics_tables,
    select_best_fold,
    validate_cv_results,
)
from protection_eval.models.model_utils import create_model_from_name, get_task_type
from protection_eval.models.posthoc_analysis import get_run_out_dir, save_offline_outputs
from protection_eval.models.posthoc_runner import run_posthoc_from_oof
from protection_eval.models.wand_utils import wandb_log_dataset_params, wandb_log_model_params

# ---- Pick which label columns you want to carry into OOF ----
OOF_LABEL_COLS = [
    "sample_id",
    "event_type",
    "fault_class",
    "status",
    "y_fault_line",
    "y_fault_location",
]


logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_classification_model(
    model, X_test: np.ndarray, y_test: np.ndarray, *, y_pred=None
) -> Tuple[float, float, float]:
    if y_pred is None:
        y_pred = model.predict(X_test)

    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    logger.info(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1-score: {f1:.3f}")
    return float(precision), float(recall), float(f1)


def evaluate_regression_model(
    model, X_test: np.ndarray, y_test: np.ndarray, *, y_pred=None
) -> Tuple[float, float, float]:
    if y_pred is None:
        y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    logger.info(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}. R2 Score: {r2:.3f}")
    return float(mae), float(rmse), float(r2)


def build_fault_label(
    event_type: str,
    a: bool,
    b: bool,
    c: bool,
    is_grounded: bool,
    status: str,
) -> str:
    # Any window not containing the fault start is treated as no_fault
    if status != "fault_start":
        return "no_fault"

    phases = ("A" if a else "") + ("B" if b else "") + ("C" if c else "")
    if not phases:
        raise ValueError(
            "status='fault_start' but no phase selected: "
            f"event_type={event_type}, A={a}, B={b}, C={c}"
        )

    ground = "G" if is_grounded else ""
    return f"{event_type}_{phases}{ground}"


def create_fault_classes(labels: pd.DataFrame) -> List[int]:
    required_cols = {
        "event_type",
        "y_phase_A",
        "y_phase_B",
        "y_phase_C",
        "y_is_grounded",
        "status",
    }
    missing = required_cols - set(labels.columns)
    if missing:
        raise ValueError(
            f"Missing columns required for 'fault_class': {sorted(missing)}. "
            f"Found columns: {labels.columns.tolist()}"
        )

    cols = [
        "event_type",
        "y_phase_A",
        "y_phase_B",
        "y_phase_C",
        "y_is_grounded",
        "status",
    ]

    fault_classes: List[int] = []
    for event_type, a, b, c, grounded, status in labels[cols].itertuples(index=False, name=None):
        fault_label = build_fault_label(
            event_type=event_type,
            a=bool(a),
            b=bool(b),
            c=bool(c),
            is_grounded=bool(grounded),
            status=status,
        )

        try:
            fault_classes.append(FAULT_LABEL_TO_ID[fault_label])

        except KeyError as e:
            raise ValueError(
                f"Unknown fault label '{fault_label}'. " "Check FAULT_LABEL_TO_ID consistency."
            ) from e

    return fault_classes


def get_sample_ids_and_fault_targets(
    labels: pd.DataFrame, config: MainConfig
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if "sample_id" not in labels.columns:
        raise ValueError("Missing required column: 'sample_id' in labels DataFrame.")

    sample_ids = labels["sample_id"].to_numpy(dtype=int)
    target_label = config.training.target_label

    # Always create fault_class for downstream analysis (cheap + useful)
    labels["fault_class"] = create_fault_classes(labels)

    # ---- IMPORTANT: if target_label == 'event_type', you actually want fault_class (int IDs) ----
    if target_label == "event_type" or target_label == "fault_class":
        logger.debug(
            f"Target label '{target_label}' requested; using 'fault_class' as target variable."
        )
        y = labels["fault_class"].to_numpy(dtype=int)
        return sample_ids, y, labels

    if target_label not in labels.columns:
        raise ValueError(
            f"Fault target column '{target_label}' not found in labels DataFrame. "
            f"Available columns: {labels.columns.tolist()}"
        )

    # ---- Otherwise, use the requested label column as-is, with correct dtype ----
    fault_target_types = {
        "y_fault_present": int,
        "y_fault_location": float,
        # event_type handled above
    }

    if target_label not in fault_target_types:
        raise ValueError(
            f"Invalid target_label '{target_label}'. Supported labels: {list(fault_target_types.keys()) + ['event_type']}"
        )

    y = labels[target_label].to_numpy().astype(fault_target_types[target_label])
    logger.debug(f"Extracted {len(sample_ids)} samples with fault target '{target_label}'.")
    logger.debug(f"Shape of target variable y: {y.shape}")

    return sample_ids, y, labels


def select_relay_features(
    windows: np.ndarray,
    config: MainConfig,
) -> tuple[np.ndarray, dict]:
    """
    Select relay/channel subsets from windows of shape (N, L, F).

    Modes:
        - full
        - single_relay
        - relay_subset
        - drop_one_relay
    """
    if not hasattr(config, "ablation") or not config.ablation.enabled:
        return windows, {
            "enabled": False,
            "mode": "full",
            "selected_relays": list(range(8)),
            "n_features_out": int(windows.shape[2]),
        }

    mode = config.ablation.mode
    n_relays = int(config.ablation.n_relays)
    features_per_relay = int(config.ablation.features_per_relay)
    # total_expected = n_relays * features_per_relay

    # if windows.ndim != 3:
    #     raise ValueError(f"Expected windows with shape (N, L, F), got {windows.shape}")

    # if windows.shape[2] != total_expected:
    #     raise ValueError(
    #         f"Expected {total_expected} features "
    #         f"({n_relays} relays x {features_per_relay} features), "
    #         f"but got {windows.shape[2]}."
    #     )

    def relay_to_cols(relay_idx: int) -> list[int]:
        start = relay_idx * features_per_relay
        end = start + features_per_relay
        return list(range(start, end))

    all_relays = list(range(n_relays))

    if mode == "full":
        selected_relays = all_relays

    elif mode == "single_relay":
        relay_index = config.ablation.relay_index
        if relay_index is None:
            raise ValueError("ablation.relay_index must be set for mode='single_relay'")
        if relay_index not in all_relays:
            raise ValueError(f"relay_index must be in {all_relays}, got {relay_index}")
        selected_relays = [relay_index]

    elif mode == "relay_subset":
        relay_indices = list(config.ablation.relay_indices)
        if not relay_indices:
            raise ValueError("ablation.relay_indices must be non-empty for mode='relay_subset'")
        invalid = [r for r in relay_indices if r not in all_relays]
        if invalid:
            raise ValueError(f"Invalid relay_indices: {invalid}; valid range is {all_relays}")
        selected_relays = sorted(set(relay_indices))

    elif mode == "drop_one_relay":
        relay_index = config.ablation.relay_index
        if relay_index is None:
            raise ValueError("ablation.relay_index must be set for mode='drop_one_relay'")
        if relay_index not in all_relays:
            raise ValueError(f"relay_index must be in {all_relays}, got {relay_index}")
        selected_relays = [r for r in all_relays if r != relay_index]

    else:
        raise ValueError(f"Unknown ablation mode: {mode}")

    selected_cols = []
    for relay_idx in selected_relays:
        selected_cols.extend(relay_to_cols(relay_idx))

    windows_selected = windows[:, :, selected_cols]

    meta = {
        "enabled": True,
        "mode": mode,
        "selected_relays": selected_relays,
        "selected_cols": selected_cols,
        "n_features_in": int(windows.shape[2]),
        "n_features_out": int(windows_selected.shape[2]),
    }

    if config.ablation.relay_index is not None:
        meta["relay_index"] = int(config.ablation.relay_index)

    return windows_selected, meta


def write_filtered_memmap(
    X: np.memmap,
    row_indices: np.ndarray,
    out_path: str | Path | None = None,
    dtype=np.float32,
    chunk_size: int = 4096,
) -> np.memmap:
    if out_path is None:
        scratch = os.environ.get("TMPDIR")
        scratch_dir = Path(scratch) if scratch else Path(tempfile.gettempdir())
        if scratch and not scratch_dir.is_dir():
            raise FileNotFoundError(f"TMPDIR is not an existing directory: {scratch_dir}")
        out_path = scratch_dir / "filtered_windows.raw"
    else:
        out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_out = int(row_indices.size)
    L, F = int(X.shape[1]), int(X.shape[2])

    # The memmap below is created sparse, so a full file system would only show up later as a
    # bus error in the middle of the copy. Compare the required size with the free space first.
    needed = n_out * L * F * np.dtype(dtype).itemsize
    free = shutil.disk_usage(out_path.parent).free
    if needed > free:
        raise OSError(
            errno.ENOSPC,
            f"Filtered windows need {needed} bytes but {out_path.parent} has {free} free. "
            "Set TMPDIR to a scratch directory with enough space.",
        )
    logger.info(f"Writing {needed} bytes of filtered windows to {out_path.parent}")

    # RACE-SAFE: never write to a fixed shared path. Concurrent jobs (e.g. SLURM-array folds of the
    # same config) previously opened the SAME out_path with mode="w+", so one job could truncate and
    # rewrite the file while another was still reading it mid-computation -> corrupted rows. Write to
    # a PROCESS-UNIQUE path so two jobs can never collide, and schedule removal at process exit.
    # Callers use only the returned array, so the internal filename is irrelevant.
    unique_path = out_path.with_name(
        f"{out_path.stem}.pid{os.getpid()}.{uuid.uuid4().hex}{out_path.suffix}"
    )
    atexit.register(lambda p=unique_path: p.unlink(missing_ok=True))

    X_out = np.memmap(unique_path, mode="w+", dtype=dtype, shape=(n_out, L, F))

    for i in range(0, n_out, chunk_size):
        j = min(i + chunk_size, n_out)
        idx = row_indices[i:j]
        X_out[i:j] = X[idx]  # bounded copy: only chunk_size rows at a time

    X_out.flush()
    return X_out


@hydra.main(version_base=None, config_path=str(config_directory()), config_name="main-config.yaml")
def main(config: MainConfig) -> None:
    start_time = time.time()
    logger.info("Starting training process...")

    # Load preprocessed windows and labels
    windows, labels, row_indices = load_windows_and_labels(config)

    # IMPORTANT: align windows with labels if fault-only filtering happened
    if row_indices is not None:
        windows = write_filtered_memmap(windows, row_indices)
        logger.info(f"Filtered windows shape: {windows.shape}")  # should match labels rows now

    windows, ablation_meta = select_relay_features(windows, config)
    # logger.info(f"Ablation setup: {json.dumps(ablation_meta, indent=2)}")
    logger.info(f"Windows shape after relay selection: {windows.shape}")

    # Extract sample IDs and labels (adds fault_class if needed)
    sample_ids, y, labels = get_sample_ids_and_fault_targets(labels, config)

    # Apply data sparsity transformation
    window_data, new_shape = data_sparsity.apply_sparsity_transform(
        windows, config, data_sparsity.sparsity_feature_names(config, ablation_meta)
    )

    # Get task type from target_label
    task_type = get_task_type(config)

    # ----------------------------
    # W&B init
    # ----------------------------
    wandb.init(
        project=config.tracking.project,
        entity=config.tracking.entity,
        mode=config.tracking.mode,
    )

    if task_type in ("binary", "multiclass"):
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError(
                f"Classification target y must be integer class IDs, got dtype={y.dtype}. "
                "This would break FAULT_ID_TO_LABEL mapping."
            )

    wandb_log_dataset_params(
        n_samples=len(sample_ids),
        window_shape=new_shape,
        task_type=task_type,
        config=config,
    )
    wandb_log_model_params(config)

    model = create_model_from_name(config)
    logger.info(f"Using model: {config.model.model_name}")

    grouped_k_fold = GroupKFold(n_splits=config.training.n_splits)

    fold_metrics = []
    oof_parts = []

    oof_label_cols = [c for c in OOF_LABEL_COLS if c in labels.columns]

    log_dataset_overview(
        window_data=window_data,
        y=y,
        sample_ids=sample_ids,
        task_type=task_type,
        logger=logger,
        fault_id_to_label=FAULT_ID_TO_LABEL,
    )

    for i, (train_idx, test_idx) in enumerate(
        grouped_k_fold.split(window_data, y, groups=sample_ids), start=1
    ):
        X_train, X_test = window_data[train_idx], window_data[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler(copy=False)
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model_time = time.time()
        model_fold = copy.deepcopy(model)
        model_fold.fit(X_train, y_train)
        logger.info(f"Split {i} training time: {time.time()-model_time:.2f} seconds")

        # ---- Predict ----
        y_pred = model_fold.predict(X_test)

        # ---- Fold-level metrics (as before) ----
        metrics = (
            evaluate_classification_model(model_fold, X_test, y_test, y_pred=y_pred)
            if task_type in ("binary", "multiclass")
            else evaluate_regression_model(model_fold, X_test, y_test, y_pred=y_pred)
        )
        metric_names = (
            ["precision", "recall", "f1_score"]
            if task_type in ("binary", "multiclass")
            else ["mae", "rmse", "r2"]
        )
        fold_metrics.append(dict(zip(metric_names, metrics)))

        # ---- OOF rows: start from label slice (aligned by row) ----
        # Use .iloc because test_idx are positional indices
        # Sanity-check: only keep cols that exist

        oof_df = labels.iloc[test_idx][oof_label_cols].copy()
        oof_df["fold"] = i
        oof_df["y_true"] = y_test
        oof_df["y_pred"] = y_pred

        oof_parts.append(oof_df)
        del model_fold, X_train, X_test

    # ---- after folds loop ----
    logger.info("All folds completed.")

    # Safety checks (no wandb.finish here; just raise)
    try:
        validate_cv_results(oof_parts_len=len(oof_parts), fold_metrics=fold_metrics)
    except ValueError as e:
        logger.error(str(e))
        wandb.summary["completed"] = False
        wandb.finish(exit_code=1)
        return

    oof_df = pd.concat(oof_parts, axis=0, ignore_index=True)

    out_dir = get_run_out_dir(config)

    # Save only columns you’ll want offline (keep it lean, but include your OOF label cols)
    keep_cols = [c for c in oof_label_cols if c in oof_df.columns] + [
        "fold",
        "y_true",
        "y_pred",
    ]
    oof_df_to_save = oof_df[keep_cols].copy()

    save_offline_outputs(
        out_dir=out_dir,
        oof_df=oof_df_to_save,
        fold_metrics=fold_metrics,
        config=config,
    )

    # Posthoc is separate & optional
    run_posthoc_from_oof(
        oof_df=oof_df,
        task_type=task_type,
        prefix="cv/oof",
        enforce_all_known_classes=True,
        log_selection_metrics=True,
    )
    logger.info("Posthoc analysis completed.")

    print_fold_metrics_tables(
        fold_metrics_all=fold_metrics,
        oof_parts=oof_parts,
        task_type=task_type,
        logger=logger,
    )
    # ---- CV summary logging ----

    keys, best_key, best_mode = cv_metric_spec(task_type)
    log_cv_summary(fold_metrics=fold_metrics, keys=keys, prefix="cv")

    best_fold = select_best_fold(fold_metrics=fold_metrics, best_key=best_key, best_mode=best_mode)
    logger.info(f"Best fold index ({best_key}): {best_fold}")

    wandb.summary["completed"] = True
    wandb.summary["best_fold_index"] = best_fold

    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"Training process completed in {elapsed_time:.2f} seconds.")

    wandb.finish()


if __name__ == "__main__":
    logger.setLevel(logging.DEBUG)
    main()
