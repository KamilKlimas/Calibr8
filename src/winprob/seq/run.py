import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from winprob.core.state import FEATURE_COLUMNS
from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.splits import group_kfold_split
from winprob.paths import MODELS_DIR, REPORTS_DIR
from winprob.seq.artifacts import save_fold_artifact
from winprob.seq.calibrate import fit_fold_temperatures
from winprob.seq.train import prepare_fold, set_seed, train_model

logger = logging.getLogger(__name__)


def evaluate_sequence_model(
    df: pd.DataFrame,
    n_splits: int,
    epochs: int,
    lr: float,
    seed: int = 42,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    plot_filename_before: str = "seq_reliability_before.png",
    plot_filename_after: str = "seq_reliability_after.png",
    hidden_size: int = 64,
    num_layers: int = 1,
) -> dict[str, Any]:
    """Trains one model per fold, scores the held-out rows and saves the artifacts.

    Two things are worth knowing before reading the numbers. The held-out fold is
    also handed to train_model as its evaluation loader, so the per-epoch loss is
    measured on the rows the final metrics use; nothing selects on it, but it is not
    a clean validation set. And the temperatures are cross-fitted: T[i] is fitted on
    every fold except i, which is what keeps calibration out-of-fold too.
    """
    fold_logits = []
    fold_targets = []
    artifacts_to_save = []

    for fold_idx, (train_idx, test_idx) in enumerate(group_kfold_split(df, n_splits)):
        set_seed(seed + fold_idx)
        train_loader, eval_loader, scaler = prepare_fold(df, train_idx, test_idx)
        model, _ = train_model(
            train_loader,
            eval_loader,
            epochs,
            lr,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

        model.eval()
        current_logits = []
        current_targets = []
        with torch.no_grad():
            for x_eval, y_eval, mask_eval, lengths in eval_loader:
                logits = model(x_eval, lengths)
                real = mask_eval.bool()
                current_logits.append(logits[real])
                current_targets.append(y_eval[real])

        fold_logits.append(torch.cat(current_logits))
        fold_targets.append(torch.cat(current_targets))

        meta = {
            "feature_columns": FEATURE_COLUMNS,
            "test_match_ids": df.iloc[test_idx]["id_match"].unique().tolist(),
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "epochs": epochs,
            "lr": lr,
            "seed": seed + fold_idx,
            "fold_idx": fold_idx,
            "n_rows": len(df),
        }

        artifacts_to_save.append((model, scaler, fold_idx, meta))

    temperatures = fit_fold_temperatures(fold_logits, fold_targets)
    fold_probs_after = []

    for i, (_, _, _, meta_dict) in enumerate(artifacts_to_save):
        meta_dict["temperature"] = temperatures[i]
        fold_probs_after.append(torch.sigmoid(fold_logits[i] / temperatures[i]))

        logger.info(f"Fold {i} calibrated temperature: {temperatures[i]:.4f}")

    for i, (model_obj, scaler_obj, f_idx, meta_dict) in enumerate(artifacts_to_save):
        if i != f_idx or i != meta_dict["fold_idx"]:
            raise RuntimeError(
                f"Integrity violation: list position {i} holds artifact for fold{f_idx}"
                f"(meta claims fold {meta_dict.get('fold_idx')})."
            )
        save_fold_artifact(
            model_obj, scaler_obj, f_idx, out_dir=models_dir, meta=meta_dict
        )

    all_logits = torch.cat(fold_logits)
    all_targets = torch.cat(fold_targets)

    y_true = all_targets.cpu().numpy().astype(int)
    y_prob_before = torch.sigmoid(all_logits).cpu().numpy()
    y_prob_after = torch.cat(fold_probs_after).cpu().numpy()

    metrics_before = compute_metrics(y_true, y_prob_before)
    brier_before = brier_decomposition(y_true, y_prob_before)

    metrics_after = compute_metrics(y_true, y_prob_after)
    brier_after = brier_decomposition(y_true, y_prob_after)

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_reliability(
        y_true, y_prob_before, n_bins=10, save_path=reports_dir / plot_filename_before
    )
    plot_reliability(
        y_true, y_prob_after, n_bins=10, save_path=reports_dir / plot_filename_after
    )

    return {
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "temperatures": temperatures,
    }
