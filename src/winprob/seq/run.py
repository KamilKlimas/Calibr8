"""Out-of-fold evaluation of the sequential model, and artifact production.

One pass over the folds does two jobs: it collects held-out predictions so the model
can be scored, and it writes one artifact per fold so `seq/inference.py` can rebuild
the same curves later. Running the module directly also scores the baseline on the
same split, which is the comparison the whole Phase 3 result rests on.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.run import evaluate_baseline
from winprob.eval.splits import group_kfold_split
from winprob.seq.artifacts import save_fold_artifact
from winprob.seq.dataset import FEATURE_COLUMNS
from winprob.seq.train import prepare_fold, set_seed, train_model


def evaluate_sequence_model(
    df: pd.DataFrame,
    n_splits: int,
    epochs: int,
    lr: float,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Trains one model per fold, scores the held-out rows, and saves the artifacts.

    Each fold is seeded with `seed + fold_idx`, so folds differ from one another but
    the whole run repeats exactly.

    Note that the held-out fold is passed to `train_model` as its evaluation loader,
    so the per-epoch loss printed during training is measured on the same rows the
    final metrics use. Nothing in the code selects on it, but see
    docs/open-questions.md, TR-A.

    Predictions are pooled across folds and scored once, so every row is scored by a
    model that never trained on it.

    Args:
        df: The whole snapshot dataset.
        n_splits: Number of `GroupKFold` folds, grouped by `id_match`.
        epochs: Passed through to `train_model`.
        lr: Adam learning rate, passed through to `train_model`.
        seed: Base seed; fold `i` uses `seed + i`.

    Returns:
        `(metrics, brier_decomp, y_true, y_prob)` over the pooled out-of-fold rows,
        with padding already removed by the batch mask.

    Note:
        Writes `models/fold_{i}.pt` for every fold and
        `seq_reliability_plot.png` into the working directory. Stale artifacts from
        earlier runs are not cleaned up first.
    """
    all_true = []
    all_prob = []

    for fold_idx, (train_idx, test_idx) in enumerate(group_kfold_split(df, n_splits)):
        set_seed(seed + fold_idx)
        train_loader, eval_loader, scaler = prepare_fold(df, train_idx, test_idx)
        model = train_model(train_loader, eval_loader, epochs, lr)

        model.eval()
        with torch.no_grad():
            for x_eval, y_eval, mask_eval, lengths in eval_loader:
                logits = model(x_eval, lengths)
                probs = torch.sigmoid(logits)
                real = mask_eval.bool()
                all_prob.append(probs[real])
                all_true.append(y_eval[real])

        meta = {
            "feature_columns": FEATURE_COLUMNS,
            "test_match_ids": df.iloc[test_idx]["id_match"].unique().tolist(),
            "hidden_size": 64,
            "num_layers": 1,
            "epochs": epochs,
            "lr": lr,
            "seed": seed + fold_idx,
            "fold_idx": fold_idx,
            "n_rows": len(df),
        }

        save_fold_artifact(model, scaler, fold_idx, out_dir="models", meta=meta)

    y_true = torch.cat(all_true).cpu().numpy().astype(int)
    y_prob = torch.cat(all_prob).cpu().numpy()

    metrics = compute_metrics(y_true, y_prob)
    brier_decomp = brier_decomposition(y_true, y_prob)
    plot_reliability(y_true, y_prob, n_bins=10, save_path="seq_reliability_plot.png")

    return metrics, brier_decomp, y_true, y_prob


if __name__ == "__main__":
    snaps = pd.read_parquet(
        Path(r"C:\Users\kamil\Desktop\WakacjeProjekt\data\dataset.parquet")
    )

    model_eval = evaluate_sequence_model(snaps, n_splits=5, epochs=30, lr=1e-3)
    model_metrics, model_brier_decomp, model_y_true, model_y_prob = model_eval
    print("LSTM Model Metrics:", model_metrics)

    baseline_eval = evaluate_baseline(snaps, n_splits=5)
    baseline_metrics = baseline_eval[0]
    print("Baseline Model Metrics:", baseline_metrics)
