"""Out-of-fold evaluation of the sequential model, and artifact production.

One pass over the folds does two jobs: it collects held-out predictions so the model
can be scored, and it writes one artifact per fold so `seq/inference.py` can rebuild
the same curves later. Running the module directly also scores the baseline on the
same split, which is the comparison the whole Phase 3 result rests on.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from winprob.core.state import FEATURE_COLUMNS
from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.run import evaluate_baseline
from winprob.eval.splits import group_kfold_split
from winprob.paths import DATA_DIR, LOGS_DIR, MODELS_DIR, REPORTS_DIR
from winprob.seq.artifacts import save_fold_artifact
from winprob.seq.train import prepare_fold, set_seed, train_model


def evaluate_sequence_model(
    df: pd.DataFrame,
    n_splits: int,
    epochs: int,
    lr: float,
    seed: int = 42,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    plot_filename: str = "seq_reliability_plot.png",
    hidden_size: int = 64,
    num_layers: int = 1,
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
        models_dir: Dir to save model artifacts. Defaults: winprob.paths.MODELS_DIR
        reports_dir: Dir to save eval reports/plots. Defaults: winprob.paths.REPORTS_DIR
        plot_filename: Name of the reliability plot. Allows varying file during ablation
        hidden_size: Width of the LSTM hidden state, passed through to `train_model`.
        num_layers: Depth of the LSTM, passed through to `train_model`.

    Returns:
        `(metrics, brier_decomp, y_true, y_prob)` over the pooled out-of-fold rows,
        with padding already removed by the batch mask.

    Note:
        Writes one `fold_{i}.pt` per fold into `models_dir` and the reliability plot
        into `reports_dir` using `plot_filename`. Stale artifacts from earlier runs
        are not cleaned up first.
    """
    all_true = []
    all_prob = []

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
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "epochs": epochs,
            "lr": lr,
            "seed": seed + fold_idx,
            "fold_idx": fold_idx,
            "n_rows": len(df),
        }

        save_fold_artifact(model, scaler, fold_idx, out_dir=models_dir, meta=meta)

    y_true = torch.cat(all_true).cpu().numpy().astype(int)
    y_prob = torch.cat(all_prob).cpu().numpy()

    metrics = compute_metrics(y_true, y_prob)
    brier_decomp = brier_decomposition(y_true, y_prob)

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_path = reports_dir / plot_filename
    plot_reliability(y_true, y_prob, n_bins=10, save_path=plot_path)

    return metrics, brier_decomp, y_true, y_prob


if __name__ == "__main__":
    log_path = LOGS_DIR / "seq_evaluation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    parser = argparse.ArgumentParser(
        description="Evaluate the seq model and baseline on the same out-of-fold split."
    )
    parser.add_argument(
        "--data_dir",
        default=DATA_DIR,
        help="Directory containing the dataset.",
        type=Path,
    )
    parser.add_argument(
        "--dataset_parquet",
        default="dataset.parquet",
        help="Name of the dataset parquet file in data_dir.",
    )
    parser.add_argument(
        "--models_dir",
        default=MODELS_DIR,
        help="Directory to save model artifacts.",
        type=Path,
    )
    parser.add_argument(
        "--reports_dir",
        default=REPORTS_DIR,
        help="Directory to save evaluation reports.",
        type=Path,
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of epochs to train each fold."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate for Adam optimizer."
    )
    parser.add_argument(
        "--n_splits", type=int, default=5, help="Number of GroupKFold splits."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Base random seed for reproducibility."
    )
    parser.add_argument(
        "--plot_filename",
        default="seq_reliability_plot.png",
        help="Filename for the reliability plot.",
    )
    parser.add_argument(
        "--hidden_size", type=int, default=64, help="Width of the LSTM hidden state."
    )
    parser.add_argument("--num_layers", type=int, default=1, help="Depth of the LSTM.")

    args = parser.parse_args()
    dataset_path = args.data_dir / args.dataset_parquet
    snaps = pd.read_parquet(dataset_path)

    model_eval = evaluate_sequence_model(
        snaps,
        n_splits=args.n_splits,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        plot_filename=args.plot_filename,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )
    model_metrics, model_brier_decomp, model_y_true, model_y_prob = model_eval

    logging.info("LSTM Model Metrics: %s", model_metrics)
    baseline_eval = evaluate_baseline(snaps, n_splits=args.n_splits)
    baseline_metrics = baseline_eval[0]
    logging.info("Baseline Model Metrics: %s", baseline_metrics)
