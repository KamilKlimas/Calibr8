"""Temperature scaling for the sequential model.

Accuracy and calibration are different properties: a model can rank rounds well and
still be systematically overconfident about them. Temperature scaling fixes the
second without touching the first, by dividing the logits by one learned scalar
before the sigmoid. Ranking is unchanged because dividing by a positive number is
monotone, so AUC stays put while log loss and Brier can improve.

`calibrate_sequence_model` runs the folds, pools the held-out logits, fits the
temperature and reports the before/after comparison.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch

from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.splits import group_kfold_split
from winprob.paths import DATA_DIR, REPORTS_DIR
from winprob.seq.train import prepare_fold, set_seed, train_model


def fit_temperature(
    logits: torch.Tensor,
    y_true: torch.Tensor,
    lr: float = 0.01,
    steps: int = 100,
) -> torch.Tensor:
    """Fits the single temperature that minimises log loss on the given logits.

    The optimised parameter is `log(T)`, not `T`, so the temperature stays positive
    without needing a constraint. `T > 1` means the model was overconfident: dividing
    the logits shrinks them toward zero and pulls probabilities back toward the base
    rate.

    Runs a fixed number of Adam steps with no convergence check, so `steps` has to be
    large enough for the optimiser to settle.

    Args:
        logits: Pre-sigmoid model outputs, any shape.
        y_true: Labels aligned with `logits`, 0.0 or 1.0.
        lr: Adam learning rate for the temperature.
        steps: Number of optimisation steps.

    Returns:
        A detached scalar tensor holding `T`.
    """
    logits = logits.detach().float()
    y_true = y_true.detach().float()

    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.Adam([log_temperature], lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for _ in range(steps):
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        loss = loss_fn(logits / temperature, y_true)
        loss.backward()
        optimizer.step()

    return torch.exp(log_temperature).detach()


def calibrate_sequence_model(
    df: pd.DataFrame,
    n_splits: int,
    epochs: int,
    lr: float,
    temp_lr: float = 0.01,
    temp_steps: int = 100,
    seed: int = 42,
    reports_dir: Path = REPORTS_DIR,
    plot_filename_before: str = "seq_reliability_before.png",
    plot_filename_after: str = "seq_reliability_after.png",
) -> dict[str, Any]:
    """Trains every fold, pools the held-out logits and fits one temperature on them.

    The temperature is fitted on the same pooled logits the after-calibration metrics
    are then computed from. With one parameter and roughly 100 000 points the
    optimism from that is negligible, but it is fitting and evaluating on the same
    data, and it is not what `eval/run.py` does for the XGBoost path, which holds out
    a whole match for its calibrator. See docs/open-questions.md, CA-A.

    Args:
        df: The whole snapshot dataset.
        n_splits: Number of `GroupKFold` folds, grouped by `id_match`.
        epochs: Passed through to `train_model`.
        lr: Adam learning rate for the model.
        temp_lr: Adam learning rate for the temperature.
        temp_steps: Optimisation steps for the temperature.
        seed: Base seed; fold `i` uses `seed + i`.
        reports_dir: Directory the two PNGs are written to; created if missing.
        plot_filename_before: Filename for the pre-calibration reliability diagram.
        plot_filename_after: Filename for the post-calibration one.

    Returns:
        A dict with `temperature`, `metrics_before` / `metrics_after`,
        `brier_before` / `brier_after`, and the pooled `y_true`, `y_prob_before` and
        `y_prob_after` arrays.

    Note:
        Writes the two reliability diagrams into `reports_dir`, which defaults to
        `REPORTS_DIR` from `winprob.paths`. Unlike `seq/run.py`, this saves no
        model artifacts, so the models it trains are discarded, meaning the
        temperature it reports describes a different training run than the one
        whose weights are on disk.
    """
    all_true = []
    all_prob = []
    all_logits = []

    for fold_idx, (train_idx, val_idx) in enumerate(group_kfold_split(df, n_splits)):
        set_seed(seed + fold_idx)
        train_loader, val_loader, scaler = prepare_fold(df, train_idx, val_idx)
        model, _ = train_model(train_loader, val_loader, epochs, lr)

        model.eval()
        with torch.no_grad():
            for x_val, y_val, mask, lengths in val_loader:
                logits = model(x_val, lengths)
                real = mask.bool()
                all_logits.append(logits[real])
                all_prob.append(torch.sigmoid(logits[real]))
                all_true.append(y_val[real])

    y_logits = torch.cat(all_logits)
    y_true = torch.cat(all_true).float()
    y_prob_before = torch.cat(all_prob)

    temperature = fit_temperature(y_logits, y_true, lr=temp_lr, steps=temp_steps)
    y_prob_after = torch.sigmoid(y_logits / temperature)

    y_true_np = y_true.cpu().numpy().astype(int)
    y_prob_before_np = y_prob_before.cpu().numpy()
    y_prob_after_np = y_prob_after.cpu().numpy()

    metrics_before = compute_metrics(y_true_np, y_prob_before_np)
    metrics_after = compute_metrics(y_true_np, y_prob_after_np)
    brier_before = brier_decomposition(y_true_np, y_prob_before_np)
    brier_after = brier_decomposition(y_true_np, y_prob_after_np)

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_path_before = reports_dir / plot_filename_before
    plot_path_after = reports_dir / plot_filename_after

    plot_reliability(
        y_true_np,
        y_prob_before_np,
        n_bins=10,
        save_path=plot_path_before,
    )

    plot_reliability(
        y_true_np,
        y_prob_after_np,
        n_bins=10,
        save_path=plot_path_after,
    )

    return {
        "temperature": temperature.item(),
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "y_true": y_true_np,
        "y_prob_before": y_prob_before_np,
        "y_prob_after": y_prob_after_np,
    }


def print_calibration_comparison(results: dict[str, Any]) -> None:
    """Prints the before/after table for one calibration run.

    Reading it: AUC should be unchanged to six decimal places, since temperature
    scaling is monotone and cannot reorder anything. Log loss and Brier should fall.
    In the decomposition, `reliability` should fall while `resolution` and
    `uncertainty` stay put, because the temperature moves calibration only.

    Args:
        results: Output of `calibrate_sequence_model`.
    """
    temperature = results["temperature"]
    metrics_before = results["metrics_before"]
    metrics_after = results["metrics_after"]
    brier_before = results["brier_before"]
    brier_after = results["brier_after"]

    print(f"T = {temperature:.6f}")
    print(
        "Before: "
        f"logloss={metrics_before['logloss']:.6f}, "
        f"brier={metrics_before['brier']:.6f}, "
        f"AUC={metrics_before['AUC']:.6f}"
    )
    print(
        "After:  "
        f"logloss={metrics_after['logloss']:.6f}, "
        f"brier={metrics_after['brier']:.6f}, "
        f"AUC={metrics_after['AUC']:.6f}"
    )
    print(
        "Brier decomposition before: "
        f"reliability={brier_before['reliability']:.6f}, "
        f"resolution={brier_before['resolution']:.6f}, "
        f"uncertainty={brier_before['uncertainty']:.6f}"
    )
    print(
        "Brier decomposition after:  "
        f"reliability={brier_after['reliability']:.6f}, "
        f"resolution={brier_after['resolution']:.6f}, "
        f"uncertainty={brier_after['uncertainty']:.6f}"
    )


def run_temperature_scaling_experiment(
    df: pd.DataFrame,
    n_splits: int,
    epochs: int,
    lr: float,
    temp_lr: float = 0.01,
    temp_steps: int = 100,
    seed: int = 42,
    reports_dir: Path = REPORTS_DIR,
    plot_filename_before: str = "seq_reliability_before.png",
    plot_filename_after: str = "seq_reliability_after.png",
) -> dict[str, Any]:
    """Runs the calibration and prints the comparison.

    Args:
        df: The whole snapshot dataset.
        n_splits: Number of `GroupKFold` folds.
        epochs: Passed through to `train_model`.
        lr: Adam learning rate for the model.
        temp_lr: Adam learning rate for the temperature.
        temp_steps: Optimisation steps for the temperature.
        seed: Forwarded to `calibrate_sequence_model`.
        reports_dir: Forwarded to `calibrate_sequence_model`.
        plot_filename_before: Forwarded to `calibrate_sequence_model`.
        plot_filename_after: Forwarded to `calibrate_sequence_model`.

    Returns:
        The dict from `calibrate_sequence_model`, unchanged.
    """
    results = calibrate_sequence_model(
        df,
        n_splits,
        epochs,
        lr,
        temp_lr=temp_lr,
        temp_steps=temp_steps,
        seed=seed,
        reports_dir=reports_dir,
        plot_filename_before=plot_filename_before,
        plot_filename_after=plot_filename_after,
    )
    print_calibration_comparison(results)
    return results


if __name__ == "__main__":
    dataset_path = DATA_DIR / "dataset.parquet"
    snaps = pd.read_parquet(dataset_path)
    run_temperature_scaling_experiment(snaps, n_splits=5, epochs=30, lr=1e-3)
