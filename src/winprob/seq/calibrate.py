from pathlib import Path

import pandas as pd
import torch

from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.splits import group_kfold_split
from winprob.seq.train import prepare_fold, set_seed, train_model


def fit_temperature(logits, y_true, lr=0.01, steps=100):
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
    df, n_splits, epochs, lr, temp_lr=0.01, temp_steps=100, seed=42
):
    all_true = []
    all_prob = []
    all_logits = []

    for fold_idx, (train_idx, val_idx) in enumerate(group_kfold_split(df, n_splits)):
        set_seed(seed + fold_idx)
        train_loader, val_loader, scaler = prepare_fold(df, train_idx, val_idx)
        model = train_model(train_loader, val_loader, epochs, lr)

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

    plot_reliability(
        y_true_np,
        y_prob_before_np,
        n_bins=10,
        save_path="seq_reliability_before.png",
    )
    plot_reliability(
        y_true_np,
        y_prob_after_np,
        n_bins=10,
        save_path="seq_reliability_after.png",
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


def print_calibration_comparison(results):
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
    df,
    n_splits,
    epochs,
    lr,
    temp_lr=0.01,
    temp_steps=100,
):
    results = calibrate_sequence_model(
        df,
        n_splits,
        epochs,
        lr,
        temp_lr=temp_lr,
        temp_steps=temp_steps,
    )
    print_calibration_comparison(results)
    return results


if __name__ == "__main__":
    snaps = pd.read_parquet(
        Path(r"C:\Users\kamil\Desktop\WakacjeProjekt\data\dataset.parquet")
    )
    run_temperature_scaling_experiment(snaps, n_splits=5, epochs=30, lr=1e-3)
