import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_metrics(y_true: npt.ArrayLike, y_prob: npt.ArrayLike) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if len(y_true) != len(y_prob):
        raise ValueError(
            f"Length mismatch: y_true {len(y_true)} elems, y_prob {len(y_prob)} elems"
        )

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("y_true must contain exactly the values {0, 1}.")

    prob_min, prob_max = y_prob.min(), y_prob.max()
    if prob_min < 0 or prob_max > 1:
        raise ValueError(
            f"y_prob must be in [0, 1], got min {prob_min} and max {prob_max}."
        )

    logloss_value = log_loss(y_true, y_prob)
    brier_value = brier_score_loss(y_true, y_prob)
    AUC_value = roc_auc_score(y_true, y_prob)

    return {
        "logloss": float(logloss_value),
        "brier": float(brier_value),
        "AUC": float(AUC_value),
    }


def brier_decomposition(
    y_true: npt.ArrayLike,
    y_prob: npt.ArrayLike,
    n_bins: int = 10,
) -> dict[str, float]:
    """Murphy decomposition: brier = reliability - resolution + uncertainty.

    Note the minus sign: better resolution lowers the score. Uncertainty depends on
    the labels alone, so it is identical for every model on the same data.

    brier_reconstructed will not exactly match the real Brier score, because the
    decomposition is computed over bins and the score is not. That gap is binning
    error, and it grows when predictions cluster together.
    """
    d = pd.DataFrame({"true": np.asarray(y_true), "prob": np.asarray(y_prob)})

    d["bin"] = pd.cut(d["prob"], bins=n_bins)

    g = d.groupby("bin", observed=True)
    n_k = g.size()
    p_k = g["prob"].mean()
    o_k = g["true"].mean()

    o_bar = d["true"].mean()
    N = len(d)

    reliability = (n_k * (p_k - o_k) ** 2).sum() / N
    resolution = (n_k * (o_k - o_bar) ** 2).sum() / N
    uncertainty = o_bar * (1 - o_bar)

    return {
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "brier_reconstructed": float(reliability - resolution + uncertainty),
    }
