"""Scoring for probabilistic predictions.

Two levels. `compute_metrics` gives the headline numbers; `brier_decomposition`
splits the Brier score into the parts that say *why* a model scores the way it does.
Everything here is model-agnostic and takes plain arrays, so the baseline and the
sequential model are scored by exactly the same code.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_metrics(y_true: npt.ArrayLike, y_prob: npt.ArrayLike) -> dict[str, float]:
    """Scores a set of probabilistic predictions.

    Args:
        y_true: Labels, 0 or 1. Both classes have to be present.
        y_prob: Predicted probability of class 1, in [0, 1], aligned positionally
            with `y_true`.

    Returns:
        `logloss` and `brier`, where lower is better, and `AUC`, where higher is
        better. AUC only measures ranking, so it can look good on a model that is
        badly calibrated. Judge calibration by the first two.
    """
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
    """Splits the Brier score into reliability, resolution and uncertainty.

    Murphy's decomposition, `BS = reliability - resolution + uncertainty`. Bins are
    equal width across the *observed* range of `y_prob`, not across [0, 1], and
    empty bins are dropped. Read docs/INTERNALS.md before comparing these numbers
    between models.

    Args:
        y_true: Labels, 0 or 1.
        y_prob: Predicted probability of class 1. Read positionally rather than by
            index, so Series carrying unrelated or duplicated indexes are safe.
        n_bins: Number of equal-width bins.

    Returns:
        `reliability` (calibration error, lower is better), `resolution` (spread of
        bin outcomes around the base rate, higher is better), `uncertainty` (fixed
        by label balance, no model affects it) and `brier_reconstructed`. The last
        one is approximate; its gap from the true Brier score is what the binning
        costs.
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
