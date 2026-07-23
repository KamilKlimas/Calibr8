import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_metrics(y_true, y_prob):
    # y_true are 0/1 table of true
    # y_prob are predicted probabilities of 1
    logloss_value = log_loss(y_true, y_prob)
    brier_value = brier_score_loss(y_true, y_prob)
    AUC_value = roc_auc_score(y_true, y_prob)

    return {"logloss": logloss_value, "brier": brier_value, "AUC": AUC_value}


def brier_decomposition(y_true, y_prob, n_bins=10):
    d = pd.DataFrame({"true": list(y_true), "prob": list(y_prob)})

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
        "reliability": reliability.tolist(),
        "resolution": resolution.tolist(),
        "uncertainty": uncertainty.tolist(),
        "brier_reconstructed": (reliability - resolution + uncertainty).tolist(),
    }
