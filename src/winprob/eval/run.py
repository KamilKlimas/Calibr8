import pandas as pd

from winprob.eval.baseline import fit_baseline, predict_baseline
from winprob.eval.metrics import compute_metrics
from winprob.eval.splits import group_kfold_split


def evaluate_baseline(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> tuple[dict[str, float], pd.Series, pd.Series]:
    all_true = []
    all_prob = []

    for train_idx, test_idx in group_kfold_split(df, n_splits):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        table, fallback = fit_baseline(train_df)

        probs = predict_baseline(test_df, table, fallback)

        all_true.append(test_df["attackers_won"].astype(int))
        all_prob.append(probs)

    y_true = pd.concat(all_true)
    y_prob = pd.concat(all_prob)

    metrics = compute_metrics(y_true, y_prob)

    return metrics, y_true, y_prob
