"""Out-of-fold evaluation for the snapshot-level models.

Three runners with the same shape: split by `id_match`, fit on the training folds,
predict the held-out fold, then score everything once at the end. Every row is
predicted by a model that never saw it, so the concatenated predictions are a real
out-of-fold set and not a training-set score.

`evaluate_baseline` scores the man-advantage table, `evaluate_model` an untuned
XGBoost on the same eight features, and `evaluate_model_calibrated` that XGBoost
with isotonic calibration fitted on a match held out of training.
"""

from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from winprob.core.state import FEATURE_COLUMNS
from winprob.eval.baseline import fit_baseline, predict_baseline
from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.splits import group_kfold_split
from winprob.paths import REPORTS_DIR


def evaluate_baseline(
    df: pd.DataFrame,
    n_splits: int = 6,
) -> tuple[dict[str, float], pd.Series, pd.Series]:
    """Scores the man-advantage baseline out of fold.

    Args:
        df: Snapshot rows; requires what `fit_baseline` needs plus `id_match` for
            grouping.
        n_splits: Number of `GroupKFold` folds.

    Returns:
        `(metrics, y_true, y_prob)`. Both Series carry the original index of `df`,
        reordered by fold, and between them cover every row exactly once.
    """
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


def evaluate_model(
    df: pd.DataFrame,
    n_splits: int = 6,
    reports_dir: Path = REPORTS_DIR,
    plot_filename: str = "XGBoost_reliability.png",
) -> tuple[dict[str, float], dict[str, float], pd.Series, pd.Series]:
    """Scores an untuned XGBoost on the eight snapshot features, out of fold.

    Nothing is tuned on purpose. The question is what the features are worth, not
    what XGBoost is worth after a hyperparameter search.

    Both paths import the eight features from `winprob.core.state.FEATURE_COLUMNS`, so
    if that list changes, the model and the baseline will change in lockstep.

    Args:
        df: Snapshot rows. Mutated in place: `objective_planted` is cast from bool
            to int on the caller's own frame.
        n_splits: Number of `GroupKFold` folds.
        reports_dir: Directory to write the reliability plot. Created if missing.
        plot_filename: Name of the reliability plot. Allows varying file during ablation

    Returns:
        `(metrics, brier_decomp, y_true, y_prob)`, where `brier_decomp` is the
        output of `brier_decomposition`.

    Note:
        Writes `XGBoost_reliability.png` into `reports_dir`. Stale files from earlier
        runs are not cleaned up first.
    """
    all_true = []
    all_prob = []
    df["objective_planted"] = df["objective_planted"].astype(int)

    for train_idx, test_idx in group_kfold_split(df, n_splits):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        X_train = train_df[FEATURE_COLUMNS]

        Y_train = train_df["attackers_won"].astype(int)

        X_test = test_df[FEATURE_COLUMNS]

        model = xgb.XGBClassifier()
        model.fit(X=X_train, y=Y_train)

        probs = model.predict_proba(X_test)[:, 1]

        all_true.append(test_df["attackers_won"].astype(int))

        prob_series = pd.Series(probs, index=test_df.index, name="attackers_won")
        all_prob.append(prob_series)

    y_true = pd.concat(all_true)
    y_prob = pd.concat(all_prob)

    metrics = compute_metrics(y_true, y_prob)
    brier_decomp = brier_decomposition(y_true, y_prob)

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_path = reports_dir / plot_filename
    plot_reliability(y_true, y_prob, save_path=plot_path)

    return metrics, brier_decomp, y_true, y_prob


def evaluate_model_calibrated(
    df: pd.DataFrame,
    n_splits: int = 6,
    reports_dir: Path = REPORTS_DIR,
    plot_filename: str = "XGBoost_calibrated_reliability.png",
) -> tuple[dict[str, float], dict[str, float], pd.Series, pd.Series]:
    """Scores the same XGBoost with isotonic calibration, out of fold.

    Every training fold gives up one whole `id_match` to fit the calibrator, so the
    calibrator only ever sees predictions the model made on data it was not trained
    on. Fitting it on training data would measure memorisation rather than
    calibration. The match is whichever one the fold happens to list first, so its
    size varies with the series. See docs/INTERNALS.md.

    Args:
        df: Snapshot rows. Mutated in place, as in `evaluate_model`.
        n_splits: Number of `GroupKFold` folds.
        reports_dir: Directory to write the reliability plot into.
        plot_filename: Name of the reliability plot file.

    Returns:
        `(metrics, brier_decomp, y_true, y_prob)`, where `brier_decomp` is the
        output of `brier_decomposition`.

    Note:
        Writes `XGBoost_calibrated_reliability.png` into `reports_dir`. Stale files from
        earlier runs are not cleaned up first.
    """
    all_true = []
    all_prob = []
    df["objective_planted"] = df["objective_planted"].astype(int)

    for train_idx, test_idx in group_kfold_split(df, n_splits):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        calib_match = train_df["id_match"].unique()[0]
        calib_df = train_df[train_df["id_match"] == calib_match]
        model_df = train_df[train_df["id_match"] != calib_match]

        X_model = model_df[FEATURE_COLUMNS]
        y_model = model_df["attackers_won"].astype(int)

        X_calib = calib_df[FEATURE_COLUMNS]
        y_calib = calib_df["attackers_won"].astype(int)

        X_test = test_df[FEATURE_COLUMNS]

        model = xgb.XGBClassifier()
        model.fit(X=X_model, y=y_model)

        raw_calib = model.predict_proba(X_calib)[:, 1]

        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw_calib, y_calib)

        raw_test = model.predict_proba(X_test)[:, 1]
        cal_test = calibrator.predict(raw_test)

        all_true.append(test_df["attackers_won"].astype(int))
        prob_series = pd.Series(cal_test, index=test_df.index, name="attackers_won")
        all_prob.append(prob_series)

    y_true = pd.concat(all_true)
    y_prob = pd.concat(all_prob)

    metrics = compute_metrics(y_true, y_prob)
    brier_decomp = brier_decomposition(y_true, y_prob)

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_path = reports_dir / plot_filename

    plot_reliability(y_true, y_prob, save_path=plot_path)

    return metrics, brier_decomp, y_true, y_prob
