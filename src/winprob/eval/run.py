import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from winprob.eval.baseline import fit_baseline, predict_baseline
from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.eval.plots import plot_reliability
from winprob.eval.splits import group_kfold_split


def evaluate_baseline(df, n_splits=6):
    all_true = []
    all_prob = []

    for train_idx, test_idx in group_kfold_split(df,n_splits):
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

def evaluate_model(df, n_splits=6):
    all_true = []
    all_prob = []
    df["objective_planted"] = df["objective_planted"].astype(int)

    for train_idx, test_idx in group_kfold_split(df,n_splits):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        X_train = train_df[[
            "r_sec",
            "players_alive_att",
            "players_alive_def",
            "eq_value_att",
            "eq_value_def",
            "pre_plant_time_left",
            "post_plant_time_left",
            "objective_planted"
        ]]

        Y_train = train_df["attackers_won"].astype(int)

        X_test = test_df[[
            "r_sec",
            "players_alive_att",
            "players_alive_def",
            "eq_value_att",
            "eq_value_def",
            "pre_plant_time_left",
            "post_plant_time_left",
            "objective_planted"
        ]]

        model = xgb.XGBClassifier()
        model.fit(X = X_train, y = Y_train)

        probs = model.predict_proba(X_test)[:,1]

        all_true.append(test_df["attackers_won"].astype(int))

        prob_series = pd.Series(probs, index=test_df.index, name="attackers_won")
        all_prob.append(prob_series)

    y_true = pd.concat(all_true)
    y_prob = pd.concat(all_prob)

    metrics = compute_metrics(y_true, y_prob)
    brier_decomp = brier_decomposition(y_true, y_prob)
    plot_reliability(y_true, y_prob, save_path="baseline_XGBoost_reliability.png")

    return metrics, brier_decomp, y_true, y_prob

def evaluate_model_calibrated(df, n_splits=6):
    all_true = []
    all_prob = []
    df["objective_planted"] = df["objective_planted"].astype(int)

    feature_cols = [
        "r_sec",
            "players_alive_att",
            "players_alive_def",
            "eq_value_att",
            "eq_value_def",
            "pre_plant_time_left",
            "post_plant_time_left",
            "objective_planted"
    ]

    for train_idx, test_idx in group_kfold_split(df,n_splits):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        calib_match = train_df["id_match"].unique()[0]
        calib_df = train_df[train_df["id_match"] == calib_match]
        model_df = train_df[train_df["id_match"] != calib_match]

        X_model = model_df[feature_cols]
        y_model = model_df["attackers_won"].astype(int)


        X_calib = calib_df[feature_cols]
        y_calib = calib_df["attackers_won"].astype(int)

        X_test = test_df[feature_cols]

        model = xgb.XGBClassifier()
        model.fit(X = X_model, y = y_model)

        raw_calib = model.predict_proba(X_calib)[:,1]

        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(raw_calib, y_calib)

        raw_test = model.predict_proba(X_test)[:,1]
        cal_test = calibrator.predict(raw_test)

        all_true.append(test_df["attackers_won"].astype(int))
        prob_series = pd.Series(cal_test, index=test_df.index, name="attackers_won")
        all_prob.append(prob_series)


    y_true = pd.concat(all_true)
    y_prob = pd.concat(all_prob)

    metrics = compute_metrics(y_true, y_prob)
    brier_decomp = brier_decomposition(y_true, y_prob)
    plot_reliability(y_true, y_prob, save_path="baseline_XGBoost_calibrated_reliability.png")  # noqa: E501

    return metrics, brier_decomp, y_true, y_prob






