import pandas as pd

from winprob.eval.run import (
    evaluate_baseline,
    evaluate_model,
    evaluate_model_calibrated,
)

df = pd.read_parquet("data/dataset.parquet")
metrics, y_true, y_prob = evaluate_baseline(df)
# print(metrics)
# plot_reliability(y_true, y_prob, save_path="baseline_reliability.png")

metrics_model, brier_decomp, y_true_model, y_prob_model = evaluate_model(df)
# print(metrics_model)
# print(brier_decomp)

metrics_model_cal, brier_decomp_cal, y_true_model_cal, y_prob_model_cal = (
    evaluate_model_calibrated(df)
)
print(metrics_model_cal)
print(brier_decomp_cal)
print(y_true_model_cal.head())
print("baseline:   ", evaluate_baseline(df)[0])
print("XGBoost:    ", evaluate_model(df)[0])
print("kalibrowany:", evaluate_model_calibrated(df)[0])
