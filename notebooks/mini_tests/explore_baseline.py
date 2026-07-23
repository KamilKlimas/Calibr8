import pandas as pd

from winprob.eval.baseline import fit_baseline, predict_baseline

df = pd.read_parquet("data/dataset.parquet")

table, fallback = fit_baseline(df)
print(table)
print("fallback:", fallback)

probs = predict_baseline(df, table, fallback)
print(probs.head())
print(probs.min(), probs.max())

