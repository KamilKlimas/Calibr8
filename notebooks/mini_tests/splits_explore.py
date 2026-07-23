import pandas as pd

from winprob.eval.splits import group_kfold_split

df = pd.read_parquet("data/dataset.parquet")

for i, (train_idx, test_idx) in enumerate(group_kfold_split(df, n_splits=6)):
    train_matches = set(df.iloc[train_idx]["id_match"])
    test_matches = set(df.iloc[test_idx]["id_match"])
    print(
        f"fold {i}: train={len(train_idx)} test={len(test_idx)} "
        f"| test_matches={sorted(test_matches)} "
        f"| overlap={train_matches & test_matches}"
    )
