from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def group_kfold_split(
    df: pd.DataFrame,
    n_splits: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    groups = df["id_match"]

    splitter = GroupKFold(n_splits)

    for train_idx, test_idx in splitter.split(df, groups=groups):
        leaked = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
        if leaked:
            raise ValueError(
                f"id_match values present in both train and test: {sorted(leaked)}"
            )

        yield train_idx, test_idx
