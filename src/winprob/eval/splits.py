"""Leakage-safe cross-validation splits.

Every split in the project goes through this module, so the rule that folds are
grouped by `id_match` is stated once instead of being repeated at each call site.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def group_kfold_split(
    df: pd.DataFrame,
    n_splits: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yields grouped train/test index pairs, one per fold.

    Grouping is on `id_match`, the series identifier. Not on `id_game`, and not on
    rounds. Every game of one series is played by the same ten players, so splitting
    any finer puts the same players on both sides of the split. See
    docs/DECISIONS.md, "match_id grouped by series".

    `GroupKFold` does not shuffle, so the folds are identical on every run.

    Args:
        df: Any frame with an `id_match` column. Rows are addressed positionally,
            so the index does not need resetting.
        n_splits: Number of folds. `GroupKFold` rejects a value larger than the
            number of distinct `id_match` values.

    Yields:
        `(train_idx, test_idx)`, positional index arrays into `df`.

    Raises:
        ValueError: If an `id_match` lands on both sides of a fold. `GroupKFold`
            makes that impossible today; the check exists so that swapping the
            splitter or the grouping column fails loudly instead of quietly
            leaking.
    """
    groups = df["id_match"]

    splitter = GroupKFold(n_splits)

    for train_idx, test_idx in splitter.split(df, groups=groups):
        leaked = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
        if leaked:
            raise ValueError(
                f"id_match values present in both train and test: {sorted(leaked)}"
            )

        yield train_idx, test_idx
