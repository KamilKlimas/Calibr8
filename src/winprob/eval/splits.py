from sklearn.model_selection import GroupKFold


def group_kfold_split(df, n_splits):
    groups = df["id_match"]

    splitter = GroupKFold(n_splits)

    for train_idx, test_idx in splitter.split(df, groups=groups):  # noqa: UP028
        assert len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])) == 0, (  # noqa: S101
            "lack of id_match values"
        )

        yield train_idx, test_idx
