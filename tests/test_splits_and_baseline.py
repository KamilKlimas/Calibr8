import numpy as np
import pandas as pd
import pytest

from winprob.eval.baseline import fit_baseline, predict_baseline
from winprob.eval.splits import group_kfold_split


def make_frame(n_matches=6, rows_per_match=5):
    records = []
    for match in range(1, n_matches + 1):
        for row in range(rows_per_match):
            records.append(
                {
                    "id_match": match,
                    "players_alive_att": 5 - (row % 3),
                    "players_alive_def": 5 - ((row + 1) % 3),
                    "attackers_won": (match + row) % 2 == 0,
                }
            )
    return pd.DataFrame(records)


def test_no_match_appears_on_both_sides_of_a_fold():
    df = make_frame()

    for train_idx, test_idx in group_kfold_split(df, n_splits=3):
        train_matches = set(df.iloc[train_idx]["id_match"])
        test_matches = set(df.iloc[test_idx]["id_match"])
        assert not (train_matches & test_matches)


def test_every_row_is_tested_exactly_once():
    df = make_frame()

    tested = np.concatenate([test for _, test in group_kfold_split(df, n_splits=3)])

    assert sorted(tested) == list(range(len(df)))


def test_train_and_test_together_cover_the_frame():
    df = make_frame()

    for train_idx, test_idx in group_kfold_split(df, n_splits=3):
        assert len(train_idx) + len(test_idx) == len(df)
        assert not set(train_idx) & set(test_idx)


def test_splits_are_identical_across_runs():
    df = make_frame()

    first = [(a.tolist(), b.tolist()) for a, b in group_kfold_split(df, n_splits=3)]
    second = [(a.tolist(), b.tolist()) for a, b in group_kfold_split(df, n_splits=3)]

    assert first == second


def test_more_folds_than_matches_is_rejected():
    df = make_frame(n_matches=3)

    with pytest.raises(ValueError):
        list(group_kfold_split(df, n_splits=5))


def test_a_non_positional_index_does_not_break_the_split():
    df = make_frame()
    df.index = df.index + 1000

    for train_idx, test_idx in group_kfold_split(df, n_splits=3):
        train_matches = set(df.iloc[train_idx]["id_match"])
        test_matches = set(df.iloc[test_idx]["id_match"])
        assert not (train_matches & test_matches)


def test_table_holds_the_observed_win_rate_per_advantage():
    df = pd.DataFrame(
        {
            "players_alive_att": [5, 5, 3, 3],
            "players_alive_def": [3, 3, 5, 5],
            "attackers_won": [True, True, False, True],
        }
    )

    table, fallback = fit_baseline(df)

    assert table.loc[2] == pytest.approx(1.0)
    assert table.loc[-2] == pytest.approx(0.5)
    assert fallback == pytest.approx(0.75)


def test_predictions_stay_in_the_unit_interval():
    df = make_frame()
    table, fallback = fit_baseline(df)

    probs = predict_baseline(df, table, fallback)

    assert ((probs >= 0) & (probs <= 1)).all()


def test_predictions_keep_the_callers_index():
    df = make_frame()
    df.index = df.index + 500
    table, fallback = fit_baseline(df)

    probs = predict_baseline(df, table, fallback)

    assert probs.index.equals(df.index)
    assert len(probs) == len(df)


def test_unseen_advantage_falls_back_to_the_base_rate():
    train = pd.DataFrame(
        {
            "players_alive_att": [5, 4],
            "players_alive_def": [5, 4],
            "attackers_won": [True, False],
        }
    )
    table, fallback = fit_baseline(train)

    unseen = pd.DataFrame({"players_alive_att": [5], "players_alive_def": [0]})
    probs = predict_baseline(unseen, table, fallback)

    assert probs.iloc[0] == pytest.approx(fallback)


def test_baseline_is_calibrated_on_its_own_training_data():
    df = make_frame()
    table, fallback = fit_baseline(df)

    probs = predict_baseline(df, table, fallback)

    assert probs.mean() == pytest.approx(df["attackers_won"].mean())
