"""Man-advantage baseline.

The number every model has to beat. It looks at one thing, how many players each
side has left, and returns the historical win rate for that situation. Nothing is
trained, there are no hyperparameters, and each snapshot is scored on its own with
no sequence. See docs/INTERNALS.md for what that costs it.
"""

import pandas as pd


def fit_baseline(df: pd.DataFrame) -> tuple[pd.Series, float]:
    """Builds a win-rate lookup table keyed by man advantage.

    Must be fitted on training rows only. Fitting on the full frame puts test
    outcomes into the table and makes the baseline look better than it is.

    Args:
        df: Snapshot rows; requires `players_alive_att`, `players_alive_def` and
            `attackers_won`.

    Returns:
        `(table, fallback)`. `table` is a Series indexed by advantage
        (`players_alive_att - players_alive_def`, so -5 through +5) holding the
        observed attacker win rate for each value. `fallback` is the overall base
        rate, for advantages the training rows never contained.
    """
    adv = df["players_alive_att"] - df["players_alive_def"]
    table = df.groupby(adv)["attackers_won"].mean()
    fallback = df["attackers_won"].mean()

    return table, fallback


def predict_baseline(
    df: pd.DataFrame,
    table: pd.Series,
    fallback: float,
) -> pd.Series:
    """Scores snapshots from a fitted advantage table.

    Args:
        df: Snapshot rows; requires `players_alive_att` and `players_alive_def`.
        table: First element returned by `fit_baseline`.
        fallback: Second element returned by `fit_baseline`. Used for advantages
            missing from `table`, which does happen: the rarest buckets hold only a
            few dozen rows and can land entirely in one fold.

    Returns:
        Predicted P(attackers win), one value per row, carrying `df`'s index so it
        still lines up with labels taken from the same frame.
    """
    adv = df["players_alive_att"] - df["players_alive_def"]

    probs = adv.map(table)
    probs = probs.fillna(fallback)

    return probs
