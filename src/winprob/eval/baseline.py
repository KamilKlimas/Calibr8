from dataclasses import dataclass

import numpy as np
import pandas as pd


def fit_baseline(df: pd.DataFrame) -> tuple[pd.Series, float]:
    adv = df["players_alive_att"] - df["players_alive_def"]
    table = df.groupby(adv)["attackers_won"].mean()
    fallback = df["attackers_won"].mean()

    return table, fallback


def predict_baseline(
    df: pd.DataFrame,
    table: pd.Series,
    fallback: float,
) -> pd.Series:
    adv = df["players_alive_att"] - df["players_alive_def"]

    probs = adv.map(table)
    probs = probs.fillna(fallback)

    return probs


@dataclass(frozen=True)
class BaselineModel:
    """`WinProbModel` over the man-advantage lookup table."""

    table: pd.Series
    fallback: float

    def predict_round(self, round_df: pd.DataFrame) -> np.ndarray:
        ordered = round_df.sort_values("r_step_idx")
        return predict_baseline(ordered, self.table, self.fallback).to_numpy()
