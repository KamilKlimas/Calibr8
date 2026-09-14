from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.model import SequenceModel


def predict_round_curve(
    df_round: pd.DataFrame,
    model: SequenceModel,
    payload: dict[str, Any],
) -> np.ndarray:
    """Scores one round and returns its win-probability curve.

    Scaling is reapplied by hand as (x - mean) / scale, which reproduces
    StandardScaler.transform only while the scaler keeps its default with_mean and
    with_std. The logits are then divided by the artifact's temperature before the
    sigmoid; an artifact saved before calibration existed has no temperature and
    raises here, which is intended.
    """
    unique_rounds = df_round[["id_game", "id_round"]].drop_duplicates()
    if len(unique_rounds) != 1:
        raise ValueError(
            f"Invalid input (Fail-Loud): expected exactly 1 round, "
            f"got {len(unique_rounds)} unique (id_game, id_round) pairs."
        )

    meta = payload["meta"]

    df_round = df_round.sort_values("r_step_idx")

    artifact_features = meta["feature_columns"]
    if artifact_features != FEATURE_COLUMNS:
        raise ValueError(
            f"Feature mismatch (Fail-Loud)!\n"
            f"Artifact model expects: {artifact_features}\n"
            f"Current configuration (FEATURE_COLUMNS): {FEATURE_COLUMNS}"
        )

    x = df_round[artifact_features].astype(float).to_numpy()

    mean = np.array(payload["scaler_mean"])
    scale = np.array(payload["scaler_scale"])
    x_scaled = (x - mean) / scale

    df_len = len(df_round)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0)
    lengths_tensor = torch.tensor([df_len], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits = model(x_tensor, lengths_tensor) / meta["temperature"]
        probs = torch.sigmoid(logits)

    return probs[0].cpu().numpy().flatten()


def attach_curves(
    df: pd.DataFrame,
    fold_index: dict[int, tuple[SequenceModel, dict[str, Any]]],
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    """Scores a whole dataset, routing each round to the fold that held its match out.

    Requires a unique index. Probabilities are written back through a step-sorted
    selection, which picks up more rows than there are values if index labels
    repeat.
    """
    df = df.copy()
    df[prob_col] = np.nan

    for _, round_df in df.groupby(["id_game", "id_round"]):
        match_id = round_df["id_match"].iloc[0]
        model, payload = fold_index[match_id]
        round_curve_probs = predict_round_curve(round_df, model, payload)

        sorted_idx = round_df.sort_values("r_step_idx").index
        df.loc[sorted_idx, prob_col] = round_curve_probs

    if df[prob_col].isna().any():
        raise ValueError("Some rows are missing predicted probabilities.")

    return df


@dataclass(frozen=True)
class FoldPredictor:
    """`WinProbModel` over one saved fold artifact."""

    model: SequenceModel
    payload: dict[str, Any]

    def predict_round(self, round_df: pd.DataFrame) -> np.ndarray:
        return predict_round_curve(round_df, self.model, self.payload)
