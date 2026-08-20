"""Scoring rounds with saved artifacts.

Turns trained folds back into win-probability curves. `predict_round_curve` handles
one round, `attach_curves` walks a whole dataset and routes every round to the fold
that held its match out, so the curves attribution is built on are out-of-fold
throughout.

Scaling is reapplied here by hand from the numbers stored in the artifact, rather
than by an unpickled sklearn object.
"""

from typing import Any

import numpy as np
import pandas as pd
import torch

from winprob.seq.dataset import FEATURE_COLUMNS
from winprob.seq.model import SequenceModel


def predict_round_curve(
    df_round: pd.DataFrame,
    model: SequenceModel,
    payload: dict[str, Any],
) -> np.ndarray:
    """Scores one round and returns its win-probability curve.

    Rows are sorted by `r_step_idx` before scoring, so the returned array is in
    chronological order regardless of how the frame arrived.

    Two fail-loud checks guard the things that would otherwise go wrong quietly: the
    frame has to describe exactly one round, and the artifact's recorded feature list
    has to match `FEATURE_COLUMNS` exactly, order included. A reordered list would
    still pass a set comparison and would feed the LSTM its columns shuffled.

    Scaling reproduces `StandardScaler.transform` as `(x - mean) / scale` from the
    numbers in the payload. That is only equivalent while the scaler is built with
    its default `with_mean` and `with_std`.

    Args:
        df_round: Snapshot rows for a single round; requires `id_game`, `id_round`,
            `r_step_idx` and every column the artifact lists.
        model: A model from `load_fold_artifact`, already in `eval` mode.
        payload: The matching payload, read for `meta["feature_columns"]`,
            `scaler_mean` and `scaler_scale`.

    Returns:
        `(T,)` probabilities that the attackers win, one per step, in step order.

    Raises:
        ValueError: If the frame covers zero or several rounds, or if the artifact's
            feature list differs from `FEATURE_COLUMNS`.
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

    T = len(df_round)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0)
    lengths_tensor = torch.tensor([T], dtype=torch.long)

    with torch.no_grad():
        logits = model(x_tensor, lengths_tensor)
        probs = torch.sigmoid(logits)

    return probs[0].cpu().numpy().flatten()


def attach_curves(
    df: pd.DataFrame,
    fold_index: dict[int, tuple[SequenceModel, dict[str, Any]]],
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    """Adds a win-probability column to every snapshot, round by round.

    Each round is routed through `fold_index` by its `id_match`, so it is scored by
    the fold that held that match out. The curve comes back in step order and is
    written through a step-sorted index, which is what lines each probability up with
    its own row even when the frame is not sorted.

    Args:
        df: Snapshot rows; requires `id_game`, `id_round`, `id_match` and
            `r_step_idx`, and a unique index.
        fold_index: Output of `build_fold_index`. A match missing from it raises a
            bare `KeyError` rather than a described failure.
        prob_col: Name of the column to write.

    Returns:
        A copy of `df` with `prob_col` added. Row order is unchanged.

    Raises:
        ValueError: If any row ended up without a probability, which means a round
            produced fewer values than it had steps.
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
