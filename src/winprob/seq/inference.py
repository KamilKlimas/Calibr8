import numpy as np
import torch

from winprob.seq.dataset import FEATURE_COLUMNS


def predict_round_curve(df_round, model, payload):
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


def attach_curves(df, fold_index, prob_col="win_prob"):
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
