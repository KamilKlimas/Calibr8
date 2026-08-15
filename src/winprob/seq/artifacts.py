from pathlib import Path

import numpy as np
import torch

from winprob.seq.dataset import FEATURE_COLUMNS
from winprob.seq.model import SequenceModel


def save_fold_artifact(model, scaler, fold_idx, out_dir, meta):
    weights = model.state_dict()

    scaler_mean = scaler.mean_.tolist()
    scaler_scale = scaler.scale_.tolist()

    payload = {
        "weights": weights,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "meta": meta,
    }

    out_dir = Path(out_dir)

    path = out_dir / f"fold_{fold_idx}.pt"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)

    return path


def load_fold_artifact(path):
    payload = torch.load(path, weights_only=True)

    weights = payload["weights"]
    meta = payload["meta"]

    model = SequenceModel(
        input_size=len(meta["feature_columns"]),
        hidden_size=meta["hidden_size"],
        num_layers=meta["num_layers"],
    )

    model.load_state_dict(weights)

    model.eval()

    return model, payload


def build_fold_index(models_dir, df):
    index = {}
    models_path = Path(models_dir)
    expected_rows = len(df)
    for path in models_path.glob("fold_*.pt"):
        model, payload = load_fold_artifact(path)
        meta = payload["meta"]

        if meta["n_rows"] != expected_rows:
            raise ValueError(
                f"Dataset footprint mismatch (Fail-Loud)!\n"
                f"Artifact {path.name} was trained on {meta['n_rows']} rows, "
                f"but current dataset has {expected_rows} rows. "
                f"Models are outdated or dataset changed!"
            )

        test_match_ids = meta["test_match_ids"]

        for match_id in test_match_ids:
            if match_id in index:
                raise ValueError(
                    f"Integrity violation (Fail-Loud): match ID {match_id} "
                    f"appears in multiple artifacts (detected in {path.name}). "
                    f"The models directory likely contains leftovers from previous runs"
                )

            index[match_id] = (model, payload)

    if not index:
        raise ValueError(
            f"No models found. Directory '{models_dir}' "
            f"is empty or does not contain any 'fold_*.pt' files."
        )

    return index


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
