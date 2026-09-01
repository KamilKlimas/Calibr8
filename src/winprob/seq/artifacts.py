"""Saving, loading and indexing one model artifact per fold.

The scaler is stored as two plain lists rather than a pickled sklearn object.
That is what lets torch.load run with weights_only=True, and it keeps the file
readable after sklearn changes version.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.model import SequenceModel

REQUIRED_META_KEYS = {
    "feature_columns",
    "hidden_size",
    "num_layers",
    "n_rows",
    "test_match_ids",
    "temperature",
}


def save_fold_artifact(
    model: SequenceModel,
    scaler: StandardScaler,
    fold_idx: int,
    out_dir: str | Path,
    meta: dict[str, Any],
) -> Path:
    weights = model.state_dict()

    check_is_fitted(scaler)

    missing_keys = REQUIRED_META_KEYS - meta.keys()
    if missing_keys:
        raise ValueError(
            f"Missing required meta keys bef saving artifact: {sorted(missing_keys)}"
        )

    # just for lines below, to avoid mypy complaining about Optional[ndarray]
    if scaler.mean_ is None or scaler.scale_ is None:
        raise ValueError("The scaler is not fitted. Fit it before saving the artifact.")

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
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)

    return path


def load_fold_artifact(path: str | Path) -> tuple[SequenceModel, dict[str, Any]]:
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


def build_fold_index(
    models_dir: str | Path,
    df: pd.DataFrame,
) -> dict[int, tuple[SequenceModel, dict[str, Any]]]:
    """Maps every id_match to the artifact whose training set excluded it.

    This is the mechanism that makes inference out-of-fold. Without it a round could
    be scored by a model that trained on its own match, and nothing downstream would
    notice.
    """
    index = {}
    models_path = Path(models_dir)
    expected_rows = len(df)
    sorted_models = sorted(
        models_path.glob("fold_*.pt"), key=lambda p: int(p.stem.split("_")[1])
    )
    for path in sorted_models:
        model, payload = load_fold_artifact(path)
        meta = payload["meta"]

        if meta["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError(
                f"Feature columns mismatch (Fail-Loud)!\n"
                f"Artifact {path.name} has {meta['feature_columns']}, "
                f"but current dataset has {FEATURE_COLUMNS}. "
                f"Models are outdated or dataset changed"
            )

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

    df_match_ids = set(df["id_match"].unique())
    index_match_ids = set(index.keys())

    missing_in_index = df_match_ids - index_match_ids
    if missing_in_index:
        extra_in_index = index_match_ids - df_match_ids
        error_msg = (
            f"Integrity violation: matches {sorted(missing_in_index)} "
            f"are in the dataset but not covered by any artifact in '{models_dir}'."
        )
        if extra_in_index:
            error_msg += f" The directory covers {sorted(extra_in_index)} instead."
        raise ValueError(error_msg)

    return index
