"""Per-fold model artifacts: saving, loading and indexing them by match.

One artifact per fold, holding the weights, the fold's scaler and enough metadata to
rebuild the model without guessing. The scaler is stored as two plain lists rather
than a pickled sklearn object, which is what lets `torch.load` run with
`weights_only=True` and keeps the file readable across sklearn versions.

`build_fold_index` maps every `id_match` to the artifact that held it out, which is
how inference guarantees a round is scored by a model that never trained on it.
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
}


def save_fold_artifact(
    model: SequenceModel,
    scaler: StandardScaler,
    fold_idx: int,
    out_dir: str | Path,
    meta: dict[str, Any],
) -> Path:
    """Writes one fold's weights, scaler and metadata to `fold_{fold_idx}.pt`.

    Args:
        model: The trained model for this fold.
        scaler: The scaler fitted on this fold's training rows.
        fold_idx: Fold number, used as the filename.
        out_dir: Directory for the file. Created if missing.
        meta: Free-form metadata. Consumers require specific keys and none of them
            are validated here: `load_fold_artifact` needs `feature_columns`,
            `hidden_size` and `num_layers`, and `build_fold_index` needs `n_rows`
            and `test_match_ids`. A missing key surfaces at load time, not now.

    Returns:
        The path written. An existing file with the same fold number is overwritten,
        and stale files from previous runs are not removed.
    """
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
    """Rebuilds a model from an artifact and returns it with the raw payload.

    The architecture comes from the metadata rather than from defaults, so a
    checkpoint trained with a different width still loads. A mismatch between the
    recorded architecture and the saved weights fails loudly inside
    `load_state_dict`.

    Args:
        path: Path to a `fold_*.pt` file.

    Returns:
        `(model, payload)`. The model is in `eval` mode. The payload is returned
        whole because inference also needs `scaler_mean` and `scaler_scale` from it.
    """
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
    """Maps every `id_match` to the artifact that held that match out.

    This is what makes inference out-of-fold: a round is always scored by the model
    whose training set excluded its match. Every artifact in the directory is loaded
    into memory.

    Two integrity checks, both fail-loud rather than best-effort:

    - the row count recorded in each artifact has to match `len(df)`, which catches
      models left over from before a dataset rebuild
    - no `id_match` may appear in two artifacts, which catches leftovers from a run
      with a different fold count

    Args:
        models_dir: Directory scanned for `fold_*.pt`.
        df: The dataset the artifacts are about to be used on. Only its row count is
            read, as a coarse fingerprint.

    Returns:
        `{id_match: (model, payload)}`. Folds share model objects, so several match
        ids can point at the same instance.

    Raises:
        ValueError: If an artifact was trained on a different number of rows, if a
            match id appears in more than one artifact, or if the directory holds no
            `fold_*.pt` files at all.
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
