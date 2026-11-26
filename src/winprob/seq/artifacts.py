import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from winprob.core.state import FEATURE_COLUMNS
from winprob.errors import ArtifactError
from winprob.seq.model import SequenceModel

REQUIRED_META_KEYS = {
    "feature_columns",
    "hidden_size",
    "num_layers",
    "n_rows",
    "test_match_ids",
    "temperature",
}

FoldArtifact = tuple[SequenceModel, dict[str, Any]]

ARTIFACT_ID_LENGTH = 16
HASH_CHUNK_BYTES = 1024**2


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


def load_fold_artifact(path: str | Path) -> FoldArtifact:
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


def fold_number(path: Path) -> int:
    return int(path.stem.split("_")[1])


def sorted_fold_artifacts(models_dir: str | Path) -> list[Path]:
    return sorted(Path(models_dir).glob("fold_*.pt"), key=fold_number)


def compute_artifact_id(
    models_dir: str | Path,
    snapshots_path: str | Path,
    events_path: str | Path,
) -> str:
    """Names the folds and data that scored a report, so a stale one is detectable."""
    folds = sorted_fold_artifacts(models_dir)
    if not folds:
        raise ArtifactError(f"No fold_*.pt files in '{models_dir}'.")
    digest = hashlib.sha256()
    for path in [*folds, Path(snapshots_path), Path(events_path)]:
        with path.open("rb") as file:
            framed_size = os.fstat(file.fileno()).st_size
            digest.update(path.name.encode("utf-8") + b"\0")
            digest.update(framed_size.to_bytes(8, "big"))
            bytes_read = 0
            while chunk := file.read(HASH_CHUNK_BYTES):
                digest.update(chunk)
                bytes_read += len(chunk)
        if bytes_read != framed_size:
            raise ArtifactError(
                f"File '{path.name}' changed while hashing: "
                f"framed {framed_size} bytes, read {bytes_read}."
            )
    return digest.hexdigest()[:ARTIFACT_ID_LENGTH]


def load_fold_artifacts(models_dir: str | Path) -> dict[int, FoldArtifact]:
    """Every artifact under the number in its file name, not its position."""
    artifacts = {}
    for path in sorted_fold_artifacts(models_dir):
        model, payload = load_fold_artifact(path)
        meta = payload["meta"]

        if meta["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError(
                f"Feature columns mismatch (Fail-Loud)!\n"
                f"Artifact {path.name} has {meta['feature_columns']}, "
                f"but current dataset has {FEATURE_COLUMNS}. "
                f"Models are outdated or dataset changed"
            )

        artifacts[fold_number(path)] = (model, payload)

    if not artifacts:
        raise ValueError(
            f"No models found. Directory '{models_dir}' "
            f"is empty or does not contain any 'fold_*.pt' files."
        )

    return artifacts


def holdout_folds(
    artifacts: dict[int, FoldArtifact],
    df: pd.DataFrame,
) -> dict[int, int]:
    """Maps each `id_match` to the number of the fold that never trained on it."""
    fold_by_match = {}
    expected_rows = len(df)
    for fold, (_, payload) in artifacts.items():
        meta = payload["meta"]

        if meta["n_rows"] != expected_rows:
            raise ValueError(
                f"Dataset footprint mismatch (Fail-Loud)!\n"
                f"Artifact fold_{fold}.pt was trained on {meta['n_rows']} rows, "
                f"but current dataset has {expected_rows} rows. "
                f"Models are outdated or dataset changed!"
            )

        for match_id in meta["test_match_ids"]:
            if match_id in fold_by_match:
                raise ValueError(
                    f"Integrity violation (Fail-Loud): match ID {match_id} "
                    f"appears in multiple artifacts (detected in fold_{fold}.pt). "
                    f"The models directory likely contains leftovers from previous runs"
                )

            fold_by_match[match_id] = fold

    df_match_ids = {int(match_id) for match_id in df["id_match"].unique()}
    covered_match_ids = set(fold_by_match)

    missing = df_match_ids - covered_match_ids
    if missing:
        extra = covered_match_ids - df_match_ids
        error_msg = (
            f"Integrity violation: matches {sorted(missing)} "
            f"are in the dataset but not covered by any fold artifact."
        )
        if extra:
            error_msg += f" The artifacts cover {sorted(extra)} instead."
        raise ValueError(error_msg)

    return fold_by_match


def build_fold_index(
    models_dir: str | Path,
    df: pd.DataFrame,
) -> dict[int, FoldArtifact]:
    """Maps each `id_match` to the fold artifact that never trained on it."""
    artifacts = load_fold_artifacts(models_dir)
    return {
        match_id: artifacts[fold]
        for match_id, fold in holdout_folds(artifacts, df).items()
    }
