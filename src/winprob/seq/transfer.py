from pathlib import Path

import pandas as pd

from winprob.eval.metrics import brier_decomposition, compute_metrics
from winprob.seq.artifacts import build_fold_index, load_fold_artifact
from winprob.seq.inference import attach_curves, predict_round_curve


def evaluate_zero_shot_transfer(
    df_valorant: pd.DataFrame,
    models_dir: str | Path,
    n_folds: int = 5,
) -> pd.DataFrame:
    """Apply every saved fold artifact to every round in another dataset."""

    df = df_valorant.reset_index(drop=True).copy()
    models_path = Path(models_dir)

    artifact_paths = sorted(
        models_path.glob("fold_*.pt"),
        key=lambda path: int(path.stem.split("_")[1]),
    )

    if len(artifact_paths) != n_folds:
        raise ValueError(
            f"Expected {n_folds} artifacts in {models_path}, "
            f"found {len(artifact_paths)}."
        )

    is_5v5 = (
        (df["players_alive_att"] == 5)
        & (df["players_alive_def"] == 5)
    )

    results = []

    for fold_idx, artifact_path in enumerate(artifact_paths):
        model, payload = load_fold_artifact(artifact_path)

        probabilities = pd.Series(index=df.index, dtype=float)

        for _, round_df in df.groupby(["id_game", "id_round"]):
            round_probs = predict_round_curve(round_df, model, payload)
            sorted_indices = round_df.sort_values("r_step_idx").index
            probabilities.loc[sorted_indices] = round_probs

        scopes = {
            "full": pd.Series(True, index=df.index),
            "5v5": is_5v5,
            "without_5v5": ~is_5v5,
        }

        for scope, mask in scopes.items():
            metrics = compute_metrics(
                df.loc[mask, "attackers_won"].astype(int),
                probabilities.loc[mask],
            )

            results.append(
                {
                    "fold": fold_idx,
                    "scope": scope,
                    "n_rows": int(mask.sum()),
                    **metrics,
                }
            )

    return pd.DataFrame(results)


def evaluate_out_of_fold(
    df: pd.DataFrame,
    models_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series]]:
    """Evaluate each row with the artifact whose fold held out its match.

    Every row is routed to exactly one artifact and evaluated once. Therefore
    the returned metrics do not contain a ``fold`` column.
    """

    df = df.reset_index(drop=True).copy()

    fold_index = build_fold_index(models_dir, df)
    scored = attach_curves(df, fold_index)

    is_5v5 = (scored["players_alive_att"] == 5) & (scored["players_alive_def"] == 5)

    scopes: dict[str, pd.Series] = {
        "full": pd.Series(True, index=scored.index),
        "5v5": is_5v5,
        "without_5v5": ~is_5v5,
    }

    results = []

    for scope, mask in scopes.items():
        y_true = scored.loc[mask, "attackers_won"].astype(int)
        y_prob = scored.loc[mask, "win_prob"]

        metrics = compute_metrics(y_true, y_prob)
        brier = brier_decomposition(y_true, y_prob)

        results.append(
            {
                "scope": scope,
                "n_rows": int(mask.sum()),
                **metrics,
                **brier,
            }
        )

    results_df = pd.DataFrame(results)

    return results_df, scored, scopes
