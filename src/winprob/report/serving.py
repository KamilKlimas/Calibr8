from dataclasses import dataclass

import pandas as pd

from winprob.core.attribution import (
    compute_event_wpa,
    compute_noise_floor,
    prepare_step_deltas,
)
from winprob.errors import ArtifactError
from winprob.eval.metrics import (
    brier_decomposition,
    calibration_gap,
    compute_metrics,
)
from winprob.report.build import score_rounds
from winprob.report.routing import FoldRouter, Route
from winprob.report.schema import Calibration, HighlightThreshold, ModelProvenance

HIGHLIGHT_QUANTILE = 0.95


@dataclass(frozen=True)
class ServingStats:
    """What a report states about its model, measured once from the corpus."""

    threshold: HighlightThreshold
    calibration: dict[int, Calibration]

    def provenance(self, route: Route, artifact_id: str) -> ModelProvenance:
        return ModelProvenance(
            artifact_id=artifact_id,
            fold=route.fold,
            routing=route.routing,
            temperature=route.temperature,
            calibration=self.calibration[route.fold],
        )


def score_out_of_fold(corpus: pd.DataFrame, router: FoldRouter) -> pd.DataFrame:
    """Every match scored by the fold that held it out, through the report's path."""
    parts: list[pd.DataFrame] = []
    for match_id in sorted(int(m) for m in corpus["id_match"].unique()):
        route = router.route(match_id)
        part = score_rounds(corpus.loc[corpus["id_match"] == match_id], route.predictor)
        part["fold"] = route.fold
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def compute_serving_stats(
    corpus: pd.DataFrame,
    events: pd.DataFrame,
    router: FoldRouter,
    quantile: float = HIGHLIGHT_QUANTILE,
) -> ServingStats:
    scored = score_out_of_fold(corpus, router)

    wpa = compute_event_wpa(scored, events)
    floor = compute_noise_floor(prepare_step_deltas(scored, wpa), quantile=quantile)

    calibration: dict[int, Calibration] = {}
    for fold in sorted(int(f) for f in scored["fold"].unique()):
        held_out = scored.loc[scored["fold"] == fold]
        y_true = held_out["attackers_won"].astype(int)
        y_prob = held_out["win_prob"]
        metrics = compute_metrics(y_true, y_prob)
        reliability = brier_decomposition(y_true, y_prob)["reliability"]
        calibration[fold] = Calibration(
            brier=metrics["brier"],
            logloss=metrics["logloss"],
            reliability=reliability,
            rms_gap=calibration_gap(reliability),
            n_rows=len(held_out),
        )

    unmeasured = router.predictors.keys() - calibration.keys()
    if unmeasured:
        raise ArtifactError(
            f"Folds {sorted(unmeasured)} hold out no corpus match, "
            f"so their calibration cannot be measured."
        )

    return ServingStats(
        threshold=HighlightThreshold(
            value=float(floor["threshold"]), quantile=quantile
        ),
        calibration=calibration,
    )
