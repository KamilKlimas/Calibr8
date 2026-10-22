from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from winprob.core.ports import WinProbModel
from winprob.errors import ArtifactError, EngineError
from winprob.report.schema import Routing
from winprob.seq.artifacts import holdout_folds, load_fold_artifacts
from winprob.seq.inference import FoldPredictor

FIXED_FOLD = 0
"""Scores every game outside the corpus. Fixed by rule, never chosen by metrics."""


@dataclass(frozen=True)
class Route:
    fold: int
    routing: Routing
    predictor: WinProbModel


@dataclass(frozen=True)
class FoldRouter:
    predictors: dict[int, WinProbModel]
    holdout_fold: dict[int, int]

    def __post_init__(self) -> None:
        if FIXED_FOLD not in self.predictors:
            raise ArtifactError(
                f"Fold {FIXED_FOLD} is missing, "
                f"and it scores every game outside the corpus."
            )

    def route(self, corpus_match_id: int | None) -> Route:
        if corpus_match_id is None:
            return Route(FIXED_FOLD, "fixed_fold", self.predictors[FIXED_FOLD])

        if corpus_match_id not in self.holdout_fold:
            raise EngineError(f"Match {corpus_match_id} is not covered by any fold.")

        fold = self.holdout_fold[corpus_match_id]
        return Route(fold, "out_of_fold", self.predictors[fold])


def load_fold_router(models_dir: str | Path, corpus: pd.DataFrame) -> FoldRouter:
    artifacts = load_fold_artifacts(models_dir)
    return FoldRouter(
        predictors={
            fold: FoldPredictor(model, payload)
            for fold, (model, payload) in artifacts.items()
        },
        holdout_fold=holdout_folds(artifacts, corpus),
    )
