import numpy as np
import pandas as pd
import pytest

from tests.support.canonical import snapshot
from winprob.core.events import RoundEvent
from winprob.errors import ArtifactError
from winprob.report.routing import FoldRouter
from winprob.report.serving import compute_serving_stats

ARTIFACT_ID = "0123456789abcdef"
NO_EVENTS = pd.DataFrame(columns=list(RoundEvent.model_fields))


class Constant:
    def __init__(self, p: float) -> None:
        self.p = p

    def predict_round(self, round_df):
        return np.full(len(round_df), self.p)


class Ramp:
    def predict_round(self, round_df):
        return np.linspace(0.5, 0.5 + 0.1 * (len(round_df) - 1), len(round_df))


def match(match_id: int, steps: int = 2) -> list:
    return [
        snapshot(
            match_id, match_id, id_round=id_round, r_step_idx=step, attackers_won=won
        )
        for id_round, won in ((1, True), (2, False))
        for step in range(steps)
    ]


def corpus(*match_ids: int, steps: int = 2) -> pd.DataFrame:
    rows = [s.model_dump() for m in match_ids for s in match(m, steps)]
    return pd.DataFrame(rows)


def router(predictors, holdout_fold) -> FoldRouter:
    return FoldRouter(
        predictors=predictors,
        holdout_fold=holdout_fold,
        temperatures={fold: 1.0 + fold / 10 for fold in predictors},
    )


def test_each_fold_is_measured_only_on_the_matches_it_held_out():
    fold_router = router({0: Constant(0.8), 3: Constant(0.3)}, {1: 0, 2: 3})

    stats = compute_serving_stats(corpus(1, 2), NO_EVENTS, fold_router)

    assert stats.calibration[0].brier == pytest.approx((0.04 * 2 + 0.64 * 2) / 4)
    assert stats.calibration[3].brier == pytest.approx((0.49 * 2 + 0.09 * 2) / 4)
    assert stats.calibration[0].n_rows == 4
    assert stats.calibration[3].n_rows == 4


def test_threshold_is_the_quantile_of_quiet_steps():
    fold_router = router({0: Ramp(), 3: Ramp()}, {1: 0, 2: 3})

    stats = compute_serving_stats(corpus(1, 2, steps=5), NO_EVENTS, fold_router)

    assert stats.threshold.value == pytest.approx(0.1)
    assert stats.threshold.quantile == 0.95


def test_provenance_joins_the_route_with_its_folds_calibration():
    fold_router = router({0: Constant(0.8), 3: Constant(0.3)}, {1: 0, 2: 3})
    stats = compute_serving_stats(corpus(1, 2), NO_EVENTS, fold_router)

    provenance = stats.provenance(fold_router.route(2), ARTIFACT_ID)

    assert (provenance.fold, provenance.routing) == (3, "out_of_fold")
    assert provenance.temperature == pytest.approx(1.3)
    assert provenance.calibration == stats.calibration[3]
    assert provenance.artifact_id == ARTIFACT_ID


def test_a_fold_that_held_out_nothing_cannot_serve():
    fold_router = router({0: Constant(0.8), 3: Constant(0.3)}, {1: 0, 2: 0})

    with pytest.raises(ArtifactError, match=r"Folds \[3\]"):
        compute_serving_stats(corpus(1, 2), NO_EVENTS, fold_router)
