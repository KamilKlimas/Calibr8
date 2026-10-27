import pandas as pd
import pytest

from tests.support.fold_artifacts import save_fold
from winprob.errors import ArtifactError, EngineError
from winprob.report.routing import FIXED_FOLD, FoldRouter, load_fold_router
from winprob.seq.inference import FoldPredictor

CORPUS = pd.DataFrame({"id_match": [1, 1, 2, 3, 3, 4]})
HOLDOUT = {0: [1], 3: [2, 3], 7: [4]}


def save_folds(models_dir, holdout=HOLDOUT):
    for fold, match_ids in holdout.items():
        save_fold(models_dir, fold, match_ids, n_rows=len(CORPUS))


def test_no_corpus_match_is_scored_by_a_fold_that_trained_on_it(tmp_path):
    save_folds(tmp_path)
    router = load_fold_router(tmp_path, CORPUS)

    for match_id in CORPUS["id_match"].unique():
        route = router.route(int(match_id))
        assert route.routing == "out_of_fold"
        assert isinstance(route.predictor, FoldPredictor)
        assert match_id in route.predictor.payload["meta"]["test_match_ids"]


def test_game_outside_the_corpus_goes_to_the_fixed_fold(tmp_path):
    save_folds(tmp_path)
    router = load_fold_router(tmp_path, CORPUS)

    route = router.route(None)

    assert (route.fold, route.routing) == (FIXED_FOLD, "fixed_fold")
    assert route.predictor is router.predictors[FIXED_FOLD]


def test_fold_numbers_come_from_file_names_not_positions(tmp_path):
    save_folds(tmp_path)
    router = load_fold_router(tmp_path, CORPUS)

    assert sorted(router.predictors) == [0, 3, 7]
    assert router.route(4).fold == 7


def test_unknown_corpus_match_is_an_engine_error(tmp_path):
    save_folds(tmp_path)
    router = load_fold_router(tmp_path, CORPUS)

    with pytest.raises(EngineError, match="Match 99"):
        router.route(99)


def test_artifacts_without_the_fixed_fold_are_rejected(tmp_path):
    save_folds(tmp_path, {3: [1, 2, 3], 7: [4]})

    with pytest.raises(ArtifactError, match=f"Fold {FIXED_FOLD} is missing"):
        load_fold_router(tmp_path, CORPUS)


def test_router_without_the_fixed_fold_cannot_be_built_by_hand():
    with pytest.raises(ArtifactError):
        FoldRouter(predictors={}, holdout_fold={}, temperatures={})


def test_route_carries_the_temperature_of_its_own_fold(tmp_path):
    for fold, match_ids in HOLDOUT.items():
        save_fold(tmp_path, fold, match_ids, n_rows=len(CORPUS), temperature=1 + fold)
    router = load_fold_router(tmp_path, CORPUS)

    assert router.route(4).temperature == 8.0
    assert router.route(None).temperature == 1.0


def test_every_fold_needs_a_temperature(tmp_path):
    save_folds(tmp_path)
    router = load_fold_router(tmp_path, CORPUS)

    with pytest.raises(ArtifactError, match="temperature"):
        FoldRouter(router.predictors, router.holdout_fold, temperatures={0: 1.0})


def test_router_keeps_the_corpus_coverage_check(tmp_path):
    save_folds(tmp_path, {0: [1], 3: [2, 3]})

    with pytest.raises(ValueError, match=r"matches \[4\]"):
        load_fold_router(tmp_path, CORPUS)
