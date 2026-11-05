from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from winprob.api.app import GameServing, create_app
from winprob.errors import ArtifactError
from winprob.games import GameDefaults
from winprob.report.routing import FoldRouter
from winprob.report.schema import GameName, HighlightThreshold
from winprob.report.serving import ServingStats


class Constant:
    def predict_round(self, round_df):
        return np.full(len(round_df), 0.5)


def defaults(name: str) -> GameDefaults:
    root = Path(name)
    return GameDefaults(
        manifest=root / "manifest.csv",
        sources=root,
        snapshots=root / "snapshots.parquet",
        events=root / "events.parquet",
        rosters=root / "rosters.parquet",
        models=root / "models",
        log_name=f"{name}.log",
    )


GAMES: dict[GameName, GameDefaults] = {
    "cs2": defaults("cs2"),
    "valorant": defaults("valorant"),
}


def serving() -> GameServing:
    return GameServing(
        router=FoldRouter(
            predictors={0: Constant()}, holdout_fold={}, temperatures={0: 1.0}
        ),
        stats=ServingStats(
            threshold=HighlightThreshold(value=0.05, quantile=0.95), calibration={}
        ),
    )


class CountingLoader:
    def __init__(self) -> None:
        self.calls: list[GameDefaults] = []

    def __call__(self, game: GameDefaults) -> GameServing:
        self.calls.append(game)
        return serving()


def test_ping_answers_ok_under_the_api_prefix():
    with TestClient(create_app(CountingLoader(), GAMES)) as client:
        response = client.get("/api/ping")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ping_outside_the_api_prefix_is_not_found():
    with TestClient(create_app(CountingLoader(), GAMES)) as client:
        assert client.get("/ping").status_code == 404


def test_every_game_is_loaded_once_at_startup_however_many_requests_follow():
    loader = CountingLoader()

    with TestClient(create_app(loader, GAMES)) as client:
        assert loader.calls == [GAMES["cs2"], GAMES["valorant"]]
        for _ in range(3):
            client.get("/api/ping")

    assert len(loader.calls) == 2


def test_loaded_games_are_kept_on_the_app_under_their_names():
    app = create_app(CountingLoader(), GAMES)

    with TestClient(app):
        assert set(app.state.games) == {"cs2", "valorant"}
        assert all(isinstance(g, GameServing) for g in app.state.games.values())


def test_nothing_is_loaded_before_the_server_starts():
    loader = CountingLoader()

    create_app(loader, GAMES)

    assert loader.calls == []


@pytest.mark.parametrize("error", [ArtifactError, FileNotFoundError])
def test_a_game_that_fails_to_load_stops_the_server_from_starting(error):
    def load(game: GameDefaults) -> GameServing:
        if game is GAMES["valorant"]:
            raise error("missing")
        return serving()

    with pytest.raises(error), TestClient(create_app(load, GAMES)):
        pass
