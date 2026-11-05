from pathlib import Path
from threading import current_thread

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.canonical import metadata_for, snapshot
from winprob.api.app import GameServing, create_app
from winprob.api.runner import JOB_THREAD_PREFIX
from winprob.core.ports import MatchAdapter, ParsedGame
from winprob.corpus import ManifestEntry
from winprob.errors import ArtifactError
from winprob.games import GameDefaults
from winprob.report.routing import FoldRouter
from winprob.report.schema import Calibration, GameName, HighlightThreshold, Report
from winprob.report.serving import ServingStats


class Constant:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def predict_round(self, round_df):
        return np.full(len(round_df), self.p)


class FakeAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        self.calls.append((source, match_id, game_id))
        snapshots = [
            snapshot(match_id, game_id, id_round=r, r_step_idx=s)
            for r in (1, 2)
            for s in range(3)
        ]
        return ParsedGame(snapshots, [], metadata_for(rounds={1, 2}, players=("p1",)))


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

CALIBRATION = Calibration(
    brier=0.16, logloss=0.47, reliability=0.0004, rms_gap=0.02, n_rows=100
)
ENTRY = ManifestEntry(source="demo_12.dem", match_id=5, game_id=12)


def serving(adapter=None, p: float = 0.9) -> GameServing:
    return GameServing(
        adapter=adapter or FakeAdapter(),
        entries={ENTRY.game_id: ENTRY},
        router=FoldRouter(
            predictors={0: Constant(p), 3: Constant(p)},
            holdout_fold={ENTRY.match_id: 3},
            temperatures={0: 1.0, 3: 1.2},
        ),
        stats=ServingStats(
            threshold=HighlightThreshold(value=0.05, quantile=0.95),
            calibration={0: CALIBRATION, 3: CALIBRATION},
        ),
    )


class CountingLoader:
    def __init__(self) -> None:
        self.calls: list[tuple[GameName, GameDefaults]] = []

    def __call__(self, game: GameName, defaults: GameDefaults) -> GameServing:
        self.calls.append((game, defaults))
        return serving()


def client_for(cs2: GameServing, **kwargs) -> TestClient:
    return TestClient(create_app(lambda game, _: cs2, {"cs2": GAMES["cs2"]}), **kwargs)


def test_fake_adapter_satisfies_the_port():
    assert isinstance(FakeAdapter(), MatchAdapter)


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
        assert loader.calls == [
            ("cs2", GAMES["cs2"]),
            ("valorant", GAMES["valorant"]),
        ]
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
    def load(game: GameName, defaults: GameDefaults) -> GameServing:
        if game == "valorant":
            raise error("missing")
        return serving()

    with pytest.raises(error), TestClient(create_app(load, GAMES)):
        pass


def test_corpus_report_is_a_valid_report_of_the_requested_game():
    with client_for(serving()) as client:
        response = client.get("/api/games/cs2/12/report")

    assert response.status_code == 200
    report = Report.model_validate_json(response.content)
    assert report.game == "cs2"
    assert [r.id_round for r in report.rounds] == [1, 2]


def test_corpus_report_is_scored_by_the_fold_that_held_its_match_out():
    with client_for(serving()) as client:
        model = client.get("/api/games/cs2/12/report").json()["model"]

    assert model["fold"] == 3
    assert model["routing"] == "out_of_fold"
    assert model["temperature"] == 1.2


def test_corpus_report_parses_the_manifest_entry_of_the_requested_game():
    adapter = FakeAdapter()

    with client_for(serving(adapter)) as client:
        client.get("/api/games/cs2/12/report")

    assert adapter.calls == [("demo_12.dem", 5, 12)]


def test_corpus_report_is_parsed_inside_the_job_pool():
    threads: list[str] = []

    class RecordingAdapter(FakeAdapter):
        def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
            threads.append(current_thread().name)
            return super().parse(source, match_id, game_id)

    with client_for(serving(RecordingAdapter())) as client:
        client.get("/api/games/cs2/12/report")

    assert threads[0].startswith(JOB_THREAD_PREFIX)


def test_job_pool_refuses_work_after_the_server_stops():
    app = create_app(CountingLoader(), GAMES)

    with TestClient(app):
        runner = app.state.runner

    with pytest.raises(RuntimeError):
        runner.run(lambda: None)


def test_game_outside_the_manifest_is_not_found_and_nothing_is_parsed():
    adapter = FakeAdapter()

    with client_for(serving(adapter)) as client:
        response = client.get("/api/games/cs2/99/report")

    assert response.status_code == 404
    assert "99" in response.json()["detail"]
    assert adapter.calls == []


@pytest.mark.parametrize(
    "path", ["/api/games/dota/12/report", "/api/games/cs2/x/report"]
)
def test_unknown_game_or_non_numeric_id_is_a_bad_request(path):
    with client_for(serving()) as client:
        assert client.get(path).status_code == 422


def test_report_whose_curves_end_on_the_losers_side_is_a_server_error():
    with client_for(serving(p=0.1), raise_server_exceptions=False) as client:
        assert client.get("/api/games/cs2/12/report").status_code == 500


def test_openapi_lists_the_games_of_the_report_contract():
    with client_for(serving()) as client:
        operation = client.get("/openapi.json").json()["paths"][
            "/api/games/{game}/{game_id}/report"
        ]["get"]

    game = next(p for p in operation["parameters"] if p["name"] == "game")
    assert game["schema"]["enum"] == ["cs2", "valorant"]
    assert operation["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/Report"
    }
