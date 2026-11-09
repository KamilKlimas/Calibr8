import hashlib
import time
from dataclasses import replace
from pathlib import Path
from threading import Event, current_thread

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.canonical import metadata_for, snapshot
from winprob.api.app import GameServing, create_app
from winprob.api.jobs import DoneJob, FailedJob
from winprob.api.runner import JOB_THREAD_PREFIX, MAX_CONCURRENT_PARSES
from winprob.core.ports import MatchAdapter, ParsedGame
from winprob.corpus import ManifestEntry
from winprob.errors import ArtifactError, InputRejected
from winprob.games import GameDefaults
from winprob.report.routing import FIXED_FOLD, FoldRouter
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


class SavingAdapter(FakeAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.contents: list[bytes] = []

    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        self.contents.append(Path(source).read_bytes())
        return super().parse(source, match_id, game_id)


class RejectingAdapter(FakeAdapter):
    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        raise InputRejected("Not a demo.")


def upload_app(adapter, uploads_dir: Path, limit: int = 100, corpus_files=None):
    loaded = replace(serving(adapter), corpus_files=corpus_files or {})
    return create_app(
        lambda game, _: loaded,
        {"cs2": GAMES["cs2"]},
        uploads_dir=uploads_dir,
        max_upload_bytes=limit,
    )


def finished_job(app, job_id: str):
    deadline = time.monotonic() + 5
    while not isinstance(job := app.state.jobs.get(job_id), DoneJob | FailedJob):
        assert time.monotonic() < deadline
        time.sleep(0.001)
    return job


def test_upload_is_accepted_as_a_pending_job(tmp_path):
    with TestClient(upload_app(FakeAdapter(), tmp_path)) as client:
        response = client.post("/api/jobs/cs2", content=b"demo")
        finished_job(client.app, response.json()["job_id"])

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    assert response.json()["game"] == "cs2"


def test_upload_parses_exactly_the_bytes_that_were_sent(tmp_path):
    adapter = SavingAdapter()

    with TestClient(upload_app(adapter, tmp_path)) as client:
        job_id = client.post("/api/jobs/cs2", content=b"demo bytes").json()["job_id"]
        finished_job(client.app, job_id)

    assert adapter.contents == [b"demo bytes"]


def test_upload_ends_with_a_report_from_the_fixed_fold(tmp_path):
    with TestClient(upload_app(FakeAdapter(), tmp_path)) as client:
        job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
        job = finished_job(client.app, job_id)
        report = client.app.state.jobs.report(job_id)

    assert isinstance(job, DoneJob)
    assert report.game == "cs2"
    assert report.model.fold == FIXED_FOLD
    assert report.model.routing == "fixed_fold"


def test_uploaded_corpus_demo_is_scored_by_the_fold_that_held_its_match_out(tmp_path):
    corpus_files = {hashlib.sha256(b"corpus demo").hexdigest(): ENTRY.match_id}
    app = upload_app(FakeAdapter(), tmp_path, corpus_files=corpus_files)

    with TestClient(app) as client:
        job_id = client.post("/api/jobs/cs2", content=b"corpus demo").json()["job_id"]
        finished_job(client.app, job_id)
        report = client.app.state.jobs.report(job_id)

    assert report.model.fold == 3
    assert report.model.routing == "out_of_fold"


def test_upload_differing_from_a_corpus_demo_goes_to_the_fixed_fold(tmp_path):
    corpus_files = {hashlib.sha256(b"corpus demo").hexdigest(): ENTRY.match_id}
    app = upload_app(FakeAdapter(), tmp_path, corpus_files=corpus_files)

    with TestClient(app) as client:
        job_id = client.post("/api/jobs/cs2", content=b"corpus demo!").json()["job_id"]
        finished_job(client.app, job_id)
        report = client.app.state.jobs.report(job_id)

    assert report.model.routing == "fixed_fold"


def test_upload_rejected_by_the_adapter_is_a_failed_job_not_a_failed_request(tmp_path):
    with TestClient(upload_app(RejectingAdapter(), tmp_path)) as client:
        response = client.post("/api/jobs/cs2", content=b"not a demo")
        job = finished_job(client.app, response.json()["job_id"])

    assert response.status_code == 202
    assert isinstance(job, FailedJob)
    assert (job.kind, job.reason) == ("input_rejected", "Not a demo.")


def test_upload_over_the_limit_is_413_without_a_job_or_a_file(tmp_path):
    adapter = FakeAdapter()

    with TestClient(upload_app(adapter, tmp_path, limit=3)) as client:
        response = client.post("/api/jobs/cs2", content=b"1234")

    assert response.status_code == 413
    assert list(tmp_path.iterdir()) == []
    assert adapter.calls == []


def test_client_filename_cannot_choose_where_an_upload_is_saved(tmp_path):
    uploads = tmp_path / "uploads"

    with TestClient(upload_app(FakeAdapter(), uploads)) as client:
        job_id = client.post(
            "/api/jobs/cs2",
            content=b"demo",
            headers={"Content-Disposition": 'attachment; filename="../../evil.dem"'},
        ).json()["job_id"]
        finished_job(client.app, job_id)

    assert [p.name for p in tmp_path.iterdir()] == ["uploads"]
    assert [p.suffix for p in uploads.iterdir()] == [".dem"]


class BlockingAdapter(FakeAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.started = Event()
        self.release = Event()

    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        self.started.set()
        assert self.release.wait(5)
        return super().parse(source, match_id, game_id)


class CrashingAdapter(FakeAdapter):
    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        raise RuntimeError("secret server path")


def submit_and_finish(client: TestClient) -> str:
    job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
    finished_job(client.app, job_id)
    return job_id


def test_status_of_a_job_still_waiting_for_a_worker_is_pending(tmp_path):
    adapter = BlockingAdapter()

    with TestClient(upload_app(adapter, tmp_path)) as client:
        try:
            for _ in range(MAX_CONCURRENT_PARSES):
                client.post("/api/jobs/cs2", content=b"demo")
            job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
            response = client.get(f"/api/jobs/{job_id}")
        finally:
            adapter.release.set()

    assert response.status_code == 200
    assert response.json()["status"] == "pending"


def test_status_of_a_job_being_parsed_is_running(tmp_path):
    adapter = BlockingAdapter()

    with TestClient(upload_app(adapter, tmp_path)) as client:
        try:
            job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
            assert adapter.started.wait(5)
            response = client.get(f"/api/jobs/{job_id}")
        finally:
            adapter.release.set()

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_report_of_a_job_still_running_is_not_found(tmp_path):
    adapter = BlockingAdapter()

    with TestClient(upload_app(adapter, tmp_path)) as client:
        try:
            job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
            assert adapter.started.wait(5)
            response = client.get(f"/api/jobs/{job_id}/report")
        finally:
            adapter.release.set()

    assert response.status_code == 404


def test_status_of_a_finished_job_is_done_and_does_not_carry_the_report(tmp_path):
    with TestClient(upload_app(FakeAdapter(), tmp_path)) as client:
        job_id = submit_and_finish(client)
        response = client.get(f"/api/jobs/{job_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "done"
    assert set(response.json()) == {
        "job_id",
        "game",
        "created_at",
        "started_at",
        "finished_at",
        "status",
    }


def test_report_of_a_finished_upload_comes_from_the_fixed_fold(tmp_path):
    with TestClient(upload_app(FakeAdapter(), tmp_path)) as client:
        job_id = submit_and_finish(client)
        response = client.get(f"/api/jobs/{job_id}/report")

    assert response.status_code == 200
    report = Report.model_validate_json(response.content)
    assert report.game == "cs2"
    assert report.model.fold == FIXED_FOLD
    assert report.model.routing == "fixed_fold"
    assert [r.id_round for r in report.rounds] == [1, 2]


def test_status_of_a_rejected_demo_is_a_successful_request_naming_the_reason(tmp_path):
    with TestClient(upload_app(RejectingAdapter(), tmp_path)) as client:
        job_id = submit_and_finish(client)
        response = client.get(f"/api/jobs/{job_id}")

    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["kind"]) == ("failed", "input_rejected")
    assert body["reason"] == "Not a demo."


def test_status_of_a_crashed_job_does_not_expose_the_exception(tmp_path):
    with TestClient(upload_app(CrashingAdapter(), tmp_path)) as client:
        job_id = submit_and_finish(client)
        response = client.get(f"/api/jobs/{job_id}")

    assert response.status_code == 200
    assert response.json()["kind"] == "internal"
    assert "secret" not in response.text


def test_report_of_a_failed_job_is_not_found(tmp_path):
    with TestClient(upload_app(RejectingAdapter(), tmp_path)) as client:
        job_id = submit_and_finish(client)
        response = client.get(f"/api/jobs/{job_id}/report")

    assert response.status_code == 404


@pytest.mark.parametrize("path", ["/api/jobs/nope", "/api/jobs/nope/report"])
def test_unknown_job_id_is_not_found(tmp_path, path):
    with TestClient(upload_app(FakeAdapter(), tmp_path)) as client:
        assert client.get(path).status_code == 404


def test_openapi_describes_job_status_as_a_union_tagged_by_status():
    operation = create_app(CountingLoader(), GAMES).openapi()["paths"][
        "/api/jobs/{job_id}"
    ]["get"]

    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema["discriminator"]["propertyName"] == "status"
    assert set(schema["discriminator"]["mapping"]) == {
        "pending",
        "running",
        "done",
        "failed",
    }
    assert "404" in operation["responses"]


def test_openapi_describes_the_job_report_as_a_report_or_not_found():
    operation = create_app(CountingLoader(), GAMES).openapi()["paths"][
        "/api/jobs/{job_id}/report"
    ]["get"]

    assert operation["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/Report"
    }
    assert "404" in operation["responses"]


def test_openapi_describes_the_upload_as_a_raw_file_answered_with_a_pending_job():
    operation = create_app(CountingLoader(), GAMES).openapi()["paths"]["/api/jobs/cs2"][
        "post"
    ]

    content = operation["requestBody"]["content"]
    assert content["application/octet-stream"]["schema"]["format"] == "binary"
    assert "413" in operation["responses"]
    assert operation["responses"]["202"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/PendingJob"
    }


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
