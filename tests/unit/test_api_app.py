import hashlib
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, current_thread
from types import MethodType

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.canonical import metadata_for, snapshot
from winprob.adapters.valorant.fetch import (
    HenrikMatchSource,
    PlayerNotFound,
    RecentMatch,
    RecentMatches,
)
from winprob.api.app import (
    HENRIK_KEY_ENV,
    GameServing,
    henrik_fetcher,
    henrik_lister,
    load_game,
)
from winprob.api.app import create_app as build_app
from winprob.api.jobs import DoneJob, FailedJob, JobStore
from winprob.api.runner import JOB_THREAD_PREFIX, MAX_CONCURRENT_PARSES
from winprob.api.uploads import UploadStorageFull
from winprob.core.ports import MatchAdapter, ParsedGame
from winprob.corpus import ManifestEntry
from winprob.errors import ArtifactError, InputRejected, UpstreamUnavailable
from winprob.games import GameDefaults
from winprob.report.routing import FIXED_FOLD, FoldRouter
from winprob.report.schema import (
    Calibration,
    CorpusSource,
    Cs2DemoSource,
    GameName,
    HighlightThreshold,
    Report,
    ValorantMatchSource,
)
from winprob.report.serving import ServingStats
from winprob.seq.artifacts import compute_artifact_id

MISSING_WEB_DIST = Path(__file__).parent / "missing-web-dist"


def create_app(*args, web_dist_dir: Path = MISSING_WEB_DIST, **kwargs):
    return build_app(*args, web_dist_dir=web_dist_dir, **kwargs)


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
ARTIFACT_ID = "0123456789abcdef"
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
        artifact_id=ARTIFACT_ID,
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


def web_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>calibr8 frontend</html>")
    (dist / "assets" / "app.js").write_text("console.log('app')")
    (dist / "favicon.svg").write_text("<svg/>")
    return dist


def test_built_frontend_is_served_at_the_root_when_its_directory_exists(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "calibr8 frontend" in response.text


def test_built_frontend_assets_are_served_from_their_own_paths(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get("/assets/app.js")

    assert response.status_code == 200
    assert response.text == "console.log('app')"


@pytest.mark.parametrize("path", ["/", "/index.html", "/favicon.svg"])
def test_frontend_files_without_a_content_hash_are_revalidated_on_every_use(
    tmp_path, path
):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get(path)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_hashed_frontend_assets_are_cached_for_a_year_as_immutable(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get("/assets/app.js")

    assert response.headers["cache-control"] == "public, max-age=31536000, immutable"


def test_revalidated_index_page_answers_not_modified_and_stays_no_cache(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        etag = client.get("/").headers["etag"]
        response = client.get("/", headers={"If-None-Match": etag})

    assert response.status_code == 304
    assert response.headers["cache-control"] == "no-cache"


def test_ping_still_answers_with_the_frontend_mounted(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get("/api/ping")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_api_path_is_a_json_not_found_and_not_the_frontend_page(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get("/api/nope")

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/json"
    assert "calibr8 frontend" not in response.text


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_unknown_api_path_is_not_found_for_every_method_with_the_frontend_mounted(
    tmp_path, method
):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.request(method, "/api/nope")

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_existing_api_path_with_the_wrong_method_is_405_naming_the_allowed_one(
    tmp_path,
):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.post("/api/ping")

    assert response.status_code == 405
    assert response.headers["allow"] == "GET"


def test_catch_all_for_unknown_api_paths_is_not_part_of_the_openapi_contract():
    paths = create_app(CountingLoader(), GAMES).openapi()["paths"]

    assert not [path for path in paths if "{path" in path]


def test_unknown_path_outside_the_api_is_not_found_instead_of_the_index_page(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=web_dist(tmp_path))
    with TestClient(app) as client:
        response = client.get("/somewhere/else")

    assert response.status_code == 404


def test_root_is_not_found_when_the_frontend_directory_is_missing(tmp_path):
    app = create_app(CountingLoader(), GAMES, web_dist_dir=tmp_path / "missing")
    with TestClient(app) as client:
        assert client.get("/").status_code == 404
        assert client.get("/api/ping").status_code == 200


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


def report_of(client: TestClient, job_id: str) -> Report:
    assert isinstance(client.app, FastAPI)
    store: JobStore = client.app.state.jobs
    report = store.report(job_id)
    assert report is not None
    return report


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
        report = report_of(client, job_id)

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
        report = report_of(client, job_id)

    assert report.model.fold == 3
    assert report.model.routing == "out_of_fold"


def test_upload_differing_from_a_corpus_demo_goes_to_the_fixed_fold(tmp_path):
    corpus_files = {hashlib.sha256(b"corpus demo").hexdigest(): ENTRY.match_id}
    app = upload_app(FakeAdapter(), tmp_path, corpus_files=corpus_files)

    with TestClient(app) as client:
        job_id = client.post("/api/jobs/cs2", content=b"corpus demo!").json()["job_id"]
        finished_job(client.app, job_id)
        report = report_of(client, job_id)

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


def test_upload_on_a_full_disk_is_507_without_a_job(tmp_path, monkeypatch):
    async def full_disk(*_):
        raise UploadStorageFull("The server has no disk space left.")

    adapter = FakeAdapter()
    monkeypatch.setattr("winprob.api.app.save_upload", full_disk)

    with TestClient(upload_app(adapter, tmp_path)) as client:
        response = client.post("/api/jobs/cs2", content=b"1234")

    assert response.status_code == 507
    assert response.json() == {"detail": "The server has no disk space left."}
    assert adapter.calls == []


def test_upload_limit_is_the_one_the_server_enforces(tmp_path):
    with TestClient(upload_app(FakeAdapter(), tmp_path, limit=2048)) as client:
        response = client.get("/api/upload-limit")

    assert response.status_code == 200
    assert response.json() == {"max_bytes": 2048, "label": "2 KiB"}


def test_client_filename_cannot_choose_where_an_upload_is_saved(tmp_path):
    uploads = tmp_path / "uploads"
    adapter = FakeAdapter()

    with TestClient(upload_app(adapter, uploads)) as client:
        job_id = client.post(
            "/api/jobs/cs2",
            content=b"demo",
            headers={"Content-Disposition": 'attachment; filename="../../evil.dem"'},
        ).json()["job_id"]
        finished_job(client.app, job_id)

    parsed = Path(adapter.calls[0][0])
    assert [p.name for p in tmp_path.iterdir()] == ["uploads"]
    assert parsed.parent == uploads
    assert parsed.suffix == ".dem"
    assert "evil" not in parsed.name


class CrashingUpload(FakeAdapter):
    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        raise RuntimeError("bug")


@pytest.mark.parametrize("adapter", [FakeAdapter, RejectingAdapter, CrashingUpload])
def test_uploaded_file_is_gone_once_its_job_has_ended(tmp_path, adapter):
    with TestClient(upload_app(adapter(), tmp_path)) as client:
        job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
        finished_job(client.app, job_id)

        assert list(tmp_path.iterdir()) == []


def test_startup_removes_uploads_left_behind_by_a_crash(tmp_path):
    debris = tmp_path / f"{'a' * 32}.dem"
    debris.write_bytes(b"old")

    with TestClient(upload_app(FakeAdapter(), tmp_path)):
        assert not debris.exists()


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


CORPUS_UUID = "aaaaaaaa-3b4d-4c5e-8f60-112233445566"
NEW_UUID = "bbbbbbbb-3b4d-4c5e-8f60-112233445566"
VALORANT_ENTRY = ManifestEntry(source=CORPUS_UUID, match_id=5, game_id=12)


class FakeFetcher:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[str] = []

    def __call__(self, match_uuid: str) -> None:
        self.calls.append(match_uuid)
        if self.error:
            raise self.error


def valorant_app(adapter=None, fetcher: FakeFetcher | None = None):
    loaded = replace(serving(adapter or FakeAdapter()), entries={12: VALORANT_ENTRY})
    return create_app(
        lambda game, _: loaded,
        {"valorant": GAMES["valorant"]},
        make_fetcher=lambda: fetcher or FakeFetcher(),
    )


def submit_valorant(client: TestClient, match_id: str):
    response = client.post("/api/jobs/valorant", json={"match_id": match_id})
    return response, finished_job(client.app, response.json()["job_id"])


def test_valorant_match_is_accepted_as_a_pending_job():
    with TestClient(valorant_app()) as client:
        response, _ = submit_valorant(client, NEW_UUID)

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    assert response.json()["game"] == "valorant"


def test_valorant_job_fetches_the_match_and_parses_it_by_its_uuid():
    adapter = FakeAdapter()
    fetcher = FakeFetcher()

    with TestClient(valorant_app(adapter, fetcher)) as client:
        submit_valorant(client, NEW_UUID)

    assert fetcher.calls == [NEW_UUID]
    assert [call[0] for call in adapter.calls] == [NEW_UUID]


def test_valorant_match_id_is_normalized_before_it_names_a_file():
    fetcher = FakeFetcher()

    with TestClient(valorant_app(fetcher=fetcher)) as client:
        submit_valorant(client, NEW_UUID.upper())

    assert fetcher.calls == [NEW_UUID]


def test_valorant_match_outside_the_corpus_goes_to_the_fixed_fold():
    with TestClient(valorant_app()) as client:
        _, job = submit_valorant(client, NEW_UUID)
        report = report_of(client, job.job_id)

    assert report.game == "valorant"
    assert report.model.fold == FIXED_FOLD
    assert report.model.routing == "fixed_fold"


@pytest.mark.parametrize("match_id", [CORPUS_UUID, CORPUS_UUID.upper()])
def test_valorant_corpus_match_is_scored_by_the_fold_that_held_it_out(match_id):
    with TestClient(valorant_app()) as client:
        _, job = submit_valorant(client, match_id)
        report = report_of(client, job.job_id)

    assert report.model.fold == 3
    assert report.model.routing == "out_of_fold"


@pytest.mark.parametrize(
    "body",
    [
        {"match_id": "../../etc/passwd"},
        {"match_id": "12"},
        {},
        {"match_id": NEW_UUID, "region": "na"},
    ],
)
def test_malformed_valorant_request_is_refused_before_any_fetch(body):
    fetcher = FakeFetcher()

    with TestClient(valorant_app(fetcher=fetcher)) as client:
        response = client.post("/api/jobs/valorant", json=body)

    assert response.status_code == 422
    assert fetcher.calls == []


def test_valorant_without_a_key_is_503_while_the_server_keeps_working():
    app = create_app(
        lambda game, _: serving(),
        {"valorant": GAMES["valorant"]},
        make_fetcher=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post("/api/jobs/valorant", json={"match_id": NEW_UUID})
        ping = client.get("/api/ping")

    assert response.status_code == 503
    assert ping.status_code == 200


def test_valorant_match_the_source_rejects_is_a_failed_job_with_its_reason():
    fetcher = FakeFetcher(InputRejected("Match not found."))
    adapter = FakeAdapter()

    with TestClient(valorant_app(adapter, fetcher)) as client:
        submit, job = submit_valorant(client, NEW_UUID)
        status = client.get(f"/api/jobs/{job.job_id}")

    assert submit.status_code == 202
    assert status.status_code == 200
    assert status.json()["kind"] == "input_rejected"
    assert status.json()["reason"] == "Match not found."
    assert adapter.calls == []


def test_refused_key_is_a_readable_failed_job_and_not_a_server_error():
    fetcher = FakeFetcher(UpstreamUnavailable("Key rejected."))
    adapter = FakeAdapter()

    with TestClient(valorant_app(adapter, fetcher)) as client:
        _, job = submit_valorant(client, NEW_UUID)
        status = client.get(f"/api/jobs/{job.job_id}")

    assert status.status_code == 200
    assert status.json()["kind"] == "upstream_unavailable"
    assert status.json()["reason"] == "Key rejected."
    assert adapter.calls == []


@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_empty_key_means_no_fetcher_and_a_warning(
    monkeypatch, caplog, value
):
    monkeypatch.delenv(HENRIK_KEY_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(HENRIK_KEY_ENV, value)

    with caplog.at_level("WARNING", logger="winprob.api.app"):
        assert henrik_fetcher() is None

    assert HENRIK_KEY_ENV in caplog.text


def test_configured_key_gives_a_fetcher_and_stays_out_of_the_log(monkeypatch, caplog):
    monkeypatch.setenv(HENRIK_KEY_ENV, "secret-key")

    with caplog.at_level("DEBUG", logger="winprob.api.app"):
        assert callable(henrik_fetcher())

    assert "secret-key" not in caplog.text


RECENT = RecentMatch(
    match_id=NEW_UUID,
    map_name="Ascent",
    queue="Competitive",
    started_at=datetime(2026, 5, 1, 18, 30, tzinfo=UTC),
    region="eu",
    agent="Jett",
    won=True,
    rounds_won=13,
    rounds_lost=9,
)


class FakeLister:
    def __init__(
        self,
        matches: tuple[RecentMatch, ...] = (),
        error: Exception | None = None,
        games_checked: int = 10,
    ) -> None:
        self.matches = matches
        self.error = error
        self.games_checked = games_checked
        self.calls: list[tuple[str, str]] = []

    def __call__(self, name: str, tag: str) -> RecentMatches:
        self.calls.append((name, tag))
        if self.error:
            raise self.error
        return RecentMatches(self.games_checked, self.matches)


def lister_app(lister: FakeLister | None):
    return create_app(
        lambda game, _: serving(),
        {"valorant": GAMES["valorant"]},
        make_match_lister=lambda: lister,
    )


RECENT_PATH = "/api/valorant/recent-matches"
RIOT_ID = {"name": "Kamil", "tag": "EUW"}


def test_recent_matches_are_the_sources_matches_mapped_to_the_response_fields():
    lister = FakeLister((RECENT,), games_checked=7)

    with TestClient(lister_app(lister)) as client:
        response = client.post(RECENT_PATH, json=RIOT_ID)

    assert response.status_code == 200
    assert response.json() == {
        "games_checked": 7,
        "matches": [
            {
                "match_id": NEW_UUID,
                "map": "Ascent",
                "queue": "Competitive",
                "started_at": "2026-05-01T18:30:00Z",
                "region": "eu",
                "agent": "Jett",
                "won": True,
                "rounds_won": 13,
                "rounds_lost": 9,
            }
        ],
    }


def test_player_without_standard_matches_still_reports_how_many_games_were_checked():
    with TestClient(lister_app(FakeLister(games_checked=10))) as client:
        response = client.post(RECENT_PATH, json=RIOT_ID)

    assert response.status_code == 200
    assert response.json() == {"games_checked": 10, "matches": []}


def test_recent_matches_ask_the_source_once_with_the_name_and_tag():
    lister = FakeLister()

    with TestClient(lister_app(lister)) as client:
        client.post(RECENT_PATH, json=RIOT_ID)

    assert lister.calls == [("Kamil", "EUW")]


def test_player_name_with_a_space_reaches_the_source_unchanged():
    lister = FakeLister()

    with TestClient(lister_app(lister)) as client:
        client.post(RECENT_PATH, json={"name": "Big Kamil", "tag": "EUW"})

    assert lister.calls == [("Big Kamil", "EUW")]


def test_recent_matches_without_a_key_are_503_while_the_server_keeps_working():
    with TestClient(lister_app(None)) as client:
        response = client.post(RECENT_PATH, json=RIOT_ID)
        ping = client.get("/api/ping")

    assert response.status_code == 503
    assert response.json()["detail"] == "This server has no Valorant data source key."
    assert ping.status_code == 200


def test_unknown_player_is_not_found_with_the_sources_message():
    lister = FakeLister(error=PlayerNotFound("Player Kamil#EUW was not found."))

    with TestClient(lister_app(lister)) as client:
        response = client.post(RECENT_PATH, json=RIOT_ID)

    assert response.status_code == 404
    assert response.json()["detail"] == "Player Kamil#EUW was not found."


def test_unavailable_source_is_503_with_its_message():
    lister = FakeLister(error=UpstreamUnavailable("Source is down."))

    with TestClient(lister_app(lister)) as client:
        response = client.post(RECENT_PATH, json=RIOT_ID)

    assert response.status_code == 503
    assert response.json()["detail"] == "Source is down."


@pytest.mark.parametrize(
    "body",
    [
        {"name": "Ka", "tag": "EUW"},
        {"name": "k" * 17, "tag": "EUW"},
        {"name": "Kamil", "tag": "EU"},
        {"name": "Kamil", "tag": "EUWEST"},
        {"name": "Kamil"},
        {"name": "Kamil", "tag": "EUW", "region": "na"},
    ],
)
def test_body_outside_the_riot_id_limits_is_refused_before_any_lookup(body):
    lister = FakeLister()

    with TestClient(lister_app(lister)) as client:
        response = client.post(RECENT_PATH, json=body)

    assert response.status_code == 422
    assert lister.calls == []


def test_recent_matches_do_not_occupy_a_parse_slot():
    app = lister_app(FakeLister((RECENT,)))

    with TestClient(app) as client:
        threads: list[str] = []
        app.state.list_matches = lambda name, tag: (
            threads.append(current_thread().name) or RecentMatches(0, ())
        )
        client.post(RECENT_PATH, json=RIOT_ID)

    assert len(threads) == 1
    assert not threads[0].startswith(JOB_THREAD_PREFIX)


def test_missing_key_means_no_lister_and_no_second_warning(monkeypatch, caplog):
    monkeypatch.delenv(HENRIK_KEY_ENV, raising=False)

    with caplog.at_level("WARNING", logger="winprob.api.app"):
        assert henrik_lister() is None

    assert caplog.text == ""


def test_configured_key_gives_the_recent_matches_lookup_of_a_henrik_source(
    monkeypatch,
):
    monkeypatch.setenv(HENRIK_KEY_ENV, "secret-key")

    lister = henrik_lister()

    assert isinstance(lister, MethodType)
    assert isinstance(lister.__self__, HenrikMatchSource)
    assert lister.__func__ is HenrikMatchSource.recent_matches


def test_openapi_takes_the_riot_id_in_a_body_and_never_in_the_path():
    paths = create_app(CountingLoader(), GAMES).openapi()["paths"]
    operation = paths[RECENT_PATH]["post"]

    assert not [path for path in paths if "{name}" in path or "{tag}" in path]
    assert operation["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/RecentMatchesRequest"
    }
    assert operation["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/RecentMatchesResponse"
    }
    assert {"404", "503", "422"} <= set(operation["responses"])


def test_openapi_describes_the_valorant_job_by_a_uuid_answered_with_a_pending_job():
    spec = create_app(CountingLoader(), GAMES).openapi()
    operation = spec["paths"]["/api/jobs/valorant"]["post"]

    assert (
        spec["components"]["schemas"]["ValorantJobRequest"]["properties"]["match_id"][
            "format"
        ]
        == "uuid"
    )
    assert "503" in operation["responses"]
    assert operation["responses"]["202"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/PendingJob"
    }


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


def test_corpus_report_names_its_game_as_the_source():
    with client_for(serving()) as client:
        response = client.get("/api/games/cs2/12/report")

    assert Report.model_validate_json(response.content).source == CorpusSource(
        game_id=12
    )


def test_corpus_report_carries_the_artifact_id_of_its_game():
    with client_for(serving()) as client:
        model = client.get("/api/games/cs2/12/report").json()["model"]

    assert model["artifact_id"] == ARTIFACT_ID


def test_report_is_stamped_with_a_utc_creation_time_taken_at_build():
    before = datetime.now(UTC)
    with client_for(serving()) as client:
        response = client.get("/api/games/cs2/12/report")
    report = Report.model_validate_json(response.content)

    assert before <= report.created_at <= datetime.now(UTC)


def test_upload_report_names_the_sha256_of_the_uploaded_bytes(tmp_path):
    with TestClient(upload_app(FakeAdapter(), tmp_path)) as client:
        job_id = client.post("/api/jobs/cs2", content=b"demo").json()["job_id"]
        finished_job(client.app, job_id)
        report = report_of(client, job_id)

    assert report.source == Cs2DemoSource(sha256=hashlib.sha256(b"demo").hexdigest())


def test_uploaded_corpus_demo_keeps_the_demo_source_not_the_corpus_one(tmp_path):
    corpus_files = {hashlib.sha256(b"corpus demo").hexdigest(): ENTRY.match_id}
    app = upload_app(FakeAdapter(), tmp_path, corpus_files=corpus_files)

    with TestClient(app) as client:
        job_id = client.post("/api/jobs/cs2", content=b"corpus demo").json()["job_id"]
        finished_job(client.app, job_id)
        report = report_of(client, job_id)

    assert report.model.routing == "out_of_fold"
    assert report.source == Cs2DemoSource(
        sha256=hashlib.sha256(b"corpus demo").hexdigest()
    )


def test_valorant_report_names_the_normalized_match_id_as_the_source():
    with TestClient(valorant_app()) as client:
        _, job = submit_valorant(client, NEW_UUID.upper())
        report = report_of(client, job.job_id)

    assert report.source == ValorantMatchSource(match_id=NEW_UUID)


def test_game_model_endpoint_returns_the_artifact_id_of_that_game():
    with client_for(serving()) as client:
        response = client.get("/api/games/cs2/model")

    assert response.status_code == 200
    assert response.json() == {"game": "cs2", "artifact_id": ARTIFACT_ID}


def test_game_model_endpoint_of_an_unknown_game_is_a_bad_request():
    with client_for(serving()) as client:
        assert client.get("/api/games/dota/model").status_code == 422


def test_loaded_game_artifact_id_covers_the_models_snapshots_and_events_of_its_defaults(
    monkeypatch, tmp_path
):
    models = tmp_path / "models"
    models.mkdir()
    (models / "fold_0.pt").write_bytes(b"fold")
    snapshots = tmp_path / "snapshots.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(snapshots)
    events = tmp_path / "events.parquet"
    pd.DataFrame({"b": [2]}).to_parquet(events)
    paths = replace(defaults("cs2"), models=models, snapshots=snapshots, events=events)
    monkeypatch.setattr("winprob.api.app.load_fold_router", lambda *args: "router")
    monkeypatch.setattr("winprob.api.app.compute_serving_stats", lambda *args: "stats")
    monkeypatch.setattr("winprob.api.app.manifest_entries", lambda game: [ENTRY])
    monkeypatch.setattr("winprob.api.app.game_adapter", lambda game: FakeAdapter())

    loaded = load_game("cs2", paths)

    assert loaded.artifact_id == compute_artifact_id(models, snapshots, events)


class MissingSource:
    def parse(self, source: str, match_id: int, game_id: int) -> ParsedGame:
        raise FileNotFoundError(source)


def scored_corpus_report() -> Report:
    with client_for(serving()) as client:
        return Report.model_validate_json(
            client.get("/api/games/cs2/12/report").content
        )


def test_corpus_game_without_its_demo_is_served_from_its_showcase():
    stored = scored_corpus_report()
    cs2 = replace(serving(MissingSource()), showcase={ENTRY.game_id: stored})
    with client_for(cs2) as client:
        response = client.get("/api/games/cs2/12/report")

    assert response.status_code == 200
    assert Report.model_validate_json(response.content) == stored


def test_corpus_game_with_its_demo_is_parsed_even_when_a_showcase_exists():
    adapter = FakeAdapter()
    stored = scored_corpus_report()
    cs2 = replace(serving(adapter), showcase={ENTRY.game_id: stored})
    with client_for(cs2) as client:
        client.get("/api/games/cs2/12/report")

    assert adapter.calls == [(ENTRY.source, ENTRY.match_id, ENTRY.game_id)]


def test_corpus_game_without_its_demo_or_a_showcase_is_a_server_error():
    with client_for(serving(MissingSource()), raise_server_exceptions=False) as client:
        response = client.get("/api/games/cs2/12/report")

    assert response.status_code == 500
