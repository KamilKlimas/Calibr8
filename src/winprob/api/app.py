import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from winprob.api.jobs import Job, JobStore, PendingJob
from winprob.api.runner import JobRunner
from winprob.api.uploads import (
    MAX_UPLOAD_BYTES,
    SavedUpload,
    UploadTooLarge,
    save_upload,
)
from winprob.core.ports import MatchAdapter, ParsedGame
from winprob.corpus import ManifestEntry
from winprob.demo_hashes import read_demo_hashes
from winprob.games import GAMES, GameDefaults, game_adapter, manifest_entries
from winprob.paths import UPLOADS_DIR
from winprob.report.build import build_report
from winprob.report.routing import FoldRouter, Route, load_fold_router
from winprob.report.sanity import check_end_agreement
from winprob.report.schema import GameName, Report
from winprob.report.serving import ServingStats, compute_serving_stats

logger = logging.getLogger(__name__)

UPLOAD_ID = 1
"""Only labels the parse: an upload is routed by its file hash, never by this id."""

DEMO_REQUEST_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "application/octet-stream": {
                "schema": {"type": "string", "format": "binary"}
            }
        },
    }
}


@dataclass(frozen=True)
class GameServing:
    """Everything a report needs about its model, loaded once at startup."""

    adapter: MatchAdapter
    entries: Mapping[int, ManifestEntry]
    router: FoldRouter
    stats: ServingStats
    corpus_files: Mapping[str, int] = field(default_factory=dict)


def load_game(game: GameName, defaults: GameDefaults) -> GameServing:
    corpus = pd.read_parquet(defaults.snapshots)
    router = load_fold_router(defaults.models, corpus)
    stats = compute_serving_stats(corpus, pd.read_parquet(defaults.events), router)
    entries = manifest_entries(game)
    return GameServing(
        adapter=game_adapter(game),
        entries={entry.game_id: entry for entry in entries},
        router=router,
        stats=stats,
        corpus_files=(
            read_demo_hashes(defaults.demo_hashes, entries)
            if defaults.demo_hashes
            else {}
        ),
    )


def scored_report(
    game: GameName, serving: GameServing, route: Route, parsed: ParsedGame
) -> Report:
    report = build_report(
        game,
        parsed,
        route.predictor,
        serving.stats.provenance(route),
        serving.stats.threshold,
    )
    check_end_agreement(report)
    return report


def corpus_report(game: GameName, serving: GameServing, entry: ManifestEntry) -> Report:
    route = serving.router.route(entry.match_id)
    parsed = serving.adapter.parse(entry.source, entry.match_id, entry.game_id)
    return scored_report(game, serving, route, parsed)


def upload_report(game: GameName, serving: GameServing, upload: SavedUpload) -> Report:
    route = serving.router.route(serving.corpus_files.get(upload.sha256))
    parsed = serving.adapter.parse(str(upload.path), UPLOAD_ID, UPLOAD_ID)
    return scored_report(game, serving, route, parsed)


class Ping(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )

    status: Literal["ok"] = "ok"


api = APIRouter(prefix="/api")


@api.get("/ping")
async def ping() -> Ping:
    return Ping()


@api.get("/games/{game}/{game_id}/report")
def get_corpus_report(game: GameName, game_id: int, request: Request) -> Report:
    serving: GameServing = request.app.state.games[game]
    entry = serving.entries.get(game_id)
    if entry is None:
        raise HTTPException(404, f"Game {game_id} is not in the {game} corpus.")
    runner: JobRunner = request.app.state.runner
    return runner.run(lambda: corpus_report(game, serving, entry))


@api.post(
    "/jobs/cs2",
    status_code=202,
    responses={413: {"description": "The file is over the upload limit."}},
    openapi_extra=DEMO_REQUEST_BODY,
)
async def submit_cs2_job(request: Request) -> PendingJob:
    state = request.app.state
    try:
        upload = await save_upload(
            request.stream(), state.uploads_dir, state.max_upload_bytes
        )
    except UploadTooLarge as error:
        raise HTTPException(413, str(error)) from error
    serving: GameServing = state.games["cs2"]
    runner: JobRunner = state.runner
    return runner.submit("cs2", lambda: upload_report("cs2", serving, upload))


@api.get(
    "/jobs/{job_id}",
    responses={404: {"description": "The job does not exist or has expired."}},
)
def get_job(job_id: str, request: Request) -> Job:
    store: JobStore = request.app.state.jobs
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} does not exist or has expired.")
    return job


@api.get(
    "/jobs/{job_id}/report",
    responses={404: {"description": "The job has no report."}},
)
def get_job_report(job_id: str, request: Request) -> Report:
    store: JobStore = request.app.state.jobs
    report = store.report(job_id)
    if report is None:
        raise HTTPException(404, f"Job {job_id} has no report.")
    return report


def create_app(
    load: Callable[[GameName, GameDefaults], GameServing] = load_game,
    games: Mapping[GameName, GameDefaults] = GAMES,
    uploads_dir: Path = UPLOADS_DIR,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.games = {}
        for name, defaults in games.items():
            app.state.games[name] = serving = load(name, defaults)
            logger.info(
                "Loaded %s: %d corpus games, folds %s, highlight threshold %.4f",
                name,
                len(serving.entries),
                sorted(serving.router.predictors),
                serving.stats.threshold.value,
            )
        app.state.jobs = JobStore()
        app.state.runner = JobRunner(app.state.jobs)
        try:
            yield
        finally:
            app.state.runner.shutdown()

    app = FastAPI(title="WinProb", lifespan=lifespan)
    app.state.uploads_dir = uploads_dir
    app.state.max_upload_bytes = max_upload_bytes
    app.include_router(api)
    return app
