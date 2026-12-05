import logging
import os
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from starlette.routing import Match

from winprob.adapters.valorant.fetch import HenrikMatchSource, RecentMatches
from winprob.api.frontend import FrontendFiles
from winprob.api.jobs import Job, JobStore, PendingJob
from winprob.api.runner import JobRunner
from winprob.api.uploads import (
    MAX_UPLOAD_BYTES,
    SavedUpload,
    UploadStorageFull,
    UploadTooLarge,
    clear_uploads,
    save_upload,
    size_label,
)
from winprob.bundle import load_showcase
from winprob.core.ports import MatchAdapter, ParsedGame
from winprob.corpus import ManifestEntry
from winprob.demo_hashes import read_demo_hashes
from winprob.errors import InputRejected, UpstreamUnavailable
from winprob.games import GAMES, GameDefaults, game_adapter, manifest_entries
from winprob.paths import UPLOADS_DIR, WEB_DIST_DIR
from winprob.report.build import build_report
from winprob.report.routing import FoldRouter, Route, load_fold_router
from winprob.report.sanity import check_end_agreement
from winprob.report.schema import (
    ARTIFACT_ID_PATTERN,
    CorpusSource,
    Cs2DemoSource,
    GameName,
    Report,
    ReportSource,
    ValorantMatchSource,
)
from winprob.report.serving import ServingStats, compute_serving_stats
from winprob.seq.artifacts import compute_artifact_id

logger = logging.getLogger(__name__)

UPLOAD_ID = 1
"""Only labels the parse: a job is routed by its source's identity, never by this id."""

HENRIK_KEY_ENV = "HENRIK_API_KEY"

MatchFetcher = Callable[[str], None]
MatchLister = Callable[[str, str], RecentMatches]

NO_VALORANT_KEY = "This server has no Valorant data source key."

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
    artifact_id: str
    corpus_files: Mapping[str, int] = field(default_factory=dict[str, int])
    showcase: Mapping[int, Report] = field(default_factory=dict[int, Report])


def load_game(game: GameName, defaults: GameDefaults) -> GameServing:
    corpus = pd.read_parquet(defaults.snapshots)
    router = load_fold_router(defaults.models, corpus)
    stats = compute_serving_stats(corpus, pd.read_parquet(defaults.events), router)
    entries = manifest_entries(game)
    artifact_id = compute_artifact_id(
        defaults.models, defaults.snapshots, defaults.events
    )
    return GameServing(
        adapter=game_adapter(game),
        entries={entry.game_id: entry for entry in entries},
        router=router,
        stats=stats,
        artifact_id=artifact_id,
        corpus_files=(
            read_demo_hashes(defaults.demo_hashes, entries)
            if defaults.demo_hashes
            else {}
        ),
        showcase=load_showcase(defaults.showcase, game, artifact_id),
    )


def scored_report(
    game: GameName,
    serving: GameServing,
    route: Route,
    parsed: ParsedGame,
    source: ReportSource,
) -> Report:
    report = build_report(
        game,
        parsed,
        route.predictor,
        serving.stats.provenance(route, serving.artifact_id),
        serving.stats.threshold,
        source,
        datetime.now(UTC),
    )
    check_end_agreement(report)
    return report


def corpus_report(game: GameName, serving: GameServing, entry: ManifestEntry) -> Report:
    route = serving.router.route(entry.match_id)
    try:
        parsed = serving.adapter.parse(entry.source, entry.match_id, entry.game_id)
    except FileNotFoundError:
        stored = serving.showcase.get(entry.game_id)
        if stored is None:
            raise
        return stored
    return scored_report(
        game, serving, route, parsed, CorpusSource(game_id=entry.game_id)
    )


def upload_report(game: GameName, serving: GameServing, upload: SavedUpload) -> Report:
    try:
        route = serving.router.route(serving.corpus_files.get(upload.sha256))
        parsed = serving.adapter.parse(str(upload.path), UPLOAD_ID, UPLOAD_ID)
        source = Cs2DemoSource(sha256=upload.sha256)
        return scored_report(game, serving, route, parsed, source)
    finally:
        upload.path.unlink(missing_ok=True)


def valorant_report(
    serving: GameServing, fetch_match: MatchFetcher, match_uuid: str
) -> Report:
    fetch_match(match_uuid)
    corpus_match = next(
        (e.match_id for e in serving.entries.values() if e.source == match_uuid), None
    )
    route = serving.router.route(corpus_match)
    parsed = serving.adapter.parse(match_uuid, UPLOAD_ID, UPLOAD_ID)
    source = ValorantMatchSource(match_id=match_uuid)
    return scored_report("valorant", serving, route, parsed, source)


def henrik_fetcher() -> MatchFetcher | None:
    """Only Valorant needs the key, so a missing one must not stop the server."""
    key = os.environ.get(HENRIK_KEY_ENV)
    if not key:
        logger.warning(
            "%s is not set: Valorant jobs and player lookups answer 503.",
            HENRIK_KEY_ENV,
        )
        return None
    return HenrikMatchSource(key, GAMES["valorant"].sources).ensure_cached


def henrik_lister() -> MatchLister | None:
    """Stays silent about a missing key because henrik_fetcher already warned."""
    key = os.environ.get(HENRIK_KEY_ENV)
    if not key:
        return None
    return HenrikMatchSource(key, GAMES["valorant"].sources).recent_matches


class Ping(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )

    status: Literal["ok"] = "ok"


class UploadLimit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_bytes: int
    label: str


class GameModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )

    game: GameName
    artifact_id: str = Field(pattern=ARTIFACT_ID_PATTERN)


class ValorantJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    match_id: UUID


class RecentMatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    match_id: UUID
    map: str
    queue: str | None
    started_at: datetime
    region: str
    agent: str
    won: bool
    rounds_won: int
    rounds_lost: int


class RecentMatchesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=3, max_length=16)
    tag: str = Field(min_length=3, max_length=5)


class RecentMatchesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    games_checked: int
    matches: list[RecentMatchItem]


api = APIRouter(prefix="/api")


@api.get("/ping")
async def ping() -> Ping:
    return Ping()


@api.get("/upload-limit")
async def get_upload_limit(request: Request) -> UploadLimit:
    """A browser reports a 413 sent mid-transfer as a broken connection."""
    limit: int = request.app.state.max_upload_bytes
    return UploadLimit(max_bytes=limit, label=size_label(limit))


@api.get("/games/{game}/model")
def get_game_model(game: GameName, request: Request) -> GameModel:
    serving: GameServing = request.app.state.games[game]
    return GameModel(game=game, artifact_id=serving.artifact_id)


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
    responses={
        413: {"description": "The file is over the upload limit."},
        507: {"description": "The server has no disk space left for the file."},
    },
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
    except UploadStorageFull as error:
        logger.error("Upload refused: %s", error.__cause__)
        raise HTTPException(507, str(error)) from error
    serving: GameServing = state.games["cs2"]
    runner: JobRunner = state.runner
    return runner.submit("cs2", lambda: upload_report("cs2", serving, upload))


@api.post(
    "/jobs/valorant",
    status_code=202,
    responses={503: {"description": "This server has no Valorant data source key."}},
)
def submit_valorant_job(body: ValorantJobRequest, request: Request) -> PendingJob:
    state = request.app.state
    fetch_match: MatchFetcher | None = state.fetch_match
    if fetch_match is None:
        raise HTTPException(503, NO_VALORANT_KEY)
    serving: GameServing = state.games["valorant"]
    runner: JobRunner = state.runner
    match_uuid = str(body.match_id)
    return runner.submit(
        "valorant", lambda: valorant_report(serving, fetch_match, match_uuid)
    )


@api.post(
    "/valorant/recent-matches",
    responses={
        404: {"description": "The player was not found."},
        503: {"description": "No Valorant data source key, or the source failed."},
    },
)
def post_recent_matches(
    body: RecentMatchesRequest, request: Request
) -> RecentMatchesResponse:
    """A read, but POST keeps the Riot ID out of URLs and so out of access logs."""
    list_matches: MatchLister | None = request.app.state.list_matches
    if list_matches is None:
        raise HTTPException(503, NO_VALORANT_KEY)
    try:
        recent = list_matches(body.name, body.tag)
    except InputRejected as error:
        raise HTTPException(404, str(error)) from error
    except UpstreamUnavailable as error:
        raise HTTPException(503, str(error)) from error
    return RecentMatchesResponse(
        games_checked=recent.games_checked,
        matches=[
            RecentMatchItem(
                match_id=UUID(m.match_id),
                map=m.map_name,
                queue=m.queue,
                started_at=m.started_at,
                region=m.region,
                agent=m.agent,
                won=m.won,
                rounds_won=m.rounds_won,
                rounds_lost=m.rounds_lost,
            )
            for m in recent.matches
        ],
    )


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


@api.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    include_in_schema=False,
)
async def unknown_api_path(request: Request) -> None:
    """Unknown /api paths are 404 for every method, not the static mount's 405."""
    for route in api.routes:
        if not isinstance(route, APIRoute):
            continue
        if route.matches(request.scope)[0] == Match.PARTIAL:
            allowed = ", ".join(sorted(route.methods or ()))
            raise HTTPException(405, "Method Not Allowed", {"Allow": allowed})
    raise HTTPException(404)


def create_app(
    load: Callable[[GameName, GameDefaults], GameServing] = load_game,
    games: Mapping[GameName, GameDefaults] = GAMES,
    uploads_dir: Path = UPLOADS_DIR,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    make_fetcher: Callable[[], MatchFetcher | None] = henrik_fetcher,
    make_match_lister: Callable[[], MatchLister | None] = henrik_lister,
    web_dist_dir: Path = WEB_DIST_DIR,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        clear_uploads(uploads_dir)
        loaded: dict[GameName, GameServing] = {}
        app.state.games = loaded
        for name, defaults in games.items():
            loaded[name] = serving = load(name, defaults)
            logger.info(
                "Loaded %s: %d corpus games, folds %s, highlight threshold %.4f",
                name,
                len(serving.entries),
                sorted(serving.router.predictors),
                serving.stats.threshold.value,
            )
        app.state.fetch_match = make_fetcher()
        app.state.list_matches = make_match_lister()
        app.state.jobs = JobStore()
        app.state.runner = JobRunner(app.state.jobs)
        try:
            yield
        finally:
            app.state.runner.shutdown()

    app = FastAPI(title="Calibr8", lifespan=lifespan)
    app.state.uploads_dir = uploads_dir
    app.state.max_upload_bytes = max_upload_bytes
    app.include_router(api)
    # Mounted last: a mount at "/" would shadow every route added after it.
    if web_dist_dir.is_dir():
        app.mount("/", FrontendFiles(directory=web_dist_dir, html=True), name="web")
    return app
