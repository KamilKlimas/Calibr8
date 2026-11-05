import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from winprob.api.jobs import JobStore
from winprob.api.runner import JobRunner
from winprob.core.ports import MatchAdapter
from winprob.corpus import ManifestEntry
from winprob.games import GAMES, GameDefaults, game_adapter, manifest_entries
from winprob.report.build import build_report
from winprob.report.routing import FoldRouter, load_fold_router
from winprob.report.sanity import check_end_agreement
from winprob.report.schema import GameName, Report
from winprob.report.serving import ServingStats, compute_serving_stats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GameServing:
    """Everything a report needs about its model, loaded once at startup."""

    adapter: MatchAdapter
    entries: Mapping[int, ManifestEntry]
    router: FoldRouter
    stats: ServingStats


def load_game(game: GameName, defaults: GameDefaults) -> GameServing:
    corpus = pd.read_parquet(defaults.snapshots)
    router = load_fold_router(defaults.models, corpus)
    stats = compute_serving_stats(corpus, pd.read_parquet(defaults.events), router)
    return GameServing(
        adapter=game_adapter(game),
        entries={entry.game_id: entry for entry in manifest_entries(game)},
        router=router,
        stats=stats,
    )


def corpus_report(game: GameName, serving: GameServing, entry: ManifestEntry) -> Report:
    route = serving.router.route(entry.match_id)
    report = build_report(
        game,
        serving.adapter.parse(entry.source, entry.match_id, entry.game_id),
        route.predictor,
        serving.stats.provenance(route),
        serving.stats.threshold,
    )
    check_end_agreement(report)
    return report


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


def create_app(
    load: Callable[[GameName, GameDefaults], GameServing] = load_game,
    games: Mapping[GameName, GameDefaults] = GAMES,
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
    app.include_router(api)
    return app
