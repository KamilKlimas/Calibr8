import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, ConfigDict

from winprob.games import GAMES, GameDefaults
from winprob.report.routing import FoldRouter, load_fold_router
from winprob.report.schema import GameName
from winprob.report.serving import ServingStats, compute_serving_stats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GameServing:
    """Everything a report needs about its model, loaded once at startup."""

    router: FoldRouter
    stats: ServingStats


def load_game(defaults: GameDefaults) -> GameServing:
    corpus = pd.read_parquet(defaults.snapshots)
    router = load_fold_router(defaults.models, corpus)
    stats = compute_serving_stats(corpus, pd.read_parquet(defaults.events), router)
    return GameServing(router=router, stats=stats)


class Ping(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"] = "ok"


api = APIRouter(prefix="/api")


@api.get("/ping")
async def ping() -> Ping:
    return Ping()


def create_app(
    load: Callable[[GameDefaults], GameServing] = load_game,
    games: Mapping[GameName, GameDefaults] = GAMES,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.games = {}
        for name, defaults in games.items():
            app.state.games[name] = serving = load(defaults)
            logger.info(
                "Loaded %s: folds %s, highlight threshold %.4f",
                name,
                sorted(serving.router.predictors),
                serving.stats.threshold.value,
            )
        yield

    app = FastAPI(title="WinProb", lifespan=lifespan)
    app.include_router(api)
    return app
