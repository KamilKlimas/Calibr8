"""Contracts the engine works against, whatever game produced the data."""

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from winprob.core.events import RoundEvent
from winprob.core.state import RoundSnapshot


@runtime_checkable
class MatchAdapter(Protocol):
    """Turns one raw match of one game into the canonical schema.

    `source` is whatever identifies a match for that game: a demo path for CS2, a
    match id for Valorant. Implementations live next to the game they read, and
    never import this module - structural typing is the point.
    """

    def parse(
        self,
        source: str,
        match_id: int,
        game_id: int,
    ) -> tuple[list[RoundSnapshot], list[RoundEvent]]: ...


@runtime_checkable
class WinProbModel(Protocol):
    """Scores one round: a probability per snapshot, in `r_step_idx` order."""

    def predict_round(self, round_df: pd.DataFrame) -> np.ndarray: ...
