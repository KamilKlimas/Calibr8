from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from winprob.core.events import RoundEvent
from winprob.core.metadata import GameMetadata
from winprob.core.state import RoundSnapshot
from winprob.errors import EngineError


@dataclass(frozen=True)
class ParsedGame:
    """The canonical schema of one game, and beside it who played."""

    snapshots: list[RoundSnapshot]
    events: list[RoundEvent]
    metadata: GameMetadata

    def __post_init__(self) -> None:
        snapshot_rounds = {snapshot.id_round for snapshot in self.snapshots}
        if snapshot_rounds != set(self.metadata.rounds):
            raise EngineError(
                f"Metadata rounds {sorted(self.metadata.rounds)} "
                f"differ from snapshot rounds {sorted(snapshot_rounds)}."
            )

        parties = {
            party
            for event in self.events
            for party in (event.actor_id, event.victim_id)
            if party is not None
        }
        unknown = parties - self.metadata.players.keys()
        if unknown:
            raise EngineError(f"Event parties missing from players: {sorted(unknown)}")


@runtime_checkable
class MatchAdapter(Protocol):
    def parse(
        self,
        source: str,
        match_id: int,
        game_id: int,
    ) -> ParsedGame:
        """`source` is a demo path for CS2 and a match id for Valorant."""
        ...


@runtime_checkable
class WinProbModel(Protocol):
    def predict_round(self, round_df: pd.DataFrame) -> np.ndarray:
        """One win probability per snapshot, in `r_step_idx` order."""
        ...
