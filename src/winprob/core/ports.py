from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from winprob.core.events import RoundEvent
from winprob.core.state import RoundSnapshot


@runtime_checkable
class MatchAdapter(Protocol):
    def parse(
        self,
        source: str,
        match_id: int,
        game_id: int,
    ) -> tuple[list[RoundSnapshot], list[RoundEvent]]:
        """`source` is a demo path for CS2 and a match id for Valorant."""
        ...


@runtime_checkable
class WinProbModel(Protocol):
    def predict_round(self, round_df: pd.DataFrame) -> np.ndarray:
        """One win probability per snapshot, in `r_step_idx` order."""
        ...
