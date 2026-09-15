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
    ) -> tuple[list[RoundSnapshot], list[RoundEvent]]: ...


@runtime_checkable
class WinProbModel(Protocol):
    def predict_round(self, round_df: pd.DataFrame) -> np.ndarray: ...
