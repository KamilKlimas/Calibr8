import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from winprob.adapters.cs2.constants import MAX_ROUND_SEC, TICKRATE
from winprob.adapters.cs2.frames import RoundFrames, time_ms
from winprob.core.state import RoundSnapshot
from winprob.errors import InputRejected

logger = logging.getLogger(__name__)


class UnexpectedWinner(InputRejected):
    pass


@dataclass(frozen=True)
class RoundContext:
    match_id: int
    game_id: int
    id_round: int
    freeze_end_tick: int
    end_tick: int
    attackers_won: bool
    label: str

    @classmethod
    def from_bounds(
        cls,
        bounds: dict[str, Any],
        *,
        match_id: int,
        game_id: int,
        label: str,
    ) -> "RoundContext":
        return cls(
            match_id=match_id,
            game_id=game_id,
            id_round=bounds["id_round"],
            freeze_end_tick=bounds["freeze_end_tick"],
            end_tick=bounds["end_tick"],
            attackers_won=bounds["winner"] == "T",
            label=label,
        )


@dataclass
class RejectionReport:
    deaths_without_victim: int = 0
    missing_freeze_end: list[tuple[int, int]] = field(default_factory=list)
    multiple_freeze_end_candidates: int = 0
    empty_ticks: list[tuple[int, int]] = field(default_factory=list)
    too_long: list[tuple[int, int]] = field(default_factory=list)
    non_monotonic: list[tuple[int, int]] = field(default_factory=list)

    def log(self, label: str) -> None:
        if self.missing_freeze_end:
            logger.info(
                f"{label} Rejected (missing round_freeze_end): "
                f"{self.missing_freeze_end}"
            )
        if self.multiple_freeze_end_candidates:
            logger.info(
                f"{label} Rounds with multiple round_freeze_end candidates: "
                f"{self.multiple_freeze_end_candidates}"
            )
        if self.empty_ticks:
            logger.info(f"{label} Rejected (tick): {self.empty_ticks}")
        if self.non_monotonic:
            logger.info(f"{label} Rejected (mono): {self.non_monotonic}")
        if self.too_long:
            logger.info(f"{label} Time rejected: {self.too_long}")


def get_round_bounds(
    df_round_start: pd.DataFrame,
    df_round_freeze_end: pd.DataFrame,
    df_round_end: pd.DataFrame,
    match_start_tick: int | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]], int]:
    """Round bounds, rounds lacking a freeze end, and how many had several.

    `id_round` counts `round_start` events, not the round number the game shows.
    """

    bounds = []
    missing_freeze_end_rounds = []
    multiple_freeze_end_rounds = 0

    for _, end_row in df_round_end.iterrows():
        end_tick = int(end_row["tick"])
        starts_before = df_round_start[df_round_start["tick"] < end_tick]
        winner = end_row["winner"]

        if starts_before.empty or pd.isna(winner):
            continue

        if winner not in ("T", "CT"):
            raise UnexpectedWinner(f"Unexpected winner value: {winner}")

        start_tick = int(starts_before.iloc[-1]["tick"])
        id_round = len(starts_before)

        freeze_end_candidates = df_round_freeze_end[
            (df_round_freeze_end["tick"] > start_tick)
            & (df_round_freeze_end["tick"] < end_tick)
        ]

        if freeze_end_candidates.empty:
            missing_freeze_end_rounds.append((id_round, start_tick))
            continue

        if len(freeze_end_candidates) > 1:
            multiple_freeze_end_rounds += 1

        freeze_end_tick = int(freeze_end_candidates.iloc[0]["tick"])

        bounds.append(
            {
                "id_round": id_round,
                "start_tick": start_tick,
                "freeze_end_tick": freeze_end_tick,
                "end_tick": end_tick,
                "winner": winner,
            }
        )

    if match_start_tick is not None:
        n = len(df_round_start[df_round_start["tick"] < match_start_tick])

        filtered_bounds = []
        for bound in bounds:
            if bound["id_round"] >= n:
                bound["id_round"] -= n - 1
                filtered_bounds.append(bound)

        bounds = filtered_bounds

    return bounds, missing_freeze_end_rounds, multiple_freeze_end_rounds


def is_round_too_long(freeze_end_tick: int, end_tick: int) -> bool:
    return time_ms(end_tick, freeze_end_tick) // 1000 > MAX_ROUND_SEC


def build_sampling_moments(
    freeze_end_tick: int,
    end_tick: int,
    round_frames: RoundFrames,
) -> list[int]:
    second_moments = list(range(int(freeze_end_tick), int(end_tick), TICKRATE))
    event_ticks = round_frames.deaths["tick"].tolist()
    for tick in (
        round_frames.plant_tick,
        round_frames.defuse_tick,
        round_frames.explode_tick,
    ):
        if tick is not None:
            event_ticks.append(tick)
    return sorted(set(second_moments + event_ticks))


def build_round_events(round_frames: RoundFrames) -> pd.DataFrame:
    parts = []
    for frame, event_type in (
        (round_frames.deaths, "player_death"),
        (round_frames.plants, "bomb_planted"),
        (round_frames.defuses, "bomb_defused"),
        (round_frames.explosions, "bomb_exploded"),
    ):
        if not frame.empty:
            tagged = frame.copy()
            tagged["event_type"] = event_type
            parts.append(tagged)

    if not parts:
        return pd.DataFrame(
            columns=["tick", "event_type", "attacker_steamid", "user_steamid"]
        )
    round_events = pd.concat(parts, ignore_index=True)
    round_events["tick"] = round_events["tick"].astype(int)
    return round_events


def has_monotonic_alive_count(snapshots: list[RoundSnapshot]) -> bool:
    for previous, current in zip(snapshots, snapshots[1:], strict=False):
        previous_alive = previous.players_alive_att + previous.players_alive_def
        current_alive = current.players_alive_att + current.players_alive_def

        if current_alive > previous_alive:
            return False

    return True
