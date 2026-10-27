from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
from demoparser2 import DemoParser

from winprob.adapters.cs2.constants import (
    CLAN_COLUMNS,
    DEMO_EVENTS,
    TICK_COLUMNS,
    TICKRATE,
)
from winprob.adapters.cs2.validation import verify_demo_header
from winprob.errors import InputRejected


class DemoUnreadable(InputRejected):
    pass


@dataclass(frozen=True)
class DemoFrames:
    ticks: pd.DataFrame
    round_start: pd.DataFrame
    round_freeze_end: pd.DataFrame
    round_end: pd.DataFrame
    player_death: pd.DataFrame
    bomb_planted: pd.DataFrame
    bomb_defused: pd.DataFrame
    bomb_exploded: pd.DataFrame
    match_start: pd.DataFrame
    clans: pd.DataFrame


def _first_tick(frame: pd.DataFrame) -> int | None:
    return int(frame.iloc[0]["tick"]) if not frame.empty else None


@dataclass(frozen=True)
class RoundFrames:
    ticks: pd.DataFrame
    deaths: pd.DataFrame
    plants: pd.DataFrame
    defuses: pd.DataFrame
    explosions: pd.DataFrame

    @property
    def plant_tick(self) -> int | None:
        return _first_tick(self.plants)

    @property
    def defuse_tick(self) -> int | None:
        return _first_tick(self.defuses)

    @property
    def explode_tick(self) -> int | None:
        return _first_tick(self.explosions)


def _read[T](parse: Callable[[], T]) -> T:
    """Wraps parser calls only, so a bug in code never reads as bad input."""
    try:
        return parse()
    except Exception as error:
        raise DemoUnreadable(f"Demo could not be parsed: {error}") from error


def load_demo_frames(demo_path: str) -> DemoFrames:
    verify_demo_header(demo_path)
    parser = DemoParser(demo_path)

    ticks = _read(lambda: parser.parse_ticks(list(TICK_COLUMNS)))
    events = dict(_read(lambda: parser.parse_events(list(DEMO_EVENTS))))

    def frame(event_type: str) -> pd.DataFrame:
        return events.get(event_type, pd.DataFrame())

    freeze_end_ticks = [int(tick) for tick in frame("round_freeze_end").get("tick", [])]
    clans = pd.DataFrame()
    if freeze_end_ticks:
        clans = _read(
            lambda: parser.parse_ticks(list(CLAN_COLUMNS), ticks=freeze_end_ticks)
        )

    return DemoFrames(
        ticks=ticks,
        round_start=frame("round_start"),
        round_freeze_end=frame("round_freeze_end"),
        round_end=frame("round_end"),
        player_death=frame("player_death"),
        bomb_planted=frame("bomb_planted"),
        bomb_defused=frame("bomb_defused"),
        bomb_exploded=frame("bomb_exploded"),
        match_start=frame("round_announce_match_start"),
        clans=clans,
    )


def time_ms(current_tick: int, start_tick: int) -> int:
    return int(((current_tick - start_tick) * 1000) / TICKRATE)


def filter_by_tick(df: pd.DataFrame, start_tick: int, end_tick: int) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["tick"] >= start_tick) & (df["tick"] <= end_tick)]


def slice_round(
    frames: DemoFrames,
    freeze_end_tick: int,
    end_tick: int,
) -> RoundFrames:
    return RoundFrames(
        ticks=filter_by_tick(frames.ticks, freeze_end_tick, end_tick),
        deaths=filter_by_tick(frames.player_death, freeze_end_tick, end_tick),
        plants=filter_by_tick(frames.bomb_planted, freeze_end_tick, end_tick),
        defuses=filter_by_tick(frames.bomb_defused, freeze_end_tick, end_tick),
        explosions=filter_by_tick(frames.bomb_exploded, freeze_end_tick, end_tick),
    )
