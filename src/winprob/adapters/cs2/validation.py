import pandas as pd

from winprob.adapters.cs2.constants import BOMB_TIME_SEC, TICKRATE, TICKRATE_TOLERANCE
from winprob.errors import InputRejected


class MatchStartMissing(InputRejected):
    pass


class TickrateMismatch(InputRejected):
    pass


class NoPlayersFound(InputRejected):
    pass


def resolve_match_start_tick(match_start: pd.DataFrame, *, label: str) -> int:
    if match_start.empty:
        raise MatchStartMissing(f"{label} Dropping game (no match_start_tick).")
    return int(match_start["tick"].max())


def verify_tickrate(
    ticks: pd.DataFrame,
    bomb_planted: pd.DataFrame,
    bomb_exploded: pd.DataFrame,
    *,
    label: str,
) -> None:
    unique_ticks = ticks.drop_duplicates(subset=["tick"]).sort_values("tick")
    median_time_diff = unique_ticks["game_time"].diff().median()

    if pd.isna(median_time_diff) or median_time_diff <= 0:
        raise TickrateMismatch(f"{label} can't measure tickrate.")

    measured_tickrate = 1.0 / median_time_diff
    if abs(measured_tickrate - TICKRATE) > TICKRATE_TOLERANCE:
        raise TickrateMismatch(f"{label} Tickrate mismatch:{measured_tickrate:.4f}")

    if bomb_planted.empty or bomb_exploded.empty:
        return

    explode_tick = bomb_exploded.iloc[0]["tick"]
    plants_before = bomb_planted[bomb_planted["tick"] < explode_tick]
    if plants_before.empty:
        return

    plant_tick = plants_before.iloc[-1]["tick"]
    measured = (explode_tick - plant_tick) / BOMB_TIME_SEC
    if abs(measured - TICKRATE) > TICKRATE_TOLERANCE:
        raise TickrateMismatch(f"{label} Tickrate mismatch:{measured}")


def drop_deaths_without_victim(deaths: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if deaths.empty:
        return deaths, 0

    missing_victim = deaths["user_steamid"].isna() | (deaths["user_steamid"] == "")
    missing_count = int(missing_victim.sum())
    if missing_count == 0:
        return deaths, 0
    return deaths[~missing_victim].copy(), missing_count


def collect_real_players(deaths: pd.DataFrame, *, label: str) -> set[str]:
    if deaths.empty:
        raise NoPlayersFound(f"{label} No players found in deaths")
    players = pd.concat([deaths["user_steamid"], deaths["attacker_steamid"]])
    return set(players.unique())
