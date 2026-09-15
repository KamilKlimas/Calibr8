from dataclasses import dataclass

import pandas as pd

from winprob.adapters.cs2.constants import BOMB_TIME_SEC, ROUND_TIME, TICKRATE
from winprob.adapters.cs2.frames import time_ms
from winprob.adapters.cs2.rounds import RoundContext
from winprob.core.state import RoundSnapshot
from winprob.errors import EngineError


class NoPlayersAlive(EngineError):
    pass


class TooManyPlayersAlive(EngineError):
    pass


@dataclass(frozen=True)
class SideTotals:
    alive: int
    equipment: int
    health: int


def side_totals(
    players_at_tick: pd.DataFrame,
    side: str,
    real_players: set[str],
) -> SideTotals:
    alive = players_at_tick[
        (players_at_tick["side"] == side)
        & (players_at_tick["is_alive"])
        & (players_at_tick["is_coach_team"] == 0)
        & (players_at_tick["steamid"].astype(str).isin(real_players))
    ]
    return SideTotals(
        alive=len(alive),
        equipment=int(alive["current_equip_value"].sum()),
        health=int(alive["health"].sum()),
    )


def objective_clock(
    current_tick: int,
    plant_tick: int | None,
    freeze_end_tick: int,
) -> tuple[bool, int, int]:
    """(planted, seconds left before the plant, seconds left after it)."""
    r_sec = time_ms(current_tick, freeze_end_tick) // 1000
    if plant_tick is None or current_tick < plant_tick:
        return False, int(max(0, ROUND_TIME - r_sec)), 0
    plant_r_sec = (plant_tick - freeze_end_tick) // TICKRATE
    return True, 0, int(max(0, BOMB_TIME_SEC - (r_sec - plant_r_sec)))


def verify_alive_counts(
    players_at_tick: pd.DataFrame,
    attackers: SideTotals,
    defenders: SideTotals,
    *,
    tick: int,
    end_tick: int,
    real_players: set[str],
    label: str,
) -> None:
    alive = attackers.alive + defenders.alive
    if alive == 0 and tick < end_tick:
        raise NoPlayersAlive(
            f"{label} No players alive at tick {tick} before round end."
        )
    if alive > 10:
        t_side = players_at_tick[players_at_tick["side"] == "T"]
        columns = ["steamid", "team_num", "is_coach_team", "is_alive"]
        in_real_players = t_side["steamid"].astype(str).isin(real_players).tolist()
        coach_present = int(players_at_tick["is_coach_team"].astype(bool).any())
        raise TooManyPlayersAlive(
            f"{label} {alive} players alive at tick {tick} "
            f"(att: {attackers.alive}, def: {defenders.alive}, "
            f"coach_present: {coach_present}). T side:\n"
            f"{t_side[columns].to_string()}\n"
            f"in real players: {in_real_players}"
        )


def build_round_snapshots(
    round_ticks: pd.DataFrame,
    moments: list[int],
    context: RoundContext,
    *,
    real_players: set[str],
    plant_tick: int | None,
) -> tuple[list[RoundSnapshot], dict[int, int]]:
    snapshots: list[RoundSnapshot] = []
    step_by_tick: dict[int, int] = {}

    for tick in moments:
        players_at_tick = round_ticks[round_ticks["tick"] == tick]
        if players_at_tick.empty:
            continue

        attackers = side_totals(players_at_tick, "T", real_players)
        defenders = side_totals(players_at_tick, "CT", real_players)
        verify_alive_counts(
            players_at_tick,
            attackers,
            defenders,
            tick=tick,
            end_tick=context.end_tick,
            real_players=real_players,
            label=context.label,
        )
        planted, pre_plant, post_plant = objective_clock(
            tick, plant_tick, context.freeze_end_tick
        )
        round_time_ms = time_ms(tick, context.freeze_end_tick)
        step_idx = len(snapshots)

        snapshots.append(
            RoundSnapshot(
                id_match=context.match_id,
                id_round=context.id_round,
                id_game=context.game_id,
                round_time_ms=round_time_ms,
                r_step_idx=step_idx,
                r_sec=int(round_time_ms // 1000),
                players_alive_att=attackers.alive,
                players_alive_def=defenders.alive,
                eq_value_att=attackers.equipment,
                eq_value_def=defenders.equipment,
                objective_planted=planted,
                pre_plant_time_left=pre_plant,
                post_plant_time_left=post_plant,
                attackers_won=context.attackers_won,
                health_att=attackers.health,
                health_def=defenders.health,
            )
        )
        step_by_tick[tick] = step_idx

    return snapshots, step_by_tick
