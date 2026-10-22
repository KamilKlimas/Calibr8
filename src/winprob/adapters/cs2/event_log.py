from dataclasses import dataclass
from typing import cast

import pandas as pd

from winprob.adapters.cs2.constants import CANONICAL_SIDE_BY_TEAM, SIDE_BY_TEAM
from winprob.adapters.cs2.frames import time_ms
from winprob.adapters.cs2.rounds import RoundContext
from winprob.core.events import EventType, RoundEvent, Side
from winprob.errors import EngineError, InputRejected


class SideMappingFailed(InputRejected):
    pass


@dataclass(frozen=True)
class EventAnomaly:
    id_match: int
    id_game: int
    id_round: int
    tick: int
    round_time_ms: int
    event_type: object
    reason: str


class AnomalousEvents(EngineError):
    def __init__(self, message: str, anomalies: list[EventAnomaly]) -> None:
        super().__init__(message)
        self.anomalies = anomalies


def build_side_map(
    round_ticks: pd.DataFrame,
    real_players: set[str],
) -> dict[str, Side]:
    """Maps steamid to side for one game. Keys are str, not the parser's uint64."""
    players = round_ticks[
        (round_ticks["is_coach_team"] == 0)
        & (round_ticks["steamid"].astype(str).isin(real_players))
    ].copy()

    players["steamid"] = players["steamid"].astype(str)

    team_counts_by_player = players.groupby("steamid")["team_num"].nunique()
    if (team_counts_by_player > 1).any():
        bad_players = team_counts_by_player[team_counts_by_player > 1]
        raise SideMappingFailed(
            f"Players assigned to multiple teams: {bad_players.to_dict()}"
        )

    player_side = (
        players.groupby("steamid")["team_num"]
        .first()
        .map(SIDE_BY_TEAM)
        .map(CANONICAL_SIDE_BY_TEAM)
    )

    if player_side.isna().any():
        raise SideMappingFailed(
            "Some players have no side mapping: "
            f"{player_side[player_side.isna()].index.tolist()}"
        )

    return cast(dict[str, Side], player_side.to_dict())


def _get_steamid(row: pd.Series, col: str) -> str | None:
    val = row.get(col)
    if pd.isna(val) or val == "":
        return None
    return str(val)


def _anomaly(
    row: pd.Series,
    context: RoundContext,
    round_time_ms: int,
    reason: str,
) -> EventAnomaly:
    return EventAnomaly(
        id_match=context.match_id,
        id_game=context.game_id,
        id_round=context.id_round,
        tick=row["tick"],
        round_time_ms=round_time_ms,
        event_type=row.get("event_type"),
        reason=reason,
    )


def canonical_event(row: pd.Series) -> tuple[EventType, str | None, str | None] | None:
    """(type, actor id, victim id), or None for a type the adapter does not model."""
    match row.get("event_type"):
        case "player_death":
            actor = _get_steamid(row, "attacker_steamid")
            victim = _get_steamid(row, "user_steamid")
            kind = EventType.KILL if actor else EventType.DEATH_NO_ACTOR
            return kind, actor, victim
        case "bomb_planted":
            return EventType.PLANT, _get_steamid(row, "user_steamid"), None
        case "bomb_defused":
            return EventType.DEFUSE, _get_steamid(row, "user_steamid"), None
        case "bomb_exploded":
            return EventType.EXPLODE, None, None
        case _:
            return None


def emit_events(
    round_events: pd.DataFrame,
    context: RoundContext,
    step_dict_by_tick: dict[int, int],
    player_side_map: dict[str, Side],
) -> list[RoundEvent]:
    events: list[RoundEvent] = []
    anomalies: list[EventAnomaly] = []

    for _, row in round_events.iterrows():
        tick = row["tick"]
        round_time_ms = time_ms(tick, context.freeze_end_tick)

        if tick not in step_dict_by_tick:
            reason = "tick not in step_dict_by_tick"
            anomalies.append(_anomaly(row, context, round_time_ms, reason))
            continue

        canonical = canonical_event(row)
        if canonical is None:
            reason = f"unknown event_type: {row.get('event_type')}"
            anomalies.append(_anomaly(row, context, round_time_ms, reason))
            continue

        event_type, actor, victim = canonical

        actor_side = None
        if actor:
            if actor not in player_side_map:
                reason = f"actor {actor} missing in player_side_map"
                anomalies.append(_anomaly(row, context, round_time_ms, reason))
                continue
            actor_side = player_side_map[actor]

        events.append(
            RoundEvent(
                id_match=context.match_id,
                id_round=context.id_round,
                id_game=context.game_id,
                round_time_ms=round_time_ms,
                r_step_idx=step_dict_by_tick[tick],
                event_type=event_type,
                actor_id=actor,
                victim_id=victim,
                actor_side=actor_side,
            )
        )

    if anomalies:
        reasons = sorted({anomaly.reason.split(":")[0] for anomaly in anomalies})
        raise AnomalousEvents(
            f"{context.label} {len(anomalies)} anomalous events. Reasons: {reasons}",
            anomalies,
        )

    return events
