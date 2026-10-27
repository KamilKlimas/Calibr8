import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from winprob.adapters.valorant.timeline import (
    ROUND_TIME_SEC,
    SPIKE_TIMER_MS,
    SPIKE_TIMER_SEC,
    AliveState,
    RoundEndUnresolved,
    first_half_attacker,
    first_half_team_attacks,
    reconstruct_alive,
    resolve_round_end,
)
from winprob.core.clock import objective_clock
from winprob.core.events import EventType, RoundEvent, Side
from winprob.core.metadata import GameMetadata, PlayerInfo, RoundInfo, TeamInfo
from winprob.core.ports import ParsedGame
from winprob.core.state import RoundSnapshot
from winprob.errors import EngineError, InputRejected

logger = logging.getLogger(__name__)


class UnexpectedRoster(InputRejected):
    pass


@dataclass(frozen=True)
class RoundContext:
    match_id: int
    game_id: int
    id_round: int
    att_team: str
    def_team: str
    attackers_won: bool
    round_end_ms: int
    plant_ms: int | None


def build_roster(
    payload: dict[str, Any],
) -> tuple[dict[str, int], dict[str, str]]:
    player_map = {}

    for player in payload["players"]:
        puuid = player.get("puuid")
        team_id = player.get("team_id")

        if puuid is None:
            raise UnexpectedRoster("Player without puuid found in roster.")

        if team_id is None:
            raise UnexpectedRoster("Player without team_id found in roster.")

        if puuid in player_map:
            raise UnexpectedRoster(f"Duplicate puuid found: {puuid}")

        player_map[puuid] = team_id

    counter = dict(Counter(player_map.values()))

    if len(counter) != 2:
        raise UnexpectedRoster(
            f"Roster does not contain exactly two teams. Found: {list(counter.keys())}"
        )

    return counter, player_map


def attacking_team(id_round: int, attacker_side: str, teams: set[str]) -> str:
    if first_half_team_attacks(id_round):
        return attacker_side

    other_team = set(teams) - {attacker_side}
    return other_team.pop()


def alive_at(timeline: list[AliveState], t_ms: int) -> AliveState | None:
    last_state = None

    for state in timeline:
        if state.t_ms > t_ms:
            break
        last_state = state

    return last_state


def build_loadouts(round_obj: dict[str, Any]) -> dict[str, int]:
    loadouts = {}
    for s in round_obj["stats"]:
        puuid = s["player"]["puuid"]
        loadouts[puuid] = s["economy"]["loadout_value"]
    return loadouts


def build_round_snapshots(
    round_obj: dict[str, Any],
    context: RoundContext,
    *,
    player_map: dict[str, str],
    timeline: list[AliveState],
    moments: list[int],
) -> list[RoundSnapshot]:
    loadouts = build_loadouts(round_obj)
    snapshots = []

    for idx, moment_ms in enumerate(moments):
        alive_state = alive_at(timeline, moment_ms)

        if alive_state is None:
            raise EngineError(f"Failed to resolve alive state at {moment_ms} ms")

        r_sec = moment_ms // 1000

        eq_value_att = sum(
            loadouts[p]
            for p in alive_state.players
            if player_map[p] == context.att_team
        )
        eq_value_def = sum(
            loadouts[p]
            for p in alive_state.players
            if player_map[p] == context.def_team
        )

        planted, pre_plant, post_plant = objective_clock(
            moment_ms, context.plant_ms, ROUND_TIME_SEC, SPIKE_TIMER_SEC
        )

        snapshot = RoundSnapshot(
            id_match=context.match_id,
            id_game=context.game_id,
            id_round=context.id_round,
            round_time_ms=moment_ms,
            r_sec=r_sec,
            r_step_idx=idx,
            players_alive_att=alive_state.counts[context.att_team],
            players_alive_def=alive_state.counts[context.def_team],
            attackers_won=context.attackers_won,
            health_att=0,
            health_def=0,
            eq_value_att=eq_value_att,
            eq_value_def=eq_value_def,
            pre_plant_time_left=pre_plant,
            post_plant_time_left=post_plant,
            objective_planted=planted,
        )
        snapshots.append(snapshot)

    return snapshots


def build_round(
    round_obj: dict[str, Any],
    kills: list[dict[str, Any]],
    player_map: dict[str, str],
    attacker_side: str,
    id_match: int,
    id_game: int,
) -> tuple[list[RoundSnapshot], list[RoundEvent], RoundContext]:
    round_end_ms = resolve_round_end(round_obj, kills, player_map)
    timeline = reconstruct_alive(kills, player_map)

    plant_info = round_obj.get("plant")
    plant_ms = plant_info["round_time_in_ms"] if plant_info else None

    moments = build_moments(round_obj, kills, round_end_ms, plant_ms)

    teams = set(player_map.values())
    att_team = attacking_team(round_obj["id"], attacker_side, teams)
    context = RoundContext(
        match_id=id_match,
        game_id=id_game,
        id_round=round_obj["id"] + 1,
        att_team=att_team,
        def_team=(teams - {att_team}).pop(),
        attackers_won=round_obj["winning_team"] == att_team,
        round_end_ms=round_end_ms,
        plant_ms=plant_ms,
    )

    snapshots = build_round_snapshots(
        round_obj, context, player_map=player_map, timeline=timeline, moments=moments
    )
    events = emit_events(round_obj, kills, moments, context)

    return snapshots, events, context


def build_moments(
    round_obj: dict[str, Any],
    kills: list[dict[str, Any]],
    round_end_ms: int,
    plant_time_ms: int | None,
) -> list[int]:
    moments = set()

    for t in range(0, round_end_ms + 1, 1000):
        moments.add(t)

    moments.add(round_end_ms)

    for kill in kills:
        t_kill = kill["time_in_round_in_ms"]
        if t_kill <= round_end_ms:
            moments.add(t_kill)

    if plant_time_ms is not None and plant_time_ms <= round_end_ms:
        moments.add(plant_time_ms)

    if round_obj.get("defuse"):
        t_defuse = round_obj["defuse"]["round_time_in_ms"]
        if t_defuse <= round_end_ms:
            moments.add(t_defuse)

    return sorted(moments)


def _event(
    context: RoundContext,
    time_index: dict[int, int],
    t_ms: int,
    event_type: EventType,
    *,
    actor_id: str | None = None,
    actor_side: Side | None = None,
    victim_id: str | None = None,
) -> RoundEvent:
    return RoundEvent(
        id_match=context.match_id,
        id_game=context.game_id,
        id_round=context.id_round,
        r_step_idx=time_index[t_ms],
        round_time_ms=t_ms,
        event_type=event_type,
        actor_id=actor_id,
        actor_side=actor_side,
        victim_id=victim_id,
    )


def emit_events(
    round_obj: dict[str, Any],
    kills: list[dict[str, Any]],
    moments: list[int],
    context: RoundContext,
) -> list[RoundEvent]:
    events = []
    time_index = {t: idx for idx, t in enumerate(moments)}

    for kill in kills:
        k_time = kill["time_in_round_in_ms"]

        if k_time > context.round_end_ms:
            continue

        actor_side = (
            Side.ATTACKERS
            if kill["killer"]["team"] == context.att_team
            else Side.DEFENDERS
        )
        events.append(
            _event(
                context,
                time_index,
                k_time,
                EventType.KILL,
                actor_id=kill["killer"]["puuid"],
                actor_side=actor_side,
                victim_id=kill["victim"]["puuid"],
            )
        )

    plant = round_obj.get("plant")
    if plant and plant["round_time_in_ms"] <= context.round_end_ms:
        events.append(
            _event(
                context,
                time_index,
                plant["round_time_in_ms"],
                EventType.PLANT,
                actor_id=plant["player"]["puuid"],
                actor_side=Side.ATTACKERS,
            )
        )

    defuse = round_obj.get("defuse")
    if defuse and defuse["round_time_in_ms"] <= context.round_end_ms:
        events.append(
            _event(
                context,
                time_index,
                defuse["round_time_in_ms"],
                EventType.DEFUSE,
                actor_id=defuse["player"]["puuid"],
                actor_side=Side.DEFENDERS,
            )
        )

    if round_obj.get("result", "").lower() == "detonate":
        explode_ms = round_obj["plant"]["round_time_in_ms"] + SPIKE_TIMER_MS
        events.append(_event(context, time_index, explode_ms, EventType.EXPLODE))

    return events


def build_game_metadata(
    payload: dict[str, Any],
    player_map: dict[str, str],
    attacker_side: str,
    rounds: dict[int, RoundInfo],
) -> GameMetadata:
    """Riot's team ids are kept; the first-half attacker comes first, as in CS2."""
    defender_side = (set(player_map.values()) - {attacker_side}).pop()
    names = {
        player["puuid"]: player.get("name") or player["puuid"]
        for player in payload["players"]
    }
    return GameMetadata(
        teams=(
            TeamInfo(team_id=attacker_side, name=attacker_side),
            TeamInfo(team_id=defender_side, name=defender_side),
        ),
        players={
            puuid: PlayerInfo(name=names[puuid], team_id=team)
            for puuid, team in player_map.items()
        },
        rounds=rounds,
    )


def parse_match(
    payload: dict[str, Any],
    match_id: int,
    game_id: int,
) -> tuple[list[RoundSnapshot], list[RoundEvent]]:
    snapshots, events, _ = parse_match_with_metadata(payload, match_id, game_id)
    return snapshots, events


def parse_match_with_metadata(
    payload: dict[str, Any],
    match_id: int,
    game_id: int,
) -> tuple[list[RoundSnapshot], list[RoundEvent], GameMetadata]:
    _, player_map = build_roster(payload)
    attacker_side = first_half_attacker(payload["rounds"])

    kills_by_round = defaultdict(list)
    for kill in payload["kills"]:
        kills_by_round[kill["round"]].append(kill)

    snapshots = []
    events = []
    rounds: dict[int, RoundInfo] = {}
    rejected_no_round_end = []

    for round_obj in payload["rounds"]:
        round_id = round_obj["id"]
        round_kills = kills_by_round[round_id]

        try:
            round_snapshots, round_events, context = build_round(
                round_obj, round_kills, player_map, attacker_side, match_id, game_id
            )
        except RoundEndUnresolved:
            rejected_no_round_end.append((game_id, round_id))
            continue

        snapshots.extend(round_snapshots)
        events.extend(round_events)
        rounds[context.id_round] = RoundInfo(
            attacking_team=context.att_team,
            roster=frozenset(stat["player"]["puuid"] for stat in round_obj["stats"]),
        )

    if rejected_no_round_end:
        logger.info(
            "Match %s, Game %s: Rejected rounds due to unresolved round end: %s",
            match_id,
            game_id,
            rejected_no_round_end,
        )

    metadata = build_game_metadata(payload, player_map, attacker_side, rounds)
    return snapshots, events, metadata


class ValorantAdapter:
    def __init__(self, matches_dir: Path) -> None:
        self.matches_dir = matches_dir

    def parse(
        self,
        source: str,
        match_id: int,
        game_id: int,
    ) -> ParsedGame:
        match_path = self.matches_dir / f"{source}.json"
        with match_path.open("r", encoding="utf-8") as match_file:
            payload = json.load(match_file)
        return ParsedGame(*parse_match_with_metadata(payload, match_id, game_id))
