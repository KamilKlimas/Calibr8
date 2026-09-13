import logging
from collections import Counter, defaultdict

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
from winprob.core.events import EventType, RoundEvent, Side
from winprob.core.state import RoundSnapshot

logger = logging.getLogger(__name__)


class UnexpectedRoster(Exception):
    pass


def build_roster(payload):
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


def attacking_team(id_round, attacker_side, teams):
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


def build_loadouts(round_obj):
    loadouts = {}
    for s in round_obj["stats"]:
        puuid = s["player"]["puuid"]
        loadouts[puuid] = s["economy"]["loadout_value"]
    return loadouts


def build_round_snapshots(
    round_obj,
    player_map,
    att_team,
    def_team,
    timeline,
    moments,
    plant_time_ms,
    id_match,
    id_game,
):
    attackers_won = round_obj["winning_team"] == att_team
    loadouts = build_loadouts(round_obj)
    snapshots = []

    for idx, moment_ms in enumerate(moments):
        alive_state = alive_at(timeline, moment_ms)

        if alive_state is None:
            raise RuntimeError(f"Failed to resolve alive state at {moment_ms} ms")

        r_sec = moment_ms // 1000

        eq_value_att = sum(
            loadouts[p] for p in alive_state.players if player_map[p] == att_team
        )
        eq_value_def = sum(
            loadouts[p] for p in alive_state.players if player_map[p] == def_team
        )

        if plant_time_ms is None or moment_ms < plant_time_ms:
            objective_planted = False
            pre_plant_time_left = max(0, ROUND_TIME_SEC - r_sec)
            post_plant_time_left = 0
        else:
            objective_planted = True
            pre_plant_time_left = 0
            plant_sec = plant_time_ms // 1000
            post_plant_time_left = max(0, SPIKE_TIMER_SEC - (r_sec - plant_sec))

        snapshot = RoundSnapshot(
            id_match=id_match,
            id_game=id_game,
            id_round=round_obj["id"] + 1,
            round_time_ms=moment_ms,
            r_sec=r_sec,
            r_step_idx=idx,
            players_alive_att=alive_state.counts[att_team],
            players_alive_def=alive_state.counts[def_team],
            attackers_won=attackers_won,
            health_att=0,
            health_def=0,
            eq_value_att=eq_value_att,
            eq_value_def=eq_value_def,
            pre_plant_time_left=pre_plant_time_left,
            post_plant_time_left=post_plant_time_left,
            objective_planted=objective_planted,
        )
        snapshots.append(snapshot)

    return snapshots


def build_round(round_obj, kills, player_map, attacker_side, id_match, id_game):
    round_end_ms = resolve_round_end(round_obj, kills, player_map)
    timeline = reconstruct_alive(kills, player_map)

    plant_info = round_obj.get("plant")
    plant_time_ms = plant_info["round_time_in_ms"] if plant_info else None

    moments = build_moments(round_obj, kills, round_end_ms, plant_time_ms)

    teams = set(player_map.values())
    att_team = attacking_team(round_obj["id"], attacker_side, teams)
    def_team = (teams - {att_team}).pop()

    snapshots = build_round_snapshots(
        round_obj,
        player_map,
        att_team,
        def_team,
        timeline,
        moments,
        plant_time_ms,
        id_match,
        id_game,
    )

    events = emit_events(
        round_obj, kills, moments, round_end_ms, att_team, id_match, id_game
    )

    return snapshots, events


def build_moments(round_obj, kills, round_end_ms, plant_time_ms):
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


def emit_events(round_obj, kills, moments, round_end_ms, att_team, id_match, id_game):
    events = []
    time_index = {t: idx for idx, t in enumerate(moments)}
    id_round = round_obj["id"] + 1

    for kill in kills:
        k_time = kill["time_in_round_in_ms"]

        if k_time > round_end_ms:
            continue

        actor_side = (
            Side.ATTACKERS if kill["killer"]["team"] == att_team else Side.DEFENDERS
        )

        events.append(
            RoundEvent(
                id_match=id_match,
                id_game=id_game,
                id_round=id_round,
                r_step_idx=time_index[k_time],
                round_time_ms=k_time,
                event_type=EventType.KILL,
                actor_id=kill["killer"]["puuid"],
                actor_side=actor_side,
                victim_id=kill["victim"]["puuid"],
            )
        )

    if round_obj.get("plant"):
        p_time = round_obj["plant"]["round_time_in_ms"]
        if p_time <= round_end_ms:
            events.append(
                RoundEvent(
                    id_match=id_match,
                    id_game=id_game,
                    id_round=id_round,
                    r_step_idx=time_index[p_time],
                    round_time_ms=p_time,
                    event_type=EventType.PLANT,
                    actor_id=round_obj["plant"]["player"]["puuid"],
                    actor_side=Side.ATTACKERS,
                    victim_id=None,
                )
            )

    if round_obj.get("defuse"):
        d_time = round_obj["defuse"]["round_time_in_ms"]
        if d_time <= round_end_ms:
            events.append(
                RoundEvent(
                    id_match=id_match,
                    id_game=id_game,
                    id_round=id_round,
                    r_step_idx=time_index[d_time],
                    round_time_ms=d_time,
                    event_type=EventType.DEFUSE,
                    actor_id=round_obj["defuse"]["player"]["puuid"],
                    actor_side=Side.DEFENDERS,
                    victim_id=None,
                )
            )

    if round_obj.get("result", "").lower() == "detonate":
        explode_time = round_obj["plant"]["round_time_in_ms"] + SPIKE_TIMER_MS
        events.append(
            RoundEvent(
                id_match=id_match,
                id_game=id_game,
                id_round=id_round,
                r_step_idx=time_index[explode_time],
                round_time_ms=explode_time,
                event_type=EventType.EXPLODE,
                actor_id=None,
                actor_side=None,
                victim_id=None,
            )
        )

    return events


def parse_match(payload, match_id, game_id):
    _, player_map = build_roster(payload)
    attacker_side = first_half_attacker(payload["rounds"])

    kills_by_round = defaultdict(list)
    for kill in payload["kills"]:
        kills_by_round[kill["round"]].append(kill)

    snapshots = []
    events = []
    rejected_no_round_end = []

    for round_obj in payload["rounds"]:
        round_id = round_obj["id"]
        round_kills = kills_by_round[round_id]

        try:
            round_snapshots, round_events = build_round(
                round_obj, round_kills, player_map, attacker_side, match_id, game_id
            )
            snapshots.extend(round_snapshots)
            events.extend(round_events)
        except RoundEndUnresolved:
            rejected_no_round_end.append((game_id, round_id))

    if rejected_no_round_end:
        logger.info(
            "Match %s, Game %s: Rejected rounds due to unresolved round end: %s",
            match_id,
            game_id,
            rejected_no_round_end,
        )

    return snapshots, events
