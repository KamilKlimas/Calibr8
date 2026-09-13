from collections import Counter
from typing import Any, NamedTuple

from winprob.errors import EngineError, InputRejected


class RoundEndUnresolved(InputRejected):
    pass


class NegativeAliveCounter(EngineError):
    pass


class UnresolvedFirstHalfAttacker(InputRejected):
    pass


class AliveState(NamedTuple):
    t_ms: int
    counts: dict[str, int]
    players: set[str]


ROUND_TIMEOUT_MS = 100000
SPIKE_TIMER_MS = 45000

ROUND_TIME_SEC = ROUND_TIMEOUT_MS // 1000
SPIKE_TIMER_SEC = SPIKE_TIMER_MS // 1000


def first_half_attacker(rounds: list[dict[str, Any]]) -> str:
    attackers = set()
    for round_obj in rounds:
        if 0 <= round_obj["id"] <= 11 and round_obj["plant"]:
            attackers.add(round_obj["plant"]["player"]["team"])

    if len(attackers) != 1:
        raise UnresolvedFirstHalfAttacker(
            "Expected exactly one first half attacker, "
            f"found {len(attackers)}: {attackers}"
        )

    return attackers.pop()


def first_half_team_attacks(id_round: int) -> bool:
    if id_round <= 11:
        return True
    if id_round <= 23:
        return False

    return (id_round - 24) % 2 == 0


def reconstruct_alive(
    round_kills: list[dict[str, Any]],
    player_map: dict[str, str],
) -> list[AliveState]:
    alive_players = set(player_map.keys())
    counts = dict(Counter(player_map.values()))
    timeline = [AliveState(0, counts.copy(), alive_players.copy())]
    sorted_kills = sorted(round_kills, key=lambda k: k["time_in_round_in_ms"])

    for kill in sorted_kills:
        t = kill["time_in_round_in_ms"]

        killer_puuid = kill["killer"]["puuid"]
        victim_puuid = kill["victim"]["puuid"]

        killer_team = player_map[killer_puuid]
        victim_team = player_map[victim_puuid]

        if killer_puuid not in alive_players and kill["weapon"]["type"] == "Weapon":
            alive_players.add(killer_puuid)
            counts[killer_team] += 1
            timeline.append(AliveState(t, counts.copy(), alive_players.copy()))

        if victim_puuid not in alive_players:
            alive_players.add(victim_puuid)
            counts[victim_team] += 1
            timeline.append(AliveState(t, counts.copy(), alive_players.copy()))

        alive_players.remove(victim_puuid)
        counts[victim_team] -= 1

        timeline.append(AliveState(t, counts.copy(), alive_players.copy()))

        for team, count in counts.items():
            if count < 0:
                raise NegativeAliveCounter(
                    f"Team {team} alive count dropped below zero at {t} ms"
                )

    return timeline


def resolve_round_end(
    round_obj: dict[str, Any],
    round_kills: list[dict[str, Any]],
    player_map: dict[str, str],
) -> int:
    result = round_obj["result"].lower()

    if result == "defuse":
        return round_obj["defuse"]["round_time_in_ms"]
    if result == "detonate":
        return round_obj["plant"]["round_time_in_ms"] + SPIKE_TIMER_MS
    if result == "":
        return ROUND_TIMEOUT_MS

    if result == "elimination":
        timeline = reconstruct_alive(round_kills, player_map)
        last_zero_time = None
        prev_counts = timeline[0].counts

        for state in timeline[1:]:
            current_has_zero = any(count == 0 for count in state.counts.values())
            prev_has_zero = any(count == 0 for count in prev_counts.values())

            if current_has_zero and not prev_has_zero:
                last_zero_time = state.t_ms

            prev_counts = state.counts

        if last_zero_time is not None:
            return last_zero_time

        raise RoundEndUnresolved("Elimination result, but no team dropped to zero")

    raise RoundEndUnresolved(f"Unrecognized result: '{result}'")
