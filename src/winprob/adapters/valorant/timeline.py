class RoundEndUnresolved(Exception):
    pass


class NegativeAliveCounter(Exception):
    pass


class UnresolvedFirstHalfAttacker(Exception):
    pass


SPIKE_TIMER_MS = 45000

ROUND_TIMEOUT_MS = 100000


def first_half_attacker(rounds):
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


def first_half_team_attacks(id_round):
    if id_round <= 11:
        return True
    if id_round <= 23:
        return False

    return (id_round - 24) % 2 == 0


def reconstruct_alive(round_kills, roster):
    alive_counts = roster.copy()
    dead_players = set()
    timeline = [(0, alive_counts.copy())]

    sorted_kills = sorted(round_kills, key=lambda k: k["time_in_round_in_ms"])

    for kill in sorted_kills:
        t = kill["time_in_round_in_ms"]

        killer_puuid = kill["killer"]["puuid"]
        killer_team = kill["killer"]["team"]

        victim_puuid = kill["victim"]["puuid"]
        victim_team = kill["victim"]["team"]

        if killer_puuid in dead_players and kill["weapon"]["type"] == "Weapon":
            alive_counts[killer_team] += 1
            dead_players.remove(killer_puuid)
            timeline.append((t, alive_counts.copy()))

        if victim_puuid in dead_players:
            alive_counts[victim_team] += 1
            dead_players.remove(victim_puuid)
            timeline.append((t, alive_counts.copy()))

        alive_counts[victim_team] -= 1
        dead_players.add(victim_puuid)

        timeline.append((t, alive_counts.copy()))

        for team, count in alive_counts.items():
            if count < 0:
                raise NegativeAliveCounter(
                    f"Team {team} alive count dropped below zero at {t} ms"
                )

    return timeline


def resolve_round_end(round_obj, round_kills, roster):
    result = round_obj["result"].lower()

    if result == "defuse":
        return round_obj["defuse"]["round_time_in_ms"]

    if result == "detonate":
        return round_obj["plant"]["round_time_in_ms"] + SPIKE_TIMER_MS

    if result == "":
        return ROUND_TIMEOUT_MS

    if result == "elimination":
        timeline = reconstruct_alive(round_kills, roster)
        last_zero_time = None
        prev_counts = timeline[0][1]

        for t, counts in timeline[1:]:
            current_has_zero = any(count == 0 for count in counts.values())
            prev_has_zero = any(count == 0 for count in prev_counts.values())

            if current_has_zero and not prev_has_zero:
                last_zero_time = t

            prev_counts = counts

        if last_zero_time is not None:
            return last_zero_time

        raise RoundEndUnresolved("Elimination result, but no team dropped to zero")

    raise RoundEndUnresolved(f"Unrecognized result: '{result}'")
