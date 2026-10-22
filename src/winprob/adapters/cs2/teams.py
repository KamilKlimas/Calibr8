from winprob.core.events import Side
from winprob.errors import InputRejected

TEAM_IDS = ("A", "B")


class TeamsUnresolved(InputRejected):
    pass


def assign_teams(
    side_maps: list[tuple[int, dict[str, Side]]],
) -> tuple[dict[int, str], dict[str, str]]:
    """Team A attacks in the first round; every later round follows the rosters."""
    if not side_maps:
        raise TeamsUnresolved("No rounds to assign teams from.")

    team_a, team_b = TEAM_IDS
    _, first_sides = side_maps[0]
    members = {
        team_a: {p for p, side in first_sides.items() if side is Side.ATTACKERS},
        team_b: {p for p, side in first_sides.items() if side is Side.DEFENDERS},
    }
    attacking_team = {}

    for id_round, sides in side_maps:
        attackers = {p for p, side in sides.items() if side is Side.ATTACKERS}
        defenders = set(sides) - attackers

        a_attacks = len(attackers & members[team_a]) + len(defenders & members[team_b])
        b_attacks = len(attackers & members[team_b]) + len(defenders & members[team_a])
        if a_attacks == b_attacks:
            raise TeamsUnresolved(
                f"Round {id_round}: the rosters do not tell the teams apart."
            )

        att, dfn = (team_a, team_b) if a_attacks > b_attacks else (team_b, team_a)
        if attackers & members[dfn] or defenders & members[att]:
            raise TeamsUnresolved(f"Round {id_round}: a player changed teams.")

        members[att] |= attackers
        members[dfn] |= defenders
        attacking_team[id_round] = att

    player_team = {p: team for team, players in members.items() for p in players}
    return attacking_team, player_team
