from winprob.errors import EngineError


def _other_team(attacking_team: str, team_ids: tuple[str, str]) -> str:
    if attacking_team not in team_ids or team_ids[0] == team_ids[1]:
        raise EngineError(
            f"Attacking team {attacking_team!r} is not one of two distinct teams "
            f"{team_ids}."
        )
    return team_ids[1] if attacking_team == team_ids[0] else team_ids[0]


def probability_by_team(
    p_attackers: float, attacking_team: str, team_ids: tuple[str, str]
) -> dict[str, float]:
    """A round has exactly two outcomes, so the defenders win with 1 - p."""
    return {
        attacking_team: p_attackers,
        _other_team(attacking_team, team_ids): 1.0 - p_attackers,
    }


def delta_by_team(
    delta_attackers: float, attacking_team: str, team_ids: tuple[str, str]
) -> dict[str, float]:
    """Whatever the attackers gain, the defenders lose."""
    return {
        attacking_team: delta_attackers,
        _other_team(attacking_team, team_ids): -delta_attackers,
    }
