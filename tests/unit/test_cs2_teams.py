import pytest

from winprob.adapters.cs2.teams import TeamsUnresolved, assign_teams
from winprob.core.events import Side
from winprob.errors import InputRejected


def sides(attackers: set[str], defenders: set[str]) -> dict[str, Side]:
    return {p: Side.ATTACKERS for p in attackers} | {
        p: Side.DEFENDERS for p in defenders
    }


FIRST_HALF = sides({"p1", "p2", "p3"}, {"p4", "p5", "p6"})
SECOND_HALF = sides({"p4", "p5", "p6"}, {"p1", "p2", "p3"})


def test_first_round_attackers_become_team_a():
    attacking, players = assign_teams([(2, FIRST_HALF)])

    assert attacking == {2: "A"}
    assert players == {"p1": "A", "p2": "A", "p3": "A", "p4": "B", "p5": "B", "p6": "B"}


def test_half_time_swap_hands_the_attack_to_team_b():
    attacking, players = assign_teams(
        [(2, FIRST_HALF), (3, FIRST_HALF), (4, SECOND_HALF), (5, SECOND_HALF)]
    )

    assert attacking == {2: "A", 3: "A", 4: "B", 5: "B"}
    assert players["p1"] == "A" and players["p4"] == "B"


def test_substitute_joins_the_team_of_their_side():
    substituted = sides({"p7", "p2", "p3"}, {"p4", "p5", "p6"})

    attacking, players = assign_teams([(2, FIRST_HALF), (3, substituted)])

    assert attacking[3] == "A"
    assert players["p7"] == "A"


def test_unrecognisable_rosters_are_rejected():
    strangers = sides({"x1", "x2", "x3"}, {"x4", "x5", "x6"})

    with pytest.raises(TeamsUnresolved, match="Round 3"):
        assign_teams([(2, FIRST_HALF), (3, strangers)])


def test_player_changing_teams_is_rejected():
    switched = sides({"p1", "p2", "p4"}, {"p3", "p5", "p6"})

    with pytest.raises(TeamsUnresolved, match="changed teams"):
        assign_teams([(2, FIRST_HALF), (3, switched)])


def test_no_rounds_is_rejected():
    with pytest.raises(TeamsUnresolved):
        assign_teams([])


def test_unresolved_teams_are_input_rejected():
    assert issubclass(TeamsUnresolved, InputRejected)
