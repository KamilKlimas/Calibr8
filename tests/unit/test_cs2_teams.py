import numpy as np
import pandas as pd
import pytest

from winprob.adapters.cs2.teams import (
    TeamsUnresolved,
    assign_teams,
    build_game_metadata,
    last_value_by_player,
)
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


CLANS = {"p1": "FURIA", "p2": "FURIA", "p3": "", "p4": "Vitality", "p5": "Vitality"}


def test_metadata_names_teams_after_their_clans():
    metadata = build_game_metadata([(1, FIRST_HALF)], {"p1": "FalleN"}, CLANS)

    assert [(t.team_id, t.name) for t in metadata.teams] == [
        ("A", "FURIA"),
        ("B", "Vitality"),
    ]


def test_teams_without_a_clan_get_neutral_names():
    metadata = build_game_metadata([(1, FIRST_HALF)], {}, {})

    assert [t.name for t in metadata.teams] == ["Team A", "Team B"]


def test_player_without_a_name_is_shown_by_id():
    metadata = build_game_metadata([(1, FIRST_HALF)], {"p1": "FalleN"}, {})

    assert metadata.players["p1"].name == "FalleN"
    assert metadata.players["p6"].name == "p6"
    assert metadata.players["p6"].team_id == "B"


def test_players_are_listed_by_team_then_id_whatever_the_set_order():
    team_a = {f"a{i}" for i in range(9, 4, -1)}
    team_b = {f"b{i}" for i in range(9, 4, -1)}

    metadata = build_game_metadata([(1, sides(team_a, team_b))], {}, {})

    assert list(metadata.players) == sorted(team_a) + sorted(team_b)


def test_metadata_keeps_every_round_with_its_attacker_and_full_roster():
    metadata = build_game_metadata([(1, FIRST_HALF), (14, SECOND_HALF)], {}, CLANS)

    assert metadata.rounds[1].attacking_team == "A"
    assert metadata.rounds[14].attacking_team == "B"
    assert metadata.rounds[14].roster == {"p1", "p2", "p3", "p4", "p5", "p6"}


def test_last_value_wins_and_steamids_become_strings():
    frame = pd.DataFrame(
        {
            "steamid": np.array([7, 7, 9], dtype=np.uint64),
            "name": ["old", "new", np.nan],
        }
    )

    assert last_value_by_player(frame, "name") == {"7": "new"}


def test_empty_frame_gives_no_values():
    assert last_value_by_player(pd.DataFrame(), "team_clan_name") == {}
