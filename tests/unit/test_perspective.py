import pytest

from winprob.core.perspective import delta_by_team, probability_by_team
from winprob.errors import EngineError

TEAMS = ("A", "B")


def test_attacking_team_keeps_p_and_the_defending_team_gets_its_complement():
    assert probability_by_team(0.8, "A", TEAMS) == pytest.approx({"A": 0.8, "B": 0.2})


def test_frame_follows_the_attacking_team_after_the_side_switch():
    assert probability_by_team(0.8, "B", TEAMS) == pytest.approx({"A": 0.2, "B": 0.8})


def test_what_the_attackers_gain_the_defenders_lose():
    assert delta_by_team(0.15, "B", TEAMS) == pytest.approx({"A": -0.15, "B": 0.15})


def test_attacking_team_value_is_passed_through_unchanged():
    assert probability_by_team(0.1 + 0.2, "A", TEAMS)["A"] == 0.1 + 0.2


@pytest.mark.parametrize("team_ids", [("A", "B"), ("A", "A")])
def test_unknown_or_duplicate_team_is_an_engine_error(team_ids):
    attacking = "C" if team_ids == ("A", "B") else "A"
    with pytest.raises(EngineError):
        probability_by_team(0.5, attacking, team_ids)
