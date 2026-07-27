import pydantic
import pytest

from winprob.core import state


@pytest.fixture
def valid_snapshot_data():
    return {
        "id_match": 1,
        "id_round": 1,
        "id_game": 1,
        "r_sec": 10,
        "players_alive_att": 5,
        "players_alive_def": 5,
        "eq_value_att": 5000,
        "eq_value_def": 5000,
        "objective_planted": False,
        "pre_plant_time_left": 115,
        "post_plant_time_left": 0,
        "attackers_won": False,
    }


def test_init_round_snapshot(valid_snapshot_data):
    snapshot = state.RoundSnapshot(**valid_snapshot_data)
    assert snapshot is not None


def test_players_alive_negative(valid_snapshot_data):
    valid_snapshot_data["players_alive_att"] = -1
    with pytest.raises(pydantic.ValidationError):
        state.RoundSnapshot(**valid_snapshot_data)


def test_players_alive_too_many(valid_snapshot_data):
    valid_snapshot_data["players_alive_att"] = 6
    with pytest.raises(pydantic.ValidationError):
        state.RoundSnapshot(**valid_snapshot_data)


def test_eq_value_negative(valid_snapshot_data):
    valid_snapshot_data["eq_value_att"] = -1
    with pytest.raises(pydantic.ValidationError):
        state.RoundSnapshot(**valid_snapshot_data)
