import pydantic
import pytest

from winprob.core import state


@pytest.fixture
def valid_snapshot_data():
    return {
        "id_match": 1,
        "id_round": 1,
        "id_game": 1,
        "round_time_ms": 10000,
        "r_step_idx": 10,
        "r_sec": 10,
        "players_alive_att": 5,
        "players_alive_def": 5,
        "eq_value_att": 5000,
        "eq_value_def": 5000,
        "objective_planted": False,
        "pre_plant_time_left": 115,
        "post_plant_time_left": 0,
        "attackers_won": False,
        "health_att": 100,
        "health_def": 100,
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


def test_r_sec_inconsistent_with_round_time_ms_raises(valid_snapshot_data):
    valid_snapshot_data["round_time_ms"] = 10500
    valid_snapshot_data["r_sec"] = 9
    with pytest.raises(pydantic.ValidationError):
        state.RoundSnapshot(**valid_snapshot_data)


def test_health_negative(valid_snapshot_data):
    valid_snapshot_data["health_att"] = -1
    with pytest.raises(pydantic.ValidationError):
        state.RoundSnapshot(**valid_snapshot_data)


def test_health_too_high(valid_snapshot_data):
    valid_snapshot_data["health_att"] = 501
    with pytest.raises(pydantic.ValidationError):
        state.RoundSnapshot(**valid_snapshot_data)
