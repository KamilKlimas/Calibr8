import pytest

from winprob.adapters.valorant.timeline import (
    ROUND_TIMEOUT_MS,
    SPIKE_TIMER_MS,
    RoundEndUnresolved,
    UnresolvedFirstHalfAttacker,
    first_half_attacker,
    first_half_team_attacks,
    reconstruct_alive,
    resolve_round_end,
)


def get_standard_player_map():
    pm = {f"b{i}": "Blue" for i in range(5)}
    pm.update({f"r{i}": "Red" for i in range(5)})
    return pm


def test_standard_elimination():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": (i + 1) * 1000,
            "killer": {"puuid": f"b{i}", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]
    round_obj = {"result": "elimination"}

    timeline = reconstruct_alive(kills, player_map)

    assert len(timeline) == 6
    assert timeline[-1].counts["Red"] == 0
    assert resolve_round_end(round_obj, kills, player_map) == 5000


def test_sage_revive():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": 1000,
            "killer": {"puuid": "b1", "team": "Blue"},
            "victim": {"puuid": "r1", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 2000,
            "killer": {"puuid": "r1", "team": "Red"},
            "victim": {"puuid": "b2", "team": "Blue"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3000,
            "killer": {"puuid": "b1", "team": "Blue"},
            "victim": {"puuid": "r1", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
    ]

    timeline = reconstruct_alive(kills, player_map)
    red_counts = [state.counts["Red"] for state in timeline]

    assert red_counts == [5, 4, 5, 5, 4]


def test_clove_self_revive():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": (i + 1) * 1000,
            "killer": {"puuid": f"b{i}", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]
    kills.append(
        {
            "time_in_round_in_ms": 6000,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": "r4", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
    )

    timeline = reconstruct_alive(kills, player_map)
    round_obj = {"result": "elimination"}

    assert timeline[-2].t_ms == 6000
    assert timeline[-2].counts == {"Blue": 5, "Red": 1}

    assert timeline[-1].t_ms == 6000
    assert timeline[-1].counts == {"Blue": 5, "Red": 0}

    assert resolve_round_end(round_obj, kills, player_map) == 6000


def test_post_death_ability_kill():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": 1000,
            "killer": {"puuid": "b1", "team": "Blue"},
            "victim": {"puuid": "r1", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 2000,
            "killer": {"puuid": "r1", "team": "Red"},
            "victim": {"puuid": "b2", "team": "Blue"},
            "weapon": {"type": "Ability"},
        },
    ]

    timeline = reconstruct_alive(kills, player_map)
    red_counts = [state.counts["Red"] for state in timeline]

    assert red_counts == [5, 4, 4]


def test_error_branches():
    player_map = get_standard_player_map()

    with pytest.raises(RoundEndUnresolved):
        resolve_round_end({"result": "invalid_result"}, [], player_map)

    with pytest.raises(RoundEndUnresolved):
        resolve_round_end({"result": "elimination"}, [], player_map)


def test_other_win_conditions():
    player_map = get_standard_player_map()
    kills = []

    defuse_obj = {"result": "defuse", "defuse": {"round_time_in_ms": 42000}}
    assert resolve_round_end(defuse_obj, kills, player_map) == 42000

    detonate_obj = {"result": "detonate", "plant": {"round_time_in_ms": 30000}}
    assert resolve_round_end(detonate_obj, kills, player_map) == 30000 + 45000
    assert SPIKE_TIMER_MS == 45000

    timeout_obj = {"result": ""}
    assert resolve_round_end(timeout_obj, kills, player_map) == 100000
    assert ROUND_TIMEOUT_MS == 100000


def test_first_half():
    assert first_half_team_attacks(0) is True
    assert first_half_team_attacks(11) is True


def test_second_half():
    assert first_half_team_attacks(12) is False
    assert first_half_team_attacks(23) is False


def test_seams():
    assert first_half_team_attacks(11) is True
    assert first_half_team_attacks(12) is False
    assert first_half_team_attacks(23) is False
    assert first_half_team_attacks(24) is True


def test_overtime():
    assert first_half_team_attacks(24) is True
    assert first_half_team_attacks(25) is False
    assert first_half_team_attacks(26) is True
    assert first_half_team_attacks(27) is False


def test_extrapolation():
    assert first_half_team_attacks(40) is True
    assert first_half_team_attacks(41) is False


def test_single_team_plants():
    rounds = [
        {"id": 0, "plant": None},
        {"id": 4, "plant": {"player": {"team": "Blue"}}},
        {"id": 11, "plant": {"player": {"team": "Blue"}}},
        {"id": 12, "plant": {"player": {"team": "Red"}}},
    ]
    assert first_half_attacker(rounds) == "Blue"


def test_zero_plants():
    rounds = [
        {"id": 0, "plant": None},
        {"id": 7, "plant": None},
        {"id": 11, "plant": None},
    ]
    with pytest.raises(UnresolvedFirstHalfAttacker):
        first_half_attacker(rounds)


def test_both_teams_plant():
    rounds = [
        {"id": 1, "plant": {"player": {"team": "Blue"}}},
        {"id": 5, "plant": None},
        {"id": 10, "plant": {"player": {"team": "Red"}}},
    ]
    with pytest.raises(UnresolvedFirstHalfAttacker):
        first_half_attacker(rounds)
