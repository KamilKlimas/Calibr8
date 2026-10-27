import logging

import pytest

from winprob.adapters.valorant.adapter import (
    UnexpectedRoster,
    alive_at,
    attacking_team,
    build_roster,
    build_round,
    parse_match,
    parse_match_with_metadata,
)
from winprob.adapters.valorant.timeline import AliveState, UnresolvedFirstHalfAttacker
from winprob.core.events import EventType


def get_standard_player_map():
    pm = {f"b{i}": "Blue" for i in range(5)}
    pm.update({f"r{i}": "Red" for i in range(5)})
    return pm


def get_standard_stats(player_map, default_val=1000, overrides=None):
    if overrides is None:
        overrides = {}
    return [
        {
            "player": {"puuid": puuid},
            "economy": {"loadout_value": overrides.get(puuid, default_val)},
        }
        for puuid in player_map.keys()
    ]


def make_round(round_id, result, winning_team, player_map, **kwargs):
    base_round = {
        "id": round_id,
        "result": result,
        "winning_team": winning_team,
        "stats": get_standard_stats(player_map),
        "plant": None,
        "defuse": None,
    }
    base_round.update(kwargs)
    return base_round


def test_build_roster():
    payload = {"players": []}
    for i in range(1, 6):
        payload["players"].append({"puuid": f"b{i}", "team_id": "Blue"})
        payload["players"].append({"puuid": f"r{i}", "team_id": "Red"})

    counter, player_map = build_roster(payload)

    assert counter == {"Blue": 5, "Red": 5}
    assert player_map["b1"] == "Blue"


def test_build_roster_rejects_three_teams():
    payload = {
        "players": [
            {"puuid": "1", "team_id": "Blue"},
            {"puuid": "2", "team_id": "Red"},
            {"puuid": "3", "team_id": "Observer"},
        ]
    }

    with pytest.raises(UnexpectedRoster):
        build_roster(payload)


def test_build_roster_rejects_missing_keys():
    with pytest.raises(UnexpectedRoster):
        build_roster({"players": [{"team_id": "Blue"}]})

    with pytest.raises(UnexpectedRoster):
        build_roster({"players": [{"puuid": "1"}]})


def test_build_roster_rejects_duplicate_puuid():
    payload = {
        "players": [{"puuid": "1", "team_id": "Blue"}, {"puuid": "1", "team_id": "Red"}]
    }

    with pytest.raises(UnexpectedRoster):
        build_roster(payload)


def test_attacking_team():
    teams = {"Blue", "Red"}
    attacker_side = "Blue"

    assert attacking_team(0, attacker_side, teams) == "Blue"
    assert attacking_team(12, attacker_side, teams) == "Red"
    assert attacking_team(24, attacker_side, teams) == "Blue"
    assert attacking_team(25, attacker_side, teams) == "Red"


def test_alive_at_between_events():
    timeline = [
        AliveState(0, {"Blue": 5, "Red": 5}, set()),
        AliveState(1000, {"Blue": 5, "Red": 4}, set()),
    ]

    state_0 = alive_at(timeline, 0)
    assert state_0 is not None
    assert state_0.counts == {"Blue": 5, "Red": 5}

    state_999 = alive_at(timeline, 999)
    assert state_999 is not None
    assert state_999.counts == {"Blue": 5, "Red": 5}

    state_1000 = alive_at(timeline, 1000)
    assert state_1000 is not None
    assert state_1000.counts == {"Blue": 5, "Red": 4}

    state_5000 = alive_at(timeline, 5000)
    assert state_5000 is not None
    assert state_5000.counts == {"Blue": 5, "Red": 4}


def test_alive_at_duplicate_timestamp():
    timeline = [
        AliveState(0, {"Blue": 5, "Red": 1}, set()),
        AliveState(6000, {"Blue": 5, "Red": 1}, set()),
        AliveState(6000, {"Blue": 5, "Red": 0}, set()),
    ]

    state = alive_at(timeline, 6000)
    assert state is not None
    assert state.counts == {"Blue": 5, "Red": 0}


def test_snapshots_basic_shape():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": 1500,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": "r0", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b1", "team": "Blue"},
            "victim": {"puuid": "r1", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b2", "team": "Blue"},
            "victim": {"puuid": "r2", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b3", "team": "Blue"},
            "victim": {"puuid": "r3", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b4", "team": "Blue"},
            "victim": {"puuid": "r4", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
    ]
    round_obj = make_round(0, "elimination", "Blue", player_map)

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    for i, snap in enumerate(snapshots):
        assert snap.r_step_idx == i

    for i in range(1, len(snapshots)):
        assert snapshots[i].round_time_ms > snapshots[i - 1].round_time_ms

    for snap in snapshots:
        assert snap.r_sec == snap.round_time_ms // 1000


def test_snapshots_alive_drops():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": 1500,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": "r0", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b1", "team": "Blue"},
            "victim": {"puuid": "r1", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b2", "team": "Blue"},
            "victim": {"puuid": "r2", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b3", "team": "Blue"},
            "victim": {"puuid": "r3", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": "b4", "team": "Blue"},
            "victim": {"puuid": "r4", "team": "Red"},
            "weapon": {"type": "Weapon"},
        },
    ]
    round_obj = make_round(0, "elimination", "Blue", player_map)

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    assert snapshots[0].round_time_ms == 0
    assert snapshots[0].players_alive_att == 5
    assert snapshots[0].players_alive_def == 5

    snap_1500 = next(s for s in snapshots if s.round_time_ms == 1500)
    assert snap_1500.players_alive_att == 5
    assert snap_1500.players_alive_def == 4


def test_attackers_won_label():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": 3200,
            "killer": {"puuid": f"b{i}", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]

    round_obj_att_wins = make_round(0, "elimination", "Blue", player_map)
    round_obj_def_wins = make_round(0, "elimination", "Red", player_map)

    snaps_att, _, _ = build_round(round_obj_att_wins, kills, player_map, "Blue", 1, 1)
    for snap in snaps_att:
        assert snap.attackers_won is True

    snaps_def, _, _ = build_round(round_obj_def_wins, kills, player_map, "Blue", 1, 1)
    for snap in snaps_def:
        assert snap.attackers_won is False


def test_no_plant_timers():
    player_map = get_standard_player_map()
    kills = []
    round_obj = make_round(0, "", "Red", player_map)

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    snap_0 = snapshots[0]
    assert snap_0.objective_planted is False
    assert snap_0.pre_plant_time_left == 100
    assert snap_0.post_plant_time_left == 0

    snap_10 = next(s for s in snapshots if s.round_time_ms == 10000)
    assert snap_10.objective_planted is False
    assert snap_10.pre_plant_time_left == 90
    assert snap_10.post_plant_time_left == 0


def test_plant_state_and_pre_plant_timer():
    player_map = get_standard_player_map()
    kills = []
    round_obj = make_round(
        0,
        "detonate",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 42000, "player": {"puuid": "b0", "team": "Blue"}},
    )

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    snap_pre = next(s for s in snapshots if s.round_time_ms == 41000)
    assert snap_pre.objective_planted is False
    assert snap_pre.pre_plant_time_left == 100 - 41

    snap_plant = next(s for s in snapshots if s.round_time_ms == 42000)
    assert snap_plant.objective_planted is True
    assert snap_plant.pre_plant_time_left == 0


def test_post_plant_timer():
    player_map = get_standard_player_map()
    kills = []
    round_obj = make_round(
        0,
        "detonate",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 30000, "player": {"puuid": "b0", "team": "Blue"}},
    )

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    snap_plant = next(s for s in snapshots if s.round_time_ms == 30000)
    assert snap_plant.post_plant_time_left == 45

    snap_mid = next(s for s in snapshots if s.round_time_ms == 40000)
    assert snap_mid.post_plant_time_left == 35

    snap_end = next(s for s in snapshots if s.round_time_ms == 75000)
    assert snap_end.post_plant_time_left == 0


def test_equipment_value_drops_on_death():
    player_map = get_standard_player_map()
    kills = [
        {
            "time_in_round_in_ms": 15000,
            "killer": {"puuid": "r0", "team": "Red"},
            "victim": {"puuid": "b0", "team": "Blue"},
            "weapon": {"type": "Weapon"},
        }
    ]
    stats = get_standard_stats(player_map, default_val=1000, overrides={"b0": 5000})
    round_obj = make_round(
        0,
        "defuse",
        "Red",
        player_map,
        stats=stats,
        defuse={"round_time_in_ms": 30000, "player": {"puuid": "r0", "team": "Red"}},
    )

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    snap_before = next(s for s in snapshots if s.round_time_ms == 14000)
    assert snap_before.eq_value_att == 9000

    snap_after = next(s for s in snapshots if s.round_time_ms == 15000)
    assert snap_after.eq_value_att == 4000


def test_pre_plant_timer_boundary():
    player_map = get_standard_player_map()
    kills = []
    round_obj = make_round(0, "", "Red", player_map)

    snapshots, _, _ = build_round(round_obj, kills, player_map, "Blue", 1, 1)

    snap_100 = next(s for s in snapshots if s.round_time_ms == 100000)
    assert snap_100.pre_plant_time_left == 0


def test_parse_match_rejects_bad_rounds_gracefully(caplog):
    caplog.set_level(logging.INFO)

    player_map = get_standard_player_map()

    round_0 = make_round(
        0,
        "detonate",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 20000, "player": {"team": "Blue", "puuid": "b0"}},
    )

    round_5 = make_round(5, "elimination", "Blue", player_map)

    payload = {
        "players": [
            {"puuid": puuid, "team_id": team} for puuid, team in player_map.items()
        ],
        "rounds": [round_0, round_5],
        "kills": [],
    }

    snapshots, events = parse_match(payload, match_id=1, game_id=2)

    assert len(snapshots) > 0
    for snap in snapshots:
        assert snap.id_round == 1

    assert "Rejected rounds due to unresolved round end" in caplog.text
    assert "(2, 5)" in caplog.text


def make_payload(player_map, rounds, kills):
    players = [{"puuid": puuid, "team_id": team} for puuid, team in player_map.items()]
    return {
        "players": players,
        "rounds": rounds,
        "kills": kills,
    }


def test_invariant_events_have_matching_snapshots():
    player_map = get_standard_player_map()
    round_detonate = make_round(
        0,
        "detonate",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 20000, "player": {"puuid": "b0", "team": "Blue"}},
    )
    round_elim = make_round(1, "elimination", "Blue", player_map)

    kills = [
        {
            "round": 1,
            "time_in_round_in_ms": 10000 + i * 1000,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]

    payload = make_payload(player_map, [round_detonate, round_elim], kills)
    snapshots, events = parse_match(payload, match_id=1, game_id=1)

    steps = {(snap.id_round, snap.r_step_idx) for snap in snapshots}

    for ev in events:
        assert (ev.id_round, ev.r_step_idx) in steps


def test_invariant_actors_and_victims_are_real_players():
    player_map = get_standard_player_map()
    round_detonate = make_round(
        0,
        "detonate",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 20000, "player": {"puuid": "b0", "team": "Blue"}},
    )
    round_elim = make_round(1, "elimination", "Blue", player_map)

    kills = [
        {
            "round": 1,
            "time_in_round_in_ms": 10000 + i * 1000,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]

    payload = make_payload(player_map, [round_detonate, round_elim], kills)
    _, events = parse_match(payload, match_id=1, game_id=1)

    valid_players = set(player_map.keys())

    for ev in events:
        if ev.actor_id is not None:
            assert ev.actor_id in valid_players
        if ev.victim_id is not None:
            assert ev.victim_id in valid_players


def test_invariant_explode_equals_detonate_rounds():
    player_map = get_standard_player_map()
    round_detonate = make_round(
        0,
        "detonate",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 20000, "player": {"puuid": "b0", "team": "Blue"}},
    )
    round_elim = make_round(1, "elimination", "Blue", player_map)

    kills = [
        {
            "round": 1,
            "time_in_round_in_ms": 10000 + i * 1000,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]

    payload = make_payload(player_map, [round_detonate, round_elim], kills)
    _, events = parse_match(payload, match_id=1, game_id=1)

    explode_events = [e for e in events if e.event_type == EventType.EXPLODE]
    plant_events = [e for e in events if e.event_type == EventType.PLANT]

    assert len(explode_events) == 1
    assert len(plant_events) == 1


def test_invariant_alive_count_drops_after_kill_no_resurrections():
    player_map = get_standard_player_map()
    kills = [
        {
            "round": 0,
            "time_in_round_in_ms": 10000 + i * 5000,
            "killer": {"puuid": "b0", "team": "Blue"},
            "victim": {"puuid": f"r{i}", "team": "Red"},
            "weapon": {"type": "Weapon"},
        }
        for i in range(5)
    ]
    round_obj = make_round(
        0,
        "elimination",
        "Blue",
        player_map,
        plant={"round_time_in_ms": 12000, "player": {"puuid": "b0", "team": "Blue"}},
    )
    payload = make_payload(player_map, [round_obj], kills)

    snapshots, events = parse_match(payload, match_id=1, game_id=1)
    snaps_by_idx = {(s.id_round, s.r_step_idx): s for s in snapshots}

    kill_events = [e for e in events if e.event_type == EventType.KILL]

    for ev in kill_events:
        idx = ev.r_step_idx
        snap_curr = snaps_by_idx[(ev.id_round, idx)]
        snap_prev = snaps_by_idx[(ev.id_round, idx - 1)]

        assert snap_curr.players_alive_def == snap_prev.players_alive_def - 1
        assert snap_curr.players_alive_att == snap_prev.players_alive_att


def test_parse_match_rejects_missing_first_half_plant():
    player_map = get_standard_player_map()
    round_obj = make_round(0, "elimination", "Blue", player_map)
    payload = make_payload(player_map, [round_obj], [])

    with pytest.raises(UnresolvedFirstHalfAttacker):
        parse_match(payload, match_id=1, game_id=1)


def planted_round(round_id, team, player_map):
    return make_round(
        round_id,
        "detonate",
        team,
        player_map,
        plant={"round_time_in_ms": 20000, "player": {"team": team, "puuid": "x"}},
    )


def test_metadata_puts_the_first_half_attacker_first():
    player_map = get_standard_player_map()
    payload = make_payload(
        player_map,
        [planted_round(0, "Red", player_map), planted_round(12, "Blue", player_map)],
        [],
    )

    _, _, metadata = parse_match_with_metadata(payload, match_id=1, game_id=1)

    assert [team.team_id for team in metadata.teams] == ["Red", "Blue"]
    assert metadata.rounds[1].attacking_team == "Red"
    assert metadata.rounds[13].attacking_team == "Blue"


def test_metadata_roster_lists_everyone_in_the_round_stats():
    player_map = get_standard_player_map()
    payload = make_payload(player_map, [planted_round(0, "Blue", player_map)], [])

    _, _, metadata = parse_match_with_metadata(payload, match_id=1, game_id=1)

    assert metadata.rounds[1].roster == set(player_map)
    assert isinstance(metadata.rounds[1].roster, frozenset)


def test_metadata_skips_rejected_rounds_and_names_players():
    player_map = get_standard_player_map()
    payload = make_payload(
        player_map,
        [
            planted_round(0, "Blue", player_map),
            make_round(5, "elimination", "Blue", player_map),
        ],
        [],
    )
    payload["players"][0]["name"] = "EP Lime"

    _, _, metadata = parse_match_with_metadata(payload, match_id=1, game_id=1)

    assert set(metadata.rounds) == {1}
    assert metadata.players["b0"].name == "EP Lime"
    assert metadata.players["b1"].name == "b1"
