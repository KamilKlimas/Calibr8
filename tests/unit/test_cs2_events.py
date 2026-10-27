import pandas as pd
import pytest

from winprob.adapters.cs2.event_log import (
    AnomalousEvents,
    SideMappingFailed,
    build_side_map,
    canonical_event,
    emit_events,
)
from winprob.adapters.cs2.rounds import RoundContext, UnexpectedWinner, get_round_bounds
from winprob.core.events import EventType, Side
from winprob.errors import EngineError, InputRejected

CONTEXT = RoundContext(
    match_id=1,
    game_id=2,
    id_round=3,
    freeze_end_tick=1000,
    end_tick=2000,
    attackers_won=True,
    label="[M:1 G:2]",
)


def row(event_type: str, **extra: object) -> pd.Series:
    return pd.Series({"tick": 1064, "event_type": event_type, **extra})


def frame(*rows: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([dict(r) for r in rows])


def test_kill_carries_actor_and_victim():
    death = row("player_death", attacker_steamid="1", user_steamid="2")
    assert canonical_event(death) == (EventType.KILL, "1", "2")


@pytest.mark.parametrize("attacker", ["", float("nan"), None])
def test_death_without_an_actor(attacker: object) -> None:
    death = row("player_death", attacker_steamid=attacker, user_steamid="2")
    assert canonical_event(death) == (EventType.DEATH_NO_ACTOR, None, "2")


def test_objective_events():
    plant = row("bomb_planted", user_steamid="1")
    defuse = row("bomb_defused", user_steamid="4")
    assert canonical_event(plant) == (EventType.PLANT, "1", None)
    assert canonical_event(defuse) == (EventType.DEFUSE, "4", None)
    assert canonical_event(row("bomb_exploded")) == (EventType.EXPLODE, None, None)


def test_unknown_event_type_has_no_canonical_form():
    assert canonical_event(row("round_start")) is None


def test_emitted_event_takes_its_step_and_time_from_the_round():
    death = row("player_death", attacker_steamid="1", user_steamid="2")
    events = emit_events(frame(death), CONTEXT, {1064: 7}, {"1": Side.ATTACKERS})
    assert len(events) == 1
    event = events[0]
    assert (event.id_match, event.id_game, event.id_round) == (1, 2, 3)
    assert event.r_step_idx == 7
    assert event.round_time_ms == 1000
    assert event.event_type is EventType.KILL
    assert event.actor_side is Side.ATTACKERS


def test_no_events_means_no_anomalies():
    assert emit_events(frame(), CONTEXT, {}, {}) == []


def test_event_on_a_tick_without_a_snapshot_is_an_anomaly():
    death = row("player_death", attacker_steamid="1", user_steamid="2")
    with pytest.raises(AnomalousEvents, match="1 anomalous events") as excinfo:
        emit_events(frame(death), CONTEXT, {2000: 0}, {"1": Side.ATTACKERS})
    anomaly = excinfo.value.anomalies[0]
    assert anomaly.reason == "tick not in step_dict_by_tick"
    assert (anomaly.id_match, anomaly.id_game, anomaly.id_round) == (1, 2, 3)
    assert (anomaly.tick, anomaly.round_time_ms) == (1064, 1000)
    assert issubclass(AnomalousEvents, EngineError)


def test_unknown_event_type_is_an_anomaly():
    with pytest.raises(AnomalousEvents, match="unknown event_type") as excinfo:
        emit_events(frame(row("round_start")), CONTEXT, {1064: 0}, {})
    assert excinfo.value.anomalies[0].event_type == "round_start"


def test_actor_outside_the_side_map_is_an_anomaly():
    death = row("player_death", attacker_steamid="9", user_steamid="2")
    with pytest.raises(AnomalousEvents, match="missing in player_side_map") as excinfo:
        emit_events(frame(death), CONTEXT, {1064: 0}, {"1": Side.ATTACKERS})
    assert "actor 9" in excinfo.value.anomalies[0].reason


def ticks(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_side_map_keys_are_strings_even_for_numeric_steamids():
    frame = ticks(
        {"steamid": 1, "team_num": 2, "is_coach_team": 0},
        {"steamid": 2, "team_num": 3, "is_coach_team": 0},
    )
    assert build_side_map(frame, {"1", "2"}) == {
        "1": Side.ATTACKERS,
        "2": Side.DEFENDERS,
    }


def test_side_map_values_are_side_members_not_plain_strings():
    frame = ticks(
        {"steamid": 1, "team_num": 2, "is_coach_team": 0},
        {"steamid": 2, "team_num": 3, "is_coach_team": 0},
    )
    side_map = build_side_map(frame, {"1", "2"})
    assert side_map["1"] is Side.ATTACKERS
    assert side_map["2"] is Side.DEFENDERS


def test_player_on_two_teams_is_rejected():
    frame = ticks(
        {"steamid": "1", "team_num": 2, "is_coach_team": 0},
        {"steamid": "1", "team_num": 3, "is_coach_team": 0},
    )
    with pytest.raises(SideMappingFailed, match="multiple teams"):
        build_side_map(frame, {"1"})


def test_unknown_team_number_is_rejected():
    frame = ticks({"steamid": "1", "team_num": 1, "is_coach_team": 0})
    with pytest.raises(SideMappingFailed, match="no side mapping"):
        build_side_map(frame, {"1"})
    assert issubclass(SideMappingFailed, InputRejected)


def bounds_frames(winner: object):
    return (
        pd.DataFrame({"tick": [100]}),
        pd.DataFrame({"tick": [200]}),
        pd.DataFrame({"tick": [500], "winner": [winner]}),
    )


def test_rounds_pair_start_freeze_end_and_end():
    bounds, missing, multiple, aborted = get_round_bounds(*bounds_frames("T"))
    assert [(b["start_tick"], b["freeze_end_tick"], b["end_tick"]) for b in bounds] == [
        (100, 200, 500)
    ]
    assert missing == []
    assert multiple == 0
    assert aborted == []


def test_unexpected_winner_is_rejected():
    with pytest.raises(UnexpectedWinner, match="Unexpected winner value: X"):
        get_round_bounds(*bounds_frames("X"))
    assert issubclass(UnexpectedWinner, InputRejected)


def test_missing_winner_skips_the_round_and_reports_it():
    bounds, _, _, aborted = get_round_bounds(*bounds_frames(float("nan")))
    assert bounds == []
    assert aborted == [500]


def match(winners: list[object], freeze_ends: list[int] | None = None):
    starts = [1000 * i + 100 for i in range(len(winners))]
    return (
        pd.DataFrame({"tick": starts}),
        pd.DataFrame(
            {"tick": freeze_ends or [start + 100 for start in starts]},
        ),
        pd.DataFrame({"tick": [s + 500 for s in starts], "winner": winners}),
    )


def test_aborted_round_does_not_shift_later_rounds():
    nan = float("nan")
    bounds, _, _, aborted = get_round_bounds(*match(["T", nan, "CT", "T"]))
    assert [b["id_round"] for b in bounds] == [1, 2, 3]
    assert aborted == [1600]


def test_round_without_freeze_end_still_takes_its_number():
    bounds, missing, _, _ = get_round_bounds(
        *match(["T", "CT", "T"], freeze_ends=[200, 2200])
    )
    assert [b["id_round"] for b in bounds] == [1, 3]
    assert missing == [(2, 1100)]


def test_numbering_starts_at_the_match_start():
    nan = float("nan")
    bounds, _, _, aborted = get_round_bounds(
        *match(["T", nan, "CT", "T"]), match_start_tick=2300
    )
    assert [(b["id_round"], b["start_tick"]) for b in bounds] == [(1, 2100), (2, 3100)]
    assert aborted == []
