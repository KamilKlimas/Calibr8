import pandas as pd
import pytest

from winprob.adapters.cs2.constants import ROUND_TIME, TICKRATE
from winprob.adapters.cs2.rounds import RoundContext
from winprob.adapters.cs2.snapshots import (
    NoPlayersAlive,
    SideTotals,
    TooManyPlayersAlive,
    build_round_snapshots,
    objective_clock,
    side_totals,
    verify_alive_counts,
)
from winprob.errors import EngineError

LABEL = "[M:1 G:2]"
REAL = {"1", "2", "3", "4"}


def player(
    tick: int,
    steamid: object,
    side: str,
    alive: bool = True,
    coach: int = 0,
    equip: int = 1000,
    health: int = 100,
) -> dict:
    return {
        "tick": tick,
        "steamid": steamid,
        "side": side,
        "team_num": 2 if side == "T" else 3,
        "is_alive": alive,
        "is_coach_team": coach,
        "current_equip_value": equip,
        "health": health,
    }


def frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_side_totals_count_only_living_real_players():
    players = frame(
        player(0, "1", "T", equip=1000, health=100),
        player(0, "2", "T", alive=False, equip=5000, health=0),
        player(0, "3", "T", coach=2),
        player(0, "9", "T"),
        player(0, "4", "CT", equip=2000, health=50),
    )
    assert side_totals(players, "T", REAL) == SideTotals(1, 1000, 100)
    assert side_totals(players, "CT", REAL) == SideTotals(1, 2000, 50)


def test_numeric_steamids_match_the_string_player_set():
    players = frame(player(0, 1, "T"), player(0, 4, "CT"))
    assert side_totals(players, "T", REAL).alive == 1
    assert side_totals(players, "CT", REAL).alive == 1


def test_empty_side_totals_are_plain_zeros():
    totals = side_totals(frame(player(0, "4", "CT")), "T", REAL)
    assert totals == SideTotals(alive=0, equipment=0, health=0)
    values = (totals.alive, totals.equipment, totals.health)
    assert all(type(value) is int for value in values)


@pytest.mark.parametrize(
    ("tick", "plant_tick", "expected"),
    [
        (1000, None, (False, ROUND_TIME, 0)),
        (1000 + 120 * TICKRATE, None, (False, 0, 0)),
        (1000 + 10 * TICKRATE - 1, 1000 + 10 * TICKRATE, (False, ROUND_TIME - 9, 0)),
        (1000 + 10 * TICKRATE, 1000 + 10 * TICKRATE, (True, 0, 40)),
        (1000 + 55 * TICKRATE, 1000 + 10 * TICKRATE, (True, 0, 0)),
    ],
)
def test_objective_clock(tick: int, plant_tick: int | None, expected: tuple) -> None:
    result = objective_clock(tick, plant_tick, 1000)
    assert result == expected
    assert type(result[0]) is bool
    assert type(result[1]) is int and type(result[2]) is int


def test_nobody_alive_before_round_end_is_an_engine_error():
    with pytest.raises(NoPlayersAlive, match="No players alive at tick 500 before"):
        verify_alive_counts(
            frame(player(500, "1", "T", alive=False)),
            SideTotals(0, 0, 0),
            SideTotals(0, 0, 0),
            tick=500,
            end_tick=600,
            real_players=REAL,
            label=LABEL,
        )
    assert issubclass(NoPlayersAlive, EngineError)


def test_nobody_alive_on_the_end_tick_is_allowed():
    verify_alive_counts(
        frame(player(600, "1", "T", alive=False)),
        SideTotals(0, 0, 0),
        SideTotals(0, 0, 0),
        tick=600,
        end_tick=600,
        real_players=REAL,
        label=LABEL,
    )


@pytest.mark.parametrize(("attackers", "raises"), [(5, False), (6, True)])
def test_more_than_ten_alive_is_an_engine_error(attackers: int, raises: bool) -> None:
    players = frame(player(0, "1", "T"))
    sides = (SideTotals(attackers, 0, 0), SideTotals(5, 0, 0))
    kwargs = dict(tick=0, end_tick=100, real_players=REAL, label=LABEL)
    if not raises:
        verify_alive_counts(players, *sides, **kwargs)
        return
    with pytest.raises(TooManyPlayersAlive, match="11 players alive at tick 0"):
        verify_alive_counts(players, *sides, **kwargs)
    assert issubclass(TooManyPlayersAlive, EngineError)


def round_ticks() -> pd.DataFrame:
    return frame(
        player(1000, "1", "T"),
        player(1000, "4", "CT"),
        player(1064, "1", "T"),
        player(1064, "4", "CT", alive=False, health=0),
        player(1128, "1", "T"),
        player(1128, "4", "CT", alive=False, health=0),
    )


CONTEXT = RoundContext(
    match_id=7,
    game_id=8,
    id_round=3,
    freeze_end_tick=1000,
    end_tick=1192,
    attackers_won=True,
    label=LABEL,
)


def snapshots(plant_tick: int | None):
    return build_round_snapshots(
        round_ticks(),
        [1000, 1064, 1100, 1128],
        CONTEXT,
        real_players=REAL,
        plant_tick=plant_tick,
    )


def test_moments_without_tick_rows_get_no_snapshot_and_no_step():
    snaps, step_by_tick = snapshots(None)
    assert [s.r_step_idx for s in snaps] == [0, 1, 2]
    assert step_by_tick == {1000: 0, 1064: 1, 1128: 2}
    assert [s.r_sec for s in snaps] == [0, 1, 2]
    assert [s.round_time_ms for s in snaps] == [0, 1000, 2000]


def test_snapshots_carry_counts_ids_and_label():
    snaps, _ = snapshots(None)
    alive = [(s.players_alive_att, s.players_alive_def) for s in snaps]
    assert alive == [(1, 1), (1, 0), (1, 0)]
    assert [s.health_def for s in snaps] == [100, 0, 0]
    ids = {(s.id_match, s.id_game, s.id_round, s.attackers_won) for s in snaps}
    assert ids == {(7, 8, 3, True)}


def test_snapshots_follow_the_plant():
    snaps, _ = snapshots(1064)
    assert [s.objective_planted for s in snaps] == [False, True, True]
    assert [s.pre_plant_time_left for s in snaps] == [ROUND_TIME, 0, 0]
    assert [s.post_plant_time_left for s in snaps] == [0, 40, 39]
