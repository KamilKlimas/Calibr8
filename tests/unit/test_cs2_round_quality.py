import pytest

from winprob.adapters.cs2.adapter import has_monotonic_alive_count
from winprob.core.state import RoundSnapshot


def snapshot(step: int, alive_att: int, alive_def: int) -> RoundSnapshot:
    return RoundSnapshot(
        id_match=1,
        id_round=0,
        id_game=1,
        round_time_ms=step * 1000,
        r_step_idx=step,
        r_sec=step,
        health_att=alive_att * 100,
        health_def=alive_def * 100,
        players_alive_att=alive_att,
        players_alive_def=alive_def,
        eq_value_att=0,
        eq_value_def=0,
        pre_plant_time_left=0,
        post_plant_time_left=0,
        objective_planted=False,
        attackers_won=True,
    )


def build(counts: list[tuple[int, int]]) -> list[RoundSnapshot]:
    return [snapshot(step, att, dfd) for step, (att, dfd) in enumerate(counts)]


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([], True),
        ([(5, 5)], True),
        ([(5, 5), (5, 5), (5, 5)], True),
        ([(5, 5), (4, 5), (4, 4), (0, 4)], True),
        ([(5, 5), (4, 5), (5, 5)], False),
        ([(4, 5), (5, 5)], False),
        ([(5, 5), (5, 4), (5, 5)], False),
        ([(5, 5), (4, 4), (3, 3), (3, 4)], False),
    ],
)
def test_has_monotonic_alive_count(
    counts: list[tuple[int, int]],
    expected: bool,
) -> None:
    assert has_monotonic_alive_count(build(counts)) is expected


def test_gate_rejects_the_freeze_window_pattern():
    assert has_monotonic_alive_count(build([(4, 5), (5, 5), (5, 5)])) is False


def test_gate_accepts_a_clean_round():
    assert has_monotonic_alive_count(build([(5, 5), (5, 4), (4, 4), (4, 0)])) is True
