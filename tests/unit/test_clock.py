import pytest

from winprob.core.clock import objective_clock


@pytest.mark.parametrize(
    ("elapsed_ms", "plant_ms", "expected"),
    [
        (0, None, (False, 115, 0)),
        (120_000, None, (False, 0, 0)),
        (9_999, 10_000, (False, 106, 0)),
        (10_000, 10_000, (True, 0, 40)),
        (10_999, 10_000, (True, 0, 40)),
        (55_000, 10_000, (True, 0, 0)),
    ],
)
def test_objective_clock(
    elapsed_ms: int, plant_ms: int | None, expected: tuple
) -> None:
    result = objective_clock(elapsed_ms, plant_ms, 115, 40)
    assert result == expected
    assert type(result[0]) is bool
    assert type(result[1]) is int and type(result[2]) is int


def test_timers_come_from_the_caller():
    assert objective_clock(0, None, 100, 45) == (False, 100, 0)
    assert objective_clock(20_000, 20_000, 100, 45) == (True, 0, 45)
