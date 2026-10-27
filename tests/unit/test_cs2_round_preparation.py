import pandas as pd
import pytest

from winprob.adapters.cs2.constants import MAX_ROUND_SEC, TICKRATE
from winprob.adapters.cs2.frames import DemoFrames, RoundFrames, slice_round
from winprob.adapters.cs2.rounds import (
    build_round_events,
    build_sampling_moments,
    is_round_too_long,
)


def at(*ticks: int, **columns: list) -> pd.DataFrame:
    return pd.DataFrame({"tick": list(ticks), **columns})


def round_frames(
    deaths: tuple = (),
    plants: tuple = (),
    defuses: tuple = (),
    explosions: tuple = (),
) -> RoundFrames:
    return RoundFrames(
        ticks=at(0),
        deaths=at(*deaths),
        plants=at(*plants),
        defuses=at(*defuses),
        explosions=at(*explosions),
    )


def demo(**overrides: pd.DataFrame) -> DemoFrames:
    fields = {
        name: at()
        for name in (
            "ticks",
            "round_start",
            "round_freeze_end",
            "round_end",
            "player_death",
            "bomb_planted",
            "bomb_defused",
            "bomb_exploded",
            "match_start",
            "clans",
        )
    }
    fields.update(overrides)
    return DemoFrames(**fields)


def test_slice_keeps_both_boundaries():
    frames = demo(
        ticks=at(99, 100, 150, 200, 201),
        player_death=at(100, 200, 201),
        bomb_planted=at(99, 150),
        bomb_defused=at(200),
        bomb_exploded=at(201),
    )
    sliced = slice_round(frames, 100, 200)
    assert sliced.ticks["tick"].tolist() == [100, 150, 200]
    assert sliced.deaths["tick"].tolist() == [100, 200]
    assert sliced.plants["tick"].tolist() == [150]
    assert sliced.defuses["tick"].tolist() == [200]
    assert sliced.explosions.empty


def test_slice_tolerates_event_frames_without_columns():
    frames = demo(
        ticks=at(100),
        player_death=at(100),
        bomb_planted=pd.DataFrame(),
        bomb_defused=pd.DataFrame(),
        bomb_exploded=pd.DataFrame(),
    )
    sliced = slice_round(frames, 0, 200)
    assert sliced.plant_tick is None
    assert sliced.defuse_tick is None
    assert sliced.explode_tick is None


def test_first_event_ticks_are_plain_ints():
    frames = round_frames(plants=(300, 500), defuses=(700,))
    assert frames.plant_tick == 300
    assert isinstance(frames.plant_tick, int)
    assert frames.defuse_tick == 700
    assert frames.explode_tick is None


def test_round_events_are_tagged_in_a_fixed_order():
    frames = RoundFrames(
        ticks=at(0),
        deaths=at(120, user_steamid=["v"], attacker_steamid=["a"]),
        plants=at(110, user_steamid=["p"]),
        defuses=at(),
        explosions=at(130),
    )
    events = build_round_events(frames)
    assert events["event_type"].tolist() == [
        "player_death",
        "bomb_planted",
        "bomb_exploded",
    ]
    assert events["tick"].tolist() == [120, 110, 130]
    assert pd.api.types.is_integer_dtype(events["tick"])
    assert "event_type" not in frames.deaths.columns


def test_round_without_events_gets_the_empty_event_frame():
    events = build_round_events(round_frames())
    assert events.empty
    assert list(events.columns) == [
        "tick",
        "event_type",
        "attacker_steamid",
        "user_steamid",
    ]


def test_max_round_is_clock_plus_bomb_plus_margin():
    assert MAX_ROUND_SEC == 160


@pytest.mark.parametrize(
    ("duration_ticks", "expected"),
    [
        (MAX_ROUND_SEC * TICKRATE, False),
        ((MAX_ROUND_SEC + 1) * TICKRATE - 1, False),
        ((MAX_ROUND_SEC + 1) * TICKRATE, True),
    ],
)
def test_round_length_is_judged_in_whole_seconds(duration_ticks: int, expected: bool):
    assert is_round_too_long(1000, 1000 + duration_ticks) is expected


def test_moments_are_whole_seconds_without_the_end_tick():
    moments = build_sampling_moments(1000, 1000 + 3 * TICKRATE, round_frames())
    assert moments == [1000, 1064, 1128]


def test_event_between_seconds_gets_its_own_moment():
    moments = build_sampling_moments(1000, 1192, round_frames(deaths=(1100,)))
    assert moments == [1000, 1064, 1100, 1128]


def test_event_on_a_whole_second_is_not_duplicated():
    frames = round_frames(deaths=(1064,), plants=(1064,))
    assert build_sampling_moments(1000, 1192, frames) == [1000, 1064, 1128]


def test_event_on_the_end_tick_is_sampled():
    moments = build_sampling_moments(1000, 1192, round_frames(explosions=(1192,)))
    assert moments[-1] == 1192


def test_every_death_is_sampled():
    moments = build_sampling_moments(1000, 1192, round_frames(deaths=(1010, 1020)))
    assert {1010, 1020} <= set(moments)


def test_only_the_first_plant_is_sampled():
    moments = build_sampling_moments(1000, 1192, round_frames(plants=(1010, 1020)))
    assert 1010 in moments
    assert 1020 not in moments
