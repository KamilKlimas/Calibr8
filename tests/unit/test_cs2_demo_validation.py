from pathlib import Path

import pandas as pd
import pytest

from winprob.adapters.cs2.constants import BOMB_TIME_SEC, DEMO_MAGIC, TICKRATE
from winprob.adapters.cs2.frames import DemoUnreadable, load_demo_frames
from winprob.adapters.cs2.validation import (
    MatchStartMissing,
    NotADemo,
    TickrateMismatch,
    TruncatedDemo,
    resolve_match_start_tick,
    verify_demo_header,
    verify_tickrate,
)
from winprob.errors import InputRejected

LABEL = "[M:1 G:2]"

BODY = bytes(48)
SIZE = 16 + len(BODY)


def write(tmp_path: Path, content: bytes) -> str:
    path = tmp_path / "upload.dem"
    path.write_bytes(content)
    return str(path)


def demo(file_info_offset: int, body: bytes = BODY) -> bytes:
    return DEMO_MAGIC + file_info_offset.to_bytes(4, "little") + bytes(4) + body


def clock(rate: float, n_ticks: int = 400, players: int = 2) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"tick": tick, "game_time": tick / rate}
            for tick in range(n_ticks)
            for _ in range(players)
        ]
    )


def at(*ticks: int) -> pd.DataFrame:
    return pd.DataFrame({"tick": list(ticks)})


def check(
    ticks: pd.DataFrame,
    planted: pd.DataFrame | None = None,
    exploded: pd.DataFrame | None = None,
) -> None:
    verify_tickrate(
        ticks,
        pd.DataFrame() if planted is None else planted,
        pd.DataFrame() if exploded is None else exploded,
        label=LABEL,
    )


def test_match_start_is_the_last_announcement():
    assert resolve_match_start_tick(at(5, 300, 120), label=LABEL) == 300


def test_missing_match_start_raises_with_label():
    with pytest.raises(
        MatchStartMissing, match=r"^\[M:1 G:2\] The demo has no match start"
    ):
        resolve_match_start_tick(pd.DataFrame(), label=LABEL)


def test_validation_errors_are_input_rejected():
    assert issubclass(MatchStartMissing, InputRejected)
    assert issubclass(TickrateMismatch, InputRejected)


@pytest.mark.parametrize("rate", [TICKRATE, 62, 66])
def test_game_clock_within_tolerance_passes(rate: float) -> None:
    check(clock(rate))


@pytest.mark.parametrize("rate", [32, 60, 68, 128])
def test_game_clock_outside_tolerance_raises(rate: float) -> None:
    with pytest.raises(TickrateMismatch, match=r"^\[M:1 G:2\] Tickrate mismatch:"):
        check(clock(rate))


def test_one_row_per_player_does_not_distort_the_clock():
    check(clock(TICKRATE, players=10))


def test_frozen_clock_cannot_be_measured():
    frozen = pd.DataFrame({"tick": range(100), "game_time": [7.0] * 100})
    with pytest.raises(TickrateMismatch, match="can't measure tickrate"):
        check(frozen)


def test_single_tick_cannot_be_measured():
    with pytest.raises(TickrateMismatch, match="can't measure tickrate"):
        check(clock(TICKRATE, n_ticks=1))


@pytest.mark.parametrize(
    "fuse_ticks",
    [BOMB_TIME_SEC * 61, BOMB_TIME_SEC * TICKRATE, BOMB_TIME_SEC * 67],
)
def test_bomb_timer_within_tolerance_passes(fuse_ticks: int) -> None:
    check(clock(TICKRATE), at(1000), at(1000 + fuse_ticks))


@pytest.mark.parametrize(
    "fuse_ticks",
    [BOMB_TIME_SEC * 61 - 1, BOMB_TIME_SEC * 67 + 1, BOMB_TIME_SEC * 128],
)
def test_bomb_timer_outside_tolerance_raises(fuse_ticks: int) -> None:
    with pytest.raises(TickrateMismatch, match=r"^\[M:1 G:2\] Tickrate mismatch:"):
        check(clock(TICKRATE), at(1000), at(1000 + fuse_ticks))


def test_bomb_check_skipped_without_an_explosion():
    check(clock(TICKRATE), at(1000), pd.DataFrame())


def test_bomb_check_skipped_when_the_explosion_precedes_every_plant():
    check(clock(TICKRATE), at(5000), at(1000))


def test_bomb_check_uses_the_last_plant_before_the_explosion():
    check(clock(TICKRATE), at(500, 1000), at(1000 + BOMB_TIME_SEC * TICKRATE))


def test_bomb_check_samples_only_the_first_explosion():
    planted = at(1000, 20000)
    exploded = at(1000 + BOMB_TIME_SEC * TICKRATE, 20000 + BOMB_TIME_SEC * 128)
    check(clock(TICKRATE), planted, exploded)


def test_header_pointing_inside_the_file_passes(tmp_path):
    verify_demo_header(write(tmp_path, demo(SIZE - 18)))


@pytest.mark.parametrize("offset", [0, SIZE, SIZE + 1, 2**32 - 1])
def test_file_info_outside_the_file_means_truncated(tmp_path, offset: int) -> None:
    with pytest.raises(TruncatedDemo, match="^Demo is truncated"):
        verify_demo_header(write(tmp_path, demo(offset)))


def test_magic_without_the_offset_is_truncated(tmp_path):
    with pytest.raises(TruncatedDemo):
        verify_demo_header(write(tmp_path, DEMO_MAGIC + b"\x01"))


@pytest.mark.parametrize("content", [b"", b"PBDEM", b"PK\x03\x04" + bytes(60)])
def test_file_without_the_magic_is_not_a_demo(tmp_path, content: bytes) -> None:
    with pytest.raises(NotADemo):
        verify_demo_header(write(tmp_path, content))


def test_missing_file_is_an_os_error_not_a_rejection(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_demo_header(str(tmp_path / "missing.dem"))


def test_parser_failure_becomes_unreadable_demo(tmp_path):
    body = b"\xff" * 256
    path = write(tmp_path, demo(16 + len(body) - 18, body))
    with pytest.raises(DemoUnreadable, match="^Demo could not be parsed"):
        load_demo_frames(path)


def test_file_errors_are_input_rejected():
    assert issubclass(NotADemo, InputRejected)
    assert issubclass(TruncatedDemo, InputRejected)
    assert issubclass(DemoUnreadable, InputRejected)
