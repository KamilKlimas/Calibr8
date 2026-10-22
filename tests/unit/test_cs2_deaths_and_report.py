import logging
import re

import pandas as pd
import pytest

from winprob.adapters.cs2.rounds import RejectionReport
from winprob.adapters.cs2.validation import (
    NoPlayersFound,
    collect_real_players,
    drop_deaths_without_victim,
)
from winprob.errors import InputRejected

LABEL = "[M:1 G:2]"
LOGGER = "winprob.adapters.cs2.rounds"


def deaths(victims: list, attackers: list | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tick": range(len(victims)),
            "user_steamid": victims,
            "attacker_steamid": attackers or ["9"] * len(victims),
        }
    )


def logged(caplog: pytest.LogCaptureFixture, report: RejectionReport) -> list[str]:
    caplog.set_level(logging.INFO, logger=LOGGER)
    caplog.clear()
    report.log(LABEL)
    return [record.getMessage() for record in caplog.records]


def test_deaths_without_victim_are_dropped_and_counted():
    kept, dropped = drop_deaths_without_victim(deaths(["1", None, "", "2"]))
    assert dropped == 2
    assert kept["user_steamid"].tolist() == ["1", "2"]


def test_nan_victim_counts_as_missing():
    kept, dropped = drop_deaths_without_victim(deaths(["1", float("nan")]))
    assert dropped == 1
    assert kept["user_steamid"].tolist() == ["1"]


def test_complete_deaths_come_back_as_the_same_frame():
    frame = deaths(["1", "2"])
    kept, dropped = drop_deaths_without_victim(frame)
    assert dropped == 0
    assert kept is frame


def test_only_victimless_deaths_leave_an_empty_frame():
    kept, dropped = drop_deaths_without_victim(deaths([None, ""]))
    assert dropped == 2
    assert kept.empty


def test_empty_frame_passes_through():
    frame = pd.DataFrame()
    kept, dropped = drop_deaths_without_victim(frame)
    assert dropped == 0
    assert kept is frame


def test_real_players_are_victims_and_attackers():
    players = collect_real_players(deaths(["1", "2"], ["3", "1"]), label=LABEL)
    assert players == {"1", "2", "3"}


def test_no_deaths_raise_no_players_found():
    expected = "^" + re.escape(LABEL) + " No players found in deaths$"
    with pytest.raises(NoPlayersFound, match=expected):
        collect_real_players(pd.DataFrame(), label=LABEL)
    assert issubclass(NoPlayersFound, InputRejected)


def test_clean_report_logs_nothing(caplog):
    assert logged(caplog, RejectionReport()) == []


def test_dropped_deaths_are_not_repeated_in_the_report(caplog):
    assert logged(caplog, RejectionReport(deaths_without_victim=3)) == []


def test_freeze_end_candidates_are_logged_only_when_present(caplog):
    assert logged(caplog, RejectionReport(multiple_freeze_end_candidates=0)) == []
    assert logged(caplog, RejectionReport(multiple_freeze_end_candidates=2)) == [
        "[M:1 G:2] Rounds with multiple round_freeze_end candidates: 2"
    ]


def test_report_logs_each_reason_in_order(caplog):
    report = RejectionReport(
        aborted=[700],
        missing_freeze_end=[(2, 3)],
        multiple_freeze_end_candidates=1,
        empty_ticks=[(2, 4)],
        too_long=[(2, 6)],
        non_monotonic=[(2, 5)],
    )
    assert logged(caplog, report) == [
        "[M:1 G:2] Rejected (aborted, no winner) at round_end ticks: [700]",
        "[M:1 G:2] Rejected (missing round_freeze_end): [(2, 3)]",
        "[M:1 G:2] Rounds with multiple round_freeze_end candidates: 1",
        "[M:1 G:2] Rejected (tick): [(2, 4)]",
        "[M:1 G:2] Rejected (mono): [(2, 5)]",
        "[M:1 G:2] Time rejected: [(2, 6)]",
    ]
