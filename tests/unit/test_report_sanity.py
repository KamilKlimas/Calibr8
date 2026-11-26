import pytest

from winprob.errors import EngineError
from winprob.report.sanity import (
    END_AGREEMENT_FLOOR,
    ImplausibleReport,
    check_end_agreement,
    end_agreement,
)
from winprob.report.schema import Report


def report_with(endings: list[tuple[float, bool]]) -> Report:
    return Report.model_validate(
        {
            "game": "cs2",
            "source": {"kind": "corpus", "game_id": 1},
            "created_at": "2026-11-26T12:00:00Z",
            "model": {
                "artifact_id": "0123456789abcdef",
                "fold": 0,
                "routing": "out_of_fold",
                "temperature": 1.0,
                "calibration": {
                    "brier": 0.16,
                    "logloss": 0.47,
                    "reliability": 0.0009,
                    "rms_gap": 0.03,
                    "n_rows": 100,
                },
            },
            "highlight_threshold": {"value": 0.015, "quantile": 0.95},
            "teams": [
                {"team_id": "A", "name": "A"},
                {"team_id": "B", "name": "B"},
            ],
            "players": {},
            "rounds": [
                {
                    "id_round": i + 1,
                    "attacking_team_id": "A",
                    "attackers_won": won,
                    "curve": [
                        {
                            "r_step_idx": 0,
                            "t_ms": 0,
                            "p": 0.5,
                            "p_by_team": {"A": 0.5, "B": 0.5},
                        },
                        {
                            "r_step_idx": 1,
                            "t_ms": 1000,
                            "p": p_last,
                            "p_by_team": {"A": p_last, "B": 1 - p_last},
                        },
                    ],
                    "events": [],
                    "highlights": [],
                }
                for i, (p_last, won) in enumerate(endings)
            ],
        }
    )


def test_agreement_counts_rounds_ending_on_the_winners_side():
    report = report_with([(0.9, True), (0.1, False), (0.8, False), (0.3, True)])

    assert end_agreement(report) == pytest.approx(0.5)


def test_a_flipped_attacker_frame_falls_far_below_the_floor():
    flipped = report_with([(0.95, False), (0.02, True), (0.9, False)])

    assert end_agreement(flipped) < END_AGREEMENT_FLOOR


def test_a_report_below_the_floor_is_an_engine_error():
    flipped = report_with([(0.95, False), (0.02, True), (0.9, False)])

    with pytest.raises(ImplausibleReport, match="0% of rounds"):
        check_end_agreement(flipped)
    assert issubclass(ImplausibleReport, EngineError)


def test_a_report_exactly_at_the_floor_passes():
    endings = [(0.9, True)] * 4 + [(0.9, False)]

    assert check_end_agreement(report_with(endings)) == pytest.approx(0.8)
