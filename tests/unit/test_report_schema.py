import math
from typing import Any

import pytest
from pydantic import ValidationError

from winprob.report.schema import Report, ReportEvent


def kill(event_id: int, r_step_idx: int = 1) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "r_step_idx": r_step_idx,
        "t_ms": 900,
        "event_type": "KILL",
        "actor_id": "p1",
        "victim_id": "p2",
        "actor_side": "ATTACKERS",
        "delta_p": 0.12,
        "wpa": 0.12,
        "delta_p_by_team": {"red": 0.12, "blue": -0.12},
    }


def explosion(event_id: int) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "r_step_idx": 1,
        "t_ms": 950,
        "event_type": "EXPLODE",
        "actor_id": None,
        "victim_id": None,
        "actor_side": None,
        "delta_p": 0.3,
        "wpa": None,
        "delta_p_by_team": {"red": 0.3, "blue": -0.3},
    }


def round_data(id_round: int, first_event_id: int) -> dict[str, Any]:
    return {
        "id_round": id_round,
        "attacking_team_id": "red",
        "attackers_won": True,
        "curve": [
            {
                "r_step_idx": 0,
                "t_ms": 0,
                "p": 0.5,
                "p_by_team": {"red": 0.5, "blue": 0.5},
            },
            {
                "r_step_idx": 1,
                "t_ms": 1000,
                "p": 0.92,
                "p_by_team": {"red": 0.92, "blue": 0.08},
            },
        ],
        "events": [kill(first_event_id), explosion(first_event_id + 1)],
        "highlights": [first_event_id + 1, first_event_id],
    }


def report_data() -> dict[str, Any]:
    return {
        "game": "cs2",
        "model": {
            "fold": 0,
            "routing": "fixed_fold",
            "temperature": 1.08,
            "calibration": {
                "brier": 0.158,
                "logloss": 0.468,
                "reliability": 0.0004,
                "rms_gap": 0.02,
                "n_rows": 41_700,
            },
        },
        "highlight_threshold": {"value": 0.0147, "quantile": 0.95},
        "teams": [
            {"team_id": "red", "name": "Red"},
            {"team_id": "blue", "name": "Blue"},
        ],
        "players": {
            "p1": {"name": "alpha", "team_id": "red"},
            "p2": {"name": "bravo", "team_id": "blue"},
        },
        "rounds": [round_data(1, 0), round_data(2, 2)],
    }


def rejected(data: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        Report.model_validate(data)


def test_valid_report_survives_a_json_round_trip():
    report = Report.model_validate(report_data())
    assert report.schema_version == 1
    assert Report.model_validate_json(report.model_dump_json()) == report


def test_unknown_schema_version_is_rejected():
    data = report_data()
    data["schema_version"] = 2
    rejected(data, "schema_version")


def test_unknown_field_is_rejected():
    data = report_data()
    data["rounds"][0]["curve"][0]["alive_att"] = 5
    rejected(data, "alive_att")


@pytest.mark.parametrize("p", [math.nan, math.inf, -0.01, 1.01])
def test_probability_must_be_finite_and_in_unit_interval(p: float) -> None:
    data = report_data()
    data["rounds"][0]["curve"][1]["p"] = p
    rejected(data, "curve")


def test_nan_wpa_is_rejected_instead_of_becoming_null():
    data = report_data()
    data["rounds"][0]["events"][0]["wpa"] = math.nan
    rejected(data, "wpa")


def test_wpa_without_actor_is_rejected():
    data = report_data()
    data["rounds"][0]["events"][1]["wpa"] = 0.3
    rejected(data, "wpa must be set exactly when actor_side is set")


def test_actor_without_wpa_is_rejected():
    data = report_data()
    data["rounds"][0]["events"][0]["wpa"] = None
    rejected(data, "wpa must be set exactly when actor_side is set")


def test_curve_with_a_gap_is_rejected():
    data = report_data()
    data["rounds"][0]["curve"][1]["r_step_idx"] = 2
    rejected(data, "without gaps")


def test_event_off_the_curve_is_rejected():
    data = report_data()
    data["rounds"][0]["events"][0] = kill(0, r_step_idx=2)
    rejected(data, "sit on a step of the curve")


@pytest.mark.parametrize("highlights", [[0, 0], [7], [2]])
def test_highlights_must_be_distinct_events_of_the_round(
    highlights: list[int],
) -> None:
    data = report_data()
    data["rounds"][0]["highlights"] = highlights
    rejected(data, "distinct event_ids of this round")


def test_rejected_round_leaves_a_gap_in_id_round():
    data = report_data()
    data["rounds"][1]["id_round"] = 3
    assert [r.id_round for r in Report.model_validate(data).rounds] == [1, 3]


def test_round_numbers_start_at_one():
    data = report_data()
    data["rounds"][0]["id_round"] = 0
    rejected(data, "id_round")


@pytest.mark.parametrize("id_rounds", [(3, 2), (2, 2)])
def test_rounds_must_be_in_play_order(id_rounds: tuple[int, int]) -> None:
    data = report_data()
    for round_, id_round in zip(data["rounds"], id_rounds, strict=True):
        round_["id_round"] = id_round
    rejected(data, "play order")


@pytest.mark.parametrize("n_teams", [1, 3])
def test_report_has_exactly_two_teams(n_teams: int) -> None:
    data = report_data()
    data["teams"] = [{"team_id": f"t{i}", "name": f"Team {i}"} for i in range(n_teams)]
    rejected(data, "teams")


def test_team_ids_must_be_distinct():
    data = report_data()
    data["teams"][1]["team_id"] = "red"
    rejected(data, "distinct team_ids")


def test_player_of_an_unknown_team_is_rejected():
    data = report_data()
    data["players"]["p2"]["team_id"] = "green"
    rejected(data, "belong to one of the two teams")


def test_attacking_team_must_be_known():
    data = report_data()
    data["rounds"][1]["attacking_team_id"] = "green"
    rejected(data, "attacking_team_id")


def test_event_ids_are_unique_across_rounds():
    data = report_data()
    data["rounds"][1] = round_data(2, 0)
    rejected(data, "unique across the report")


@pytest.mark.parametrize("party", ["actor_id", "victim_id"])
def test_event_parties_must_be_listed_players(party: str) -> None:
    data = report_data()
    data["rounds"][0]["events"][0][party] = "ghost"
    rejected(data, "listed in players")


def test_nullable_event_fields_are_required_in_the_json_schema():
    schema = ReportEvent.model_json_schema()
    assert {"actor_id", "victim_id", "actor_side", "wpa"} <= set(schema["required"])


@pytest.mark.parametrize(
    "frame",
    [
        {"red": 0.92, "blue": 0.92},
        {"red": 0.08, "blue": 0.92},
        {"red": 0.92},
        {"red": 0.92, "blue": 0.08, "green": 0.0},
    ],
)
def test_curve_team_frame_must_mirror_the_attackers_frame(frame) -> None:
    data = report_data()
    data["rounds"][0]["curve"][1]["p_by_team"] = frame
    rejected(data, "p_by_team")


@pytest.mark.parametrize(
    "frame", [{"red": 0.12, "blue": 0.12}, {"red": -0.12, "blue": 0.12}]
)
def test_event_team_frame_must_mirror_the_attackers_frame(frame) -> None:
    data = report_data()
    data["rounds"][0]["events"][0]["delta_p_by_team"] = frame
    rejected(data, "delta_p_by_team")


def test_rms_gap_must_be_the_root_of_reliability() -> None:
    data = report_data()
    data["model"]["calibration"]["rms_gap"] = 0.0004
    rejected(data, "rms_gap")
