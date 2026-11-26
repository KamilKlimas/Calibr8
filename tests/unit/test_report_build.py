from datetime import UTC, datetime

import numpy as np
import pytest

from tests.support.canonical import kill, metadata_for, snapshot
from winprob.core.events import Side
from winprob.core.metadata import GameMetadata
from winprob.core.ports import ParsedGame, WinProbModel
from winprob.errors import EngineError, InputRejected
from winprob.report.build import NoRoundsToReport, build_report
from winprob.report.schema import (
    Calibration,
    CorpusSource,
    HighlightThreshold,
    ModelProvenance,
    Report,
)

PROVENANCE = ModelProvenance(
    artifact_id="0123456789abcdef",
    fold=0,
    routing="fixed_fold",
    temperature=1.08,
    calibration=Calibration(
        brier=0.158,
        logloss=0.468,
        reliability=0.0004,
        rms_gap=0.02,
        n_rows=41_700,
    ),
)
THRESHOLD = HighlightThreshold(value=0.05, quantile=0.95)
SOURCE = CorpusSource(game_id=1)
CREATED_AT = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


class ScriptedPredictor:
    def __init__(self, curves: dict[int, list[float]]) -> None:
        self.curves = curves
        self.seen_steps: list[list[int]] = []

    def predict_round(self, round_df):
        self.seen_steps.append(round_df["r_step_idx"].tolist())
        return np.array(self.curves[int(round_df["id_round"].iloc[0])])


def game(curves: dict[int, list[float]], events=(), players=("p1", "p2", "p3")):
    snapshots = [
        snapshot(1, 1, id_round=id_round, r_step_idx=step)
        for id_round, curve in curves.items()
        for step in reversed(range(len(curve)))
    ]
    return ParsedGame(
        snapshots, list(events), metadata_for(rounds=set(curves), players=players)
    )


def build(curves, events=(), predictor=None, players=("p1", "p2", "p3")) -> Report:
    return build_report(
        "cs2",
        game(curves, events, players),
        predictor or ScriptedPredictor(curves),
        PROVENANCE,
        THRESHOLD,
        SOURCE,
        CREATED_AT,
    )


def test_scripted_predictor_satisfies_the_model_protocol():
    assert isinstance(ScriptedPredictor({}), WinProbModel)


def test_curve_is_the_predictor_output_in_step_order():
    curves = {1: [0.5, 0.6, 0.9], 2: [0.5, 0.4]}
    predictor = ScriptedPredictor(curves)

    report = build(curves, predictor=predictor)

    assert predictor.seen_steps == [[0, 1, 2], [0, 1]]
    assert [p.p for p in report.rounds[0].curve] == pytest.approx([0.5, 0.6, 0.9])
    assert [p.t_ms for p in report.rounds[0].curve] == [0, 1000, 2000]


def test_report_survives_a_json_round_trip():
    report = build({1: [0.5, 0.8]}, [kill("p1", "p2", r_step_idx=1)])

    assert Report.model_validate_json(report.model_dump_json()) == report


def test_event_delta_is_the_jump_at_its_step():
    report = build({1: [0.5, 0.5, 0.8]}, [kill("p1", "p2", r_step_idx=2)])

    event = report.rounds[0].events[0]
    assert event.delta_p == pytest.approx(0.3)
    assert event.wpa == pytest.approx(0.3)
    assert event.actor_side is Side.ATTACKERS


def test_defender_kill_gives_the_defender_positive_wpa():
    report = build(
        {1: [0.5, 0.2]}, [kill("p2", "p1", r_step_idx=1, actor_side=Side.DEFENDERS)]
    )

    event = report.rounds[0].events[0]
    assert event.delta_p == pytest.approx(-0.3)
    assert event.wpa == pytest.approx(0.3)


def test_highlights_keep_events_above_the_threshold_largest_first():
    events = [
        kill("p1", "p2", r_step_idx=1),
        kill("p1", "p3", r_step_idx=2),
        kill("p3", "p1", r_step_idx=3),
    ]
    report = build({1: [0.5, 0.6, 0.62, 0.92]}, events)

    by_id = {e.event_id: e.delta_p for e in report.rounds[0].events}
    assert [round(by_id[i], 2) for i in report.rounds[0].highlights] == [0.3, 0.1]


def test_round_takes_its_attacker_from_the_metadata_and_its_winner_from_the_data():
    report = build({1: [0.5, 0.9], 4: [0.5, 0.1]})

    assert [r.id_round for r in report.rounds] == [1, 4]
    assert {r.attacking_team_id for r in report.rounds} == {"A"}
    assert all(r.attackers_won for r in report.rounds)


def test_provenance_threshold_and_teams_pass_through():
    report = build({1: [0.5, 0.9]})

    assert report.model == PROVENANCE
    assert report.highlight_threshold == THRESHOLD
    assert [t.team_id for t in report.teams] == ["A", "B"]
    assert set(report.players) == {"p1", "p2", "p3"}


def test_player_without_a_name_is_shown_by_id():
    metadata = GameMetadata.model_validate(
        {
            "teams": [{"team_id": "A", "name": "A"}, {"team_id": "B", "name": "B"}],
            "players": {"p1": {"name": "", "team_id": "A"}},
            "rounds": {1: {"attacking_team": "A", "roster": {"p1"}}},
        }
    )
    parsed = ParsedGame([snapshot(1, 1)], [], metadata)

    report = build_report(
        "cs2",
        parsed,
        ScriptedPredictor({1: [0.5]}),
        PROVENANCE,
        THRESHOLD,
        SOURCE,
        CREATED_AT,
    )

    assert report.players["p1"].name == "p1"


def test_game_without_rounds_is_rejected_as_input():
    parsed = ParsedGame([], [], metadata_for())

    with pytest.raises(NoRoundsToReport):
        build_report(
            "cs2",
            parsed,
            ScriptedPredictor({}),
            PROVENANCE,
            THRESHOLD,
            SOURCE,
            CREATED_AT,
        )
    assert issubclass(NoRoundsToReport, InputRejected)


def test_predictor_returning_the_wrong_length_is_an_engine_error():
    predictor = ScriptedPredictor({1: [0.5]})

    with pytest.raises(EngineError, match="returned 1 probabilities for 3"):
        build({1: [0.5, 0.6, 0.7]}, predictor=predictor)


def test_team_frame_follows_the_attacking_team_across_the_side_switch():
    metadata = GameMetadata.model_validate(
        {
            "teams": [{"team_id": "A", "name": "A"}, {"team_id": "B", "name": "B"}],
            "players": {
                "p1": {"name": "p1", "team_id": "A"},
                "p2": {"name": "p2", "team_id": "B"},
            },
            "rounds": {
                1: {"attacking_team": "A", "roster": {"p1", "p2"}},
                13: {"attacking_team": "B", "roster": {"p1", "p2"}},
            },
        }
    )
    curves = {1: [0.5, 0.7], 13: [0.5, 0.9]}
    snapshots = [
        snapshot(1, 1, id_round=id_round, r_step_idx=step)
        for id_round, curve in curves.items()
        for step in range(len(curve))
    ]
    events = [
        kill("p2", "p1", id_round=13, r_step_idx=1),
    ]
    parsed = ParsedGame(snapshots, events, metadata)

    report = build_report(
        "cs2",
        parsed,
        ScriptedPredictor(curves),
        PROVENANCE,
        THRESHOLD,
        SOURCE,
        CREATED_AT,
    )

    first, after_switch = report.rounds
    assert first.curve[1].p_by_team == pytest.approx({"A": 0.7, "B": 0.3})
    assert after_switch.curve[1].p_by_team == pytest.approx({"A": 0.1, "B": 0.9})
    assert after_switch.events[0].delta_p_by_team == pytest.approx(
        {"A": -0.4, "B": 0.4}
    )
