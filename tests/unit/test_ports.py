import json

import pandas as pd
import pytest

from tests.support.canonical import kill, metadata_for, snapshot
from winprob.adapters.cs2 import adapter as cs2_module
from winprob.adapters.cs2.adapter import Cs2Adapter
from winprob.adapters.valorant import adapter as valorant_module
from winprob.adapters.valorant.adapter import ValorantAdapter
from winprob.core.ports import MatchAdapter, ParsedGame, WinProbModel
from winprob.errors import EngineError
from winprob.eval.baseline import BaselineModel, fit_baseline
from winprob.seq.inference import FoldPredictor
from winprob.seq.model import SequenceModel


def test_both_adapters_satisfy_the_match_adapter_protocol(tmp_path):
    assert isinstance(Cs2Adapter(), MatchAdapter)
    assert isinstance(ValorantAdapter(tmp_path), MatchAdapter)


def test_cs2_adapter_returns_the_game_with_its_metadata(monkeypatch):
    captured = {}

    def fake_parse(demo_path, match_id, game_id):
        captured["args"] = (demo_path, match_id, game_id)
        return [], [], metadata_for()

    monkeypatch.setattr(cs2_module, "parse_demo_with_metadata", fake_parse)
    assert Cs2Adapter().parse("demo/x.dem", 4, 5) == ParsedGame([], [], metadata_for())
    assert captured["args"] == ("demo/x.dem", 4, 5)


def test_valorant_adapter_loads_the_payload_by_id(tmp_path, monkeypatch):
    (tmp_path / "abc-123.json").write_text(json.dumps({"rounds": []}), encoding="utf-8")
    captured = {}

    def fake_parse(payload, match_id, game_id):
        captured["args"] = (payload, match_id, game_id)
        return [], [], metadata_for()

    monkeypatch.setattr(valorant_module, "parse_match_with_metadata", fake_parse)
    assert ValorantAdapter(tmp_path).parse("abc-123", 6, 7) == ParsedGame(
        [], [], metadata_for()
    )
    assert captured["args"] == ({"rounds": []}, 6, 7)


def test_parsed_game_with_matching_rounds_and_known_parties_is_accepted():
    game = ParsedGame(
        [snapshot(1, 1, id_round=3)],
        [kill("p1", "p2")],
        metadata_for(rounds={3}, players={"p1", "p2"}),
    )
    assert game.metadata.rounds.keys() == {3}


def test_metadata_rounds_must_match_the_snapshot_rounds():
    with pytest.raises(EngineError, match="differ from snapshot rounds"):
        ParsedGame([snapshot(1, 1, id_round=3)], [], metadata_for(rounds={3, 4}))


def test_event_parties_must_be_listed_players():
    with pytest.raises(EngineError, match=r"missing from players: \['p2'\]"):
        ParsedGame(
            [snapshot(1, 1)],
            [kill("p1", "p2")],
            metadata_for(rounds={1}, players={"p1"}),
        )


def test_missing_valorant_payload_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        ValorantAdapter(tmp_path).parse("nie-ma-takiego", 1, 1)


def test_both_predictors_satisfy_the_win_prob_model_protocol():
    table, fallback = fit_baseline(
        pd.DataFrame(
            {
                "players_alive_att": [5, 4, 3],
                "players_alive_def": [3, 4, 5],
                "attackers_won": [True, True, False],
            }
        )
    )
    assert isinstance(BaselineModel(table, fallback), WinProbModel)
    assert isinstance(FoldPredictor(SequenceModel(), {}), WinProbModel)


def test_baseline_model_returns_the_curve_in_step_order():
    table, fallback = fit_baseline(
        pd.DataFrame(
            {
                "players_alive_att": [5, 4, 3],
                "players_alive_def": [3, 4, 5],
                "attackers_won": [True, True, False],
            }
        )
    )
    round_df = pd.DataFrame(
        {
            "r_step_idx": [2, 0, 1],
            "players_alive_att": [3, 5, 4],
            "players_alive_def": [5, 3, 4],
        }
    )
    assert BaselineModel(table, fallback).predict_round(round_df).tolist() == [
        1.0,
        1.0,
        0.0,
    ]
