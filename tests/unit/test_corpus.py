import logging

import pandas as pd
import pytest

from winprob.core.events import EventType, RoundEvent
from winprob.core.state import RoundSnapshot
from winprob.corpus import (
    ManifestEntry,
    build_corpus,
    read_cs2_manifest,
    read_valorant_manifest,
)
from winprob.errors import EngineError, InputRejected


class Rejected(InputRejected):
    pass


def snapshot(match_id: int, game_id: int) -> RoundSnapshot:
    return RoundSnapshot(
        id_match=match_id,
        id_round=1,
        id_game=game_id,
        round_time_ms=0,
        r_step_idx=0,
        r_sec=0,
        health_att=500,
        health_def=500,
        players_alive_att=5,
        players_alive_def=5,
        eq_value_att=0,
        eq_value_def=0,
        pre_plant_time_left=115,
        post_plant_time_left=0,
        objective_planted=False,
        attackers_won=True,
    )


def explosion(match_id: int, game_id: int) -> RoundEvent:
    return RoundEvent(
        id_match=match_id,
        id_round=1,
        id_game=game_id,
        round_time_ms=0,
        r_step_idx=0,
        event_type=EventType.EXPLODE,
    )


class FakeAdapter:
    def __init__(self, failures: dict | None = None) -> None:
        self.failures = failures or {}
        self.calls: list[str] = []

    def parse(self, source: str, match_id: int, game_id: int):
        self.calls.append(source)
        if source in self.failures:
            raise self.failures[source]
        return [snapshot(match_id, game_id)], [explosion(match_id, game_id)]


ENTRIES = [
    ManifestEntry("a", 1, 1),
    ManifestEntry("b", 1, 2),
    ManifestEntry("c", 2, 3),
]


def test_corpus_writes_both_datasets(tmp_path):
    snaps_path, events_path = tmp_path / "s.parquet", tmp_path / "e.parquet"
    snaps, events, skipped = build_corpus(
        FakeAdapter(), ENTRIES, snaps_path, events_path
    )
    assert len(snaps) == 3
    assert len(events) == 3
    assert skipped == []
    pd.testing.assert_frame_equal(pd.read_parquet(snaps_path), snaps)
    pd.testing.assert_frame_equal(pd.read_parquet(events_path), events)
    assert snaps["id_game"].tolist() == [1, 2, 3]


def test_rejected_match_is_skipped_and_the_build_goes_on(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="winprob.corpus")
    adapter = FakeAdapter({"b": Rejected("unreadable demo")})
    snaps, _, skipped = build_corpus(
        adapter, ENTRIES, tmp_path / "s.parquet", tmp_path / "e.parquet"
    )
    assert adapter.calls == ["a", "b", "c"]
    assert skipped == [ENTRIES[1]]
    assert snaps["id_game"].tolist() == [1, 3]
    assert "Skipping b (Rejected): unreadable demo" in caplog.text


def test_engine_error_stops_the_build_before_anything_is_written(tmp_path):
    adapter = FakeAdapter({"b": EngineError("bug in the adapter")})
    snaps_path = tmp_path / "s.parquet"
    with pytest.raises(EngineError):
        build_corpus(adapter, ENTRIES, snaps_path, tmp_path / "e.parquet")
    assert not snaps_path.exists()


def test_empty_manifest_warns(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="winprob.corpus")
    build_corpus(FakeAdapter(), [], tmp_path / "s.parquet", tmp_path / "e.parquet")
    assert "One of the datasets is empty" in caplog.text


def test_cs2_manifest_points_each_row_at_its_demo(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "demo_file;match_id;game_id;event;team_a;team_b;map\n"
        "x-vs-y-m1-anubis.dem;3;7;IEM;x;y;anubis\n",
        encoding="utf-8-sig",
    )
    demos = tmp_path / "demo"
    assert read_cs2_manifest(manifest, demos) == [
        ManifestEntry(str(demos / "x-vs-y-m1-anubis.dem"), 3, 7)
    ]


def test_valorant_manifest_names_each_payload_by_id(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("match_uuid,id_match,id_game\nabc-123,5,9\n", encoding="utf-8")
    assert read_valorant_manifest(manifest) == [ManifestEntry("abc-123", 5, 9)]
