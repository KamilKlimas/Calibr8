import logging

import pandas as pd
import pytest

from tests.support.canonical import explosion, metadata_for, snapshot
from winprob.core.metadata import GameMetadata
from winprob.core.ports import ParsedGame
from winprob.corpus import (
    ManifestEntry,
    build_corpus,
    read_cs2_manifest,
    read_valorant_manifest,
    roster_rows,
)
from winprob.errors import EngineError, InputRejected


class Rejected(InputRejected):
    pass


class FakeAdapter:
    def __init__(self, failures: dict | None = None) -> None:
        self.failures = failures or {}
        self.calls: list[str] = []

    def parse(self, source: str, match_id: int, game_id: int):
        self.calls.append(source)
        if source in self.failures:
            raise self.failures[source]
        return ParsedGame(
            [snapshot(match_id, game_id)],
            [explosion(match_id, game_id)],
            metadata_for(rounds={1}, players={"p1"}),
        )


ENTRIES = [
    ManifestEntry("a", 1, 1),
    ManifestEntry("b", 1, 2),
    ManifestEntry("c", 2, 3),
]


def paths(tmp_path):
    return tmp_path / "s.parquet", tmp_path / "e.parquet", tmp_path / "r.parquet"


def test_corpus_writes_all_three_datasets(tmp_path):
    snaps_path, events_path, rosters_path = paths(tmp_path)
    snaps, events, rosters, skipped = build_corpus(
        FakeAdapter(), ENTRIES, snaps_path, events_path, rosters_path
    )
    assert len(snaps) == 3
    assert len(events) == 3
    assert len(rosters) == 3
    assert skipped == []
    pd.testing.assert_frame_equal(pd.read_parquet(snaps_path), snaps)
    pd.testing.assert_frame_equal(pd.read_parquet(events_path), events)
    pd.testing.assert_frame_equal(pd.read_parquet(rosters_path), rosters)
    assert snaps["id_game"].tolist() == [1, 2, 3]


def test_rejected_match_is_skipped_and_the_build_goes_on(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="winprob.corpus")
    adapter = FakeAdapter({"b": Rejected("unreadable demo")})
    snaps, _, _, skipped = build_corpus(adapter, ENTRIES, *paths(tmp_path))
    assert adapter.calls == ["a", "b", "c"]
    assert skipped == [ENTRIES[1]]
    assert snaps["id_game"].tolist() == [1, 3]
    assert "Skipping b (Rejected): unreadable demo" in caplog.text


def test_engine_error_stops_the_build_before_anything_is_written(tmp_path):
    adapter = FakeAdapter({"b": EngineError("bug in the adapter")})
    snaps_path, events_path, rosters_path = paths(tmp_path)
    with pytest.raises(EngineError):
        build_corpus(adapter, ENTRIES, snaps_path, events_path, rosters_path)
    assert not snaps_path.exists()
    assert not rosters_path.exists()


def test_empty_manifest_warns(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="winprob.corpus")
    build_corpus(FakeAdapter(), [], *paths(tmp_path))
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


def test_roster_rows_give_every_player_a_side_in_every_round():
    metadata = GameMetadata.model_validate(
        {
            "teams": [{"team_id": "A", "name": "A"}, {"team_id": "B", "name": "B"}],
            "players": {
                "p1": {"name": "one", "team_id": "A"},
                "p2": {"name": "two", "team_id": "B"},
            },
            "rounds": {
                1: {"attacking_team": "A", "roster": {"p1", "p2"}},
                13: {"attacking_team": "B", "roster": {"p1", "p2"}},
            },
        }
    )
    game = ParsedGame([snapshot(4, 9, 1), snapshot(4, 9, 13)], [], metadata)

    rows = roster_rows(game, ManifestEntry("x", 4, 9))

    assert [(r["id_round"], r["player_id"], r["team_id"], r["side"]) for r in rows] == [
        (1, "p1", "A", "ATTACKERS"),
        (1, "p2", "B", "DEFENDERS"),
        (13, "p1", "A", "DEFENDERS"),
        (13, "p2", "B", "ATTACKERS"),
    ]
    assert {(r["id_match"], r["id_game"]) for r in rows} == {(4, 9)}
