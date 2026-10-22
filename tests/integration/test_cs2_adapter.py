import pytest

from winprob.adapters.cs2.adapter import parse_demo
from winprob.adapters.cs2.validation import TruncatedDemo


def test_parse_demo(demo_path):
    snaps, events = parse_demo(str(demo_path), match_id=42, game_id=1)
    assert len(snaps) > 0
    assert all(snap.id_match == 42 for snap in snaps)
    assert len({s.id_round for s in snaps}) > 1
    assert len(events) > 0
    assert all(ev.id_match == 42 for ev in events)


def test_truncated_demo_is_rejected_instead_of_parsed(demo_path, tmp_path):
    truncated = tmp_path / "truncated.dem"
    with demo_path.open("rb") as source:
        truncated.write_bytes(source.read(50_000_000))

    with pytest.raises(TruncatedDemo):
        parse_demo(str(truncated), match_id=42, game_id=1)
