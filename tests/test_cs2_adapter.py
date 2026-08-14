from pathlib import Path

import pytest

from winprob.adapters.cs2.adapter import parse_demo

DEMO = Path("demo/ninjas-in-pyjamas-vs-k27-m1-ancient.dem")


@pytest.mark.skipif(not DEMO.exists(), reason="Demo file not found")
def test_parse_demo():
    snaps, events = parse_demo(str(DEMO), 42, 1)
    assert len(snaps) > 0
    assert all(snap.id_match == 42 for snap in snaps)
    assert len({s.id_round for s in snaps}) > 1
    assert len(events) > 0
    assert all(ev.id_match == 42 for ev in events)
