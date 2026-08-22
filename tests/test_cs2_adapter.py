from winprob.adapters.cs2.adapter import parse_demo


def test_parse_demo(demo_path):
    snaps, events = parse_demo(str(demo_path), match_id=42, game_id=1)
    assert len(snaps) > 0
    assert all(snap.id_match == 42 for snap in snaps)
    assert len({s.id_round for s in snaps}) > 1
    assert len(events) > 0
    assert all(ev.id_match == 42 for ev in events)
