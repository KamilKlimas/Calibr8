import pytest

from winprob.adapters.cs2.adapter import parse_demo, parse_demo_with_metadata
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


def test_metadata_describes_the_parsed_rounds(demo_path):
    snaps, events, metadata = parse_demo_with_metadata(
        str(demo_path), match_id=42, game_id=1
    )

    assert {team.name for team in metadata.teams} == {"Ninjas in Pyjamas", "K27"}
    assert set(metadata.rounds) == {snap.id_round for snap in snaps}
    assert all(len(info.roster) == 10 for info in metadata.rounds.values())

    attackers = [metadata.rounds[r].attacking_team for r in sorted(metadata.rounds)]
    assert attackers[0] == "A"
    assert {"A", "B"} == set(attackers)

    parties = {e.actor_id for e in events} | {e.victim_id for e in events}
    assert parties - {None} <= metadata.players.keys()
