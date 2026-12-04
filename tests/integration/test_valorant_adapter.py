from collections import defaultdict
from itertools import pairwise

import pytest

from winprob.core.events import EventType
from winprob.games import game_adapter, manifest_entries
from winprob.paths import RAW_MATCHES_DIR


@pytest.fixture(scope="module")
def parsed_matches():
    adapter = game_adapter("valorant", RAW_MATCHES_DIR)
    entries = [
        e
        for e in manifest_entries("valorant", sources=RAW_MATCHES_DIR)
        if (RAW_MATCHES_DIR / f"{e.source}.json").exists()
    ]
    if not entries:
        pytest.skip(f"No cached Valorant matches in {RAW_MATCHES_DIR}")
    return [adapter.parse(e.source, e.match_id, e.game_id) for e in entries]


def rounds_of(parsed):
    rounds = defaultdict(list)
    for s in parsed.snapshots:
        rounds[s.id_round].append(s)
    return rounds


def test_every_cached_match_parses_into_rounds(parsed_matches):
    for parsed in parsed_matches:
        assert parsed.snapshots
        assert set(rounds_of(parsed)) == set(parsed.metadata.rounds)


def test_step_indices_have_no_gaps(parsed_matches):
    for parsed in parsed_matches:
        for steps in rounds_of(parsed).values():
            assert [s.r_step_idx for s in steps] == list(range(len(steps)))


def test_every_event_lands_on_a_snapshot_of_its_round(parsed_matches):
    for parsed in parsed_matches:
        steps = {(s.id_round, s.r_step_idx) for s in parsed.snapshots}
        for event in parsed.events:
            assert (event.id_round, event.r_step_idx) in steps


def test_alive_counts_stay_within_a_team(parsed_matches):
    for parsed in parsed_matches:
        for s in parsed.snapshots:
            assert 0 <= s.players_alive_att <= 5
            assert 0 <= s.players_alive_def <= 5


def test_revive_raises_an_alive_count_only_on_a_kill_step(parsed_matches):
    for parsed in parsed_matches:
        kill_steps = {
            (e.id_round, e.r_step_idx)
            for e in parsed.events
            if e.event_type == EventType.KILL
        }
        for id_round, steps in rounds_of(parsed).items():
            for prev, cur in pairwise(steps):
                revived = (
                    cur.players_alive_att > prev.players_alive_att
                    or cur.players_alive_def > prev.players_alive_def
                )
                if revived:
                    assert (id_round, cur.r_step_idx) in kill_steps


def test_label_is_constant_within_a_round(parsed_matches):
    for parsed in parsed_matches:
        for steps in rounds_of(parsed).values():
            assert len({s.attackers_won for s in steps}) == 1
