import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
import requests

from winprob.adapters.valorant.fetch import (
    CORPUS_REGION,
    REQUEST_TIMEOUT_SEC,
    HenrikMatchSource,
    MatchNotFound,
    PlayerNotFound,
    RecentMatch,
    RecentMatches,
    UnsupportedMatchMode,
)
from winprob.errors import InputRejected, UpstreamUnavailable

UUID = "6f1c9e2a-3b4d-4c5e-8f60-112233445566"
OTHER_UUIDS = [f"6f1c9e2a-3b4d-4c5e-8f60-11223344556{n}" for n in range(1, 7)]
KEY = "secret-key"
NAME = "Kamil"
TAG = "EUW"
LIST_URL = f"https://api.henrikdev.xyz/valorant/v4/matches/{CORPUS_REGION}/pc"


def match_payload(mode: str = "Standard", **extra) -> dict:
    return {
        "metadata": {"match_id": UUID, "queue": {"mode_type": mode}},
        "rounds": [],
        **extra,
    }


class FakeResponse:
    def __init__(self, status_code: int = 200, body=None, text: str = "") -> None:
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class FakeGet:
    def __init__(self, result) -> None:
        self.result = result
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def ok(**match) -> FakeResponse:
    return FakeResponse(200, {"status": 200, "data": match_payload(**match)})


def source(directory: Path, get: FakeGet) -> HenrikMatchSource:
    return HenrikMatchSource(KEY, directory, get=get)


def test_downloaded_match_is_cached_without_the_response_envelope(tmp_path):
    source(tmp_path, FakeGet(ok())).ensure_cached(UUID)

    saved = json.loads((tmp_path / f"{UUID}.json").read_text(encoding="utf-8"))
    assert saved == match_payload()


def test_cache_keeps_non_ascii_names_as_utf8(tmp_path):
    source(tmp_path, FakeGet(ok(name="オブス"))).ensure_cached(UUID)

    assert "オブス" in (tmp_path / f"{UUID}.json").read_text(encoding="utf-8")


def test_request_names_the_corpus_region_sends_the_key_and_has_a_timeout(tmp_path):
    get = FakeGet(ok())

    source(tmp_path, get).ensure_cached(UUID)

    url, kwargs = get.calls[0]
    assert url.endswith(f"/valorant/v4/match/{CORPUS_REGION}/{UUID}")
    assert kwargs["headers"]["Authorization"] == KEY
    assert kwargs["timeout"] == REQUEST_TIMEOUT_SEC


def test_cached_match_is_never_fetched_again(tmp_path):
    get = FakeGet(ok())
    matches = source(tmp_path, get)

    matches.ensure_cached(UUID)
    matches.ensure_cached(UUID)

    assert len(get.calls) == 1


def test_missing_cache_directory_is_created(tmp_path):
    directory = tmp_path / "a" / "b"

    source(directory, FakeGet(ok())).ensure_cached(UUID)

    assert (directory / f"{UUID}.json").is_file()


@pytest.mark.parametrize("status", [400, 404])
def test_match_the_source_does_not_know_is_an_input_rejection(tmp_path, status):
    with pytest.raises(MatchNotFound):
        source(tmp_path, FakeGet(FakeResponse(status))).ensure_cached(UUID)

    assert issubclass(MatchNotFound, InputRejected)
    assert list(tmp_path.iterdir()) == []


def test_match_with_other_rules_is_rejected_and_not_cached(tmp_path):
    with pytest.raises(UnsupportedMatchMode, match="Deathmatch"):
        source(tmp_path, FakeGet(ok(mode="Deathmatch"))).ensure_cached(UUID)

    assert issubclass(UnsupportedMatchMode, InputRejected)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_refusal_is_upstream_and_exposes_neither_key_nor_body(tmp_path, status):
    response = FakeResponse(status, text="provider internals")

    with pytest.raises(UpstreamUnavailable) as caught:
        source(tmp_path, FakeGet(response)).ensure_cached(UUID)

    assert KEY not in str(caught.value)
    assert "provider internals" not in str(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "status,word", [(401, "key"), (403, "key"), (429, "rate"), (500, "unavailable")]
)
def test_refusal_names_what_the_user_can_do_about_it(tmp_path, status, word):
    with pytest.raises(UpstreamUnavailable, match=word):
        source(tmp_path, FakeGet(FakeResponse(status))).ensure_cached(UUID)


@pytest.mark.parametrize(
    "error", [requests.Timeout("slow"), requests.ConnectionError("down")]
)
def test_network_failure_is_upstream_and_does_not_expose_its_text(tmp_path, error):
    with pytest.raises(UpstreamUnavailable) as caught:
        source(tmp_path, FakeGet(error)).ensure_cached(UUID)

    assert str(error) not in str(caught.value)


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, None),
        FakeResponse(200, {"status": 200}),
        FakeResponse(200, {"data": []}),
        FakeResponse(200, {"data": {"metadata": {}}}),
    ],
)
def test_unreadable_success_is_upstream_and_not_cached(tmp_path, response):
    with pytest.raises(UpstreamUnavailable):
        source(tmp_path, FakeGet(response)).ensure_cached(UUID)

    assert list(tmp_path.iterdir()) == []


def test_upstream_failure_is_not_an_input_rejection():
    assert not issubclass(UpstreamUnavailable, InputRejected)


def test_failed_write_leaves_nothing_the_cache_would_trust(tmp_path):
    get = FakeGet(ok(unserializable=object()))

    with pytest.raises(TypeError):
        source(tmp_path, get).ensure_cached(UUID)

    assert list(tmp_path.iterdir()) == []


def listed_match(
    match_id: str = UUID,
    mode: str | None = "Standard",
    queue_name: str | None = "Competitive",
    started_at: str = "2026-05-01T18:30:00.000Z",
    side: str = "Red",
    won: object = True,
    rounds: tuple[int, int] = (13, 9),
    name: str = NAME,
    tag: str = TAG,
    agent: str = "Jett",
) -> dict:
    other = "Blue" if side == "Red" else "Red"
    return {
        "metadata": {
            "match_id": match_id,
            "map": {"name": "Ascent"},
            "queue": {"name": queue_name, "mode_type": mode},
            "started_at": started_at,
            "region": "eu",
        },
        "teams": [
            {
                "team_id": other,
                "won": not won,
                "rounds": {"won": rounds[1], "lost": rounds[0]},
            },
            {
                "team_id": side,
                "won": won,
                "rounds": {"won": rounds[0], "lost": rounds[1]},
            },
        ],
        "players": [
            {
                "name": "Other",
                "tag": "0001",
                "team_id": other,
                "agent": {"name": "Sage"},
            },
            {"name": name, "tag": tag, "team_id": side, "agent": {"name": agent}},
        ],
    }


def without(match: dict, *path: str) -> dict:
    node = match
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    return match


def listing(*matches: dict) -> FakeResponse:
    return FakeResponse(200, {"status": 200, "data": list(matches)})


def recent(tmp_path: Path, response, name: str = NAME, tag: str = TAG):
    return source(tmp_path, FakeGet(response)).recent_matches(name, tag)


def test_recent_matches_cost_one_request_with_the_key_the_size_and_a_timeout(tmp_path):
    get = FakeGet(listing())

    source(tmp_path, get).recent_matches(NAME, TAG)

    assert len(get.calls) == 1
    url, kwargs = get.calls[0]
    assert url == f"{LIST_URL}/{NAME}/{TAG}"
    assert kwargs["params"] == {"size": 10}
    assert kwargs["headers"] == {"Authorization": KEY, "Accept": "application/json"}
    assert kwargs["timeout"] == REQUEST_TIMEOUT_SEC


@pytest.mark.parametrize(
    "name,tag,path",
    [
        ("Hide on bush", "KR1", "Hide%20on%20bush/KR1"),
        ("a/b", "ü", "a%2Fb/%C3%BC"),
        ("オブス", "1", "%E3%82%AA%E3%83%96%E3%82%B9/1"),
    ],
)
def test_riot_id_is_url_encoded_into_the_path(tmp_path, name, tag, path):
    get = FakeGet(listing())

    source(tmp_path, get).recent_matches(name, tag)

    assert get.calls[0][0] == f"{LIST_URL}/{path}"


def test_match_fields_come_from_the_metadata_and_the_player(tmp_path):
    (match,) = recent(tmp_path, listing(listed_match(agent="Jett"))).matches

    assert match == RecentMatch(
        match_id=UUID,
        map_name="Ascent",
        queue="Competitive",
        started_at=datetime(2026, 5, 1, 18, 30, tzinfo=UTC),
        region="eu",
        agent="Jett",
        won=True,
        rounds_won=13,
        rounds_lost=9,
    )


def test_start_time_with_an_offset_is_timezone_aware(tmp_path):
    response = listing(listed_match(started_at="2026-05-01T20:30:00+02:00"))

    (match,) = recent(tmp_path, response).matches

    assert match.started_at.utcoffset() is not None
    assert match.started_at == datetime(2026, 5, 1, 18, 30, tzinfo=UTC)


def test_missing_queue_name_is_none(tmp_path):
    (match,) = recent(tmp_path, listing(listed_match(queue_name=None))).matches

    assert match.queue is None


@pytest.mark.parametrize(
    "side,won,rounds,expected",
    [
        ("Red", True, (13, 9), (True, 13, 9)),
        ("Blue", True, (13, 9), (True, 13, 9)),
        ("Red", False, (7, 13), (False, 7, 13)),
        ("Blue", False, (7, 13), (False, 7, 13)),
    ],
)
def test_result_is_from_the_looked_up_players_team(
    tmp_path, side, won, rounds, expected
):
    response = listing(listed_match(side=side, won=won, rounds=rounds))

    (match,) = recent(tmp_path, response).matches

    assert (match.won, match.rounds_won, match.rounds_lost) == expected


def test_player_is_found_by_name_and_tag_ignoring_case(tmp_path):
    match = listed_match(name="KaMiL", tag="euW", agent="Reyna")

    (found,) = recent(tmp_path, listing(match), name="kAMIL", tag="EuW").matches

    assert found.agent == "Reyna"


def test_other_modes_are_skipped_and_the_upstream_order_is_kept(tmp_path):
    ids = OTHER_UUIDS
    response = listing(
        listed_match(match_id=ids[0]),
        listed_match(match_id=ids[1], mode="Deathmatch"),
        listed_match(match_id=ids[2], mode=None),
        listed_match(match_id=ids[3]),
        listed_match(match_id=ids[4], mode="Swiftplay"),
        listed_match(match_id=ids[5]),
    )

    result = recent(tmp_path, response)

    assert [match.match_id for match in result.matches] == [ids[0], ids[3], ids[5]]


def test_games_checked_counts_every_listed_match_before_the_mode_filter(tmp_path):
    response = listing(
        listed_match(),
        listed_match(mode="Deathmatch"),
        listed_match(mode=None),
        listed_match(mode="Swiftplay"),
    )

    result = recent(tmp_path, response)

    assert result.games_checked == 4
    assert len(result.matches) == 1


def test_other_modes_are_skipped_even_when_the_player_is_not_in_them(tmp_path):
    response = listing(listed_match(mode="Deathmatch", name="Someone"))

    assert recent(tmp_path, response) == RecentMatches(games_checked=1, matches=())


def test_empty_list_checked_nothing_and_found_nothing(tmp_path):
    assert recent(tmp_path, listing()) == RecentMatches(games_checked=0, matches=())


def test_match_id_is_kept_in_the_canonical_uuid_form(tmp_path):
    upper = UUID.upper()

    (match,) = recent(tmp_path, listing(listed_match(match_id=upper))).matches

    assert match.match_id == UUID


def test_lookup_writes_nothing_to_the_cache_directory(tmp_path):
    recent(tmp_path, listing(listed_match()))

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("status", [400, 404])
def test_unknown_player_is_an_input_rejection_naming_the_riot_id(tmp_path, status):
    with pytest.raises(PlayerNotFound, match=f"{NAME}#{TAG}"):
        recent(tmp_path, FakeResponse(status))

    assert issubclass(PlayerNotFound, InputRejected)


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_recent_matches_refusal_is_upstream_and_exposes_neither_key_nor_body(
    tmp_path, status
):
    response = FakeResponse(status, text="provider internals")

    with pytest.raises(UpstreamUnavailable) as caught:
        recent(tmp_path, response)

    assert KEY not in str(caught.value)
    assert "provider internals" not in str(caught.value)


@pytest.mark.parametrize(
    "error", [requests.Timeout("slow"), requests.ConnectionError("down")]
)
def test_recent_matches_network_failure_is_upstream_and_hides_its_text(tmp_path, error):
    with pytest.raises(UpstreamUnavailable) as caught:
        recent(tmp_path, error)

    assert str(error) not in str(caught.value)


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, None),
        FakeResponse(200, {"status": 200}),
        FakeResponse(200, {"data": None}),
        FakeResponse(200, {"data": {"metadata": {}}}),
        FakeResponse(200, {"data": [{}]}),
        FakeResponse(200, {"data": {}}),
        listing(listed_match(name="Someone")),
        listing(listed_match(tag="NA1")),
        listing(listed_match(match_id="m1")),
        listing(listed_match(won=None)),
        listing(listed_match(won="true")),
        listing(listed_match(started_at="yesterday")),
        listing(listed_match(started_at="2026-05-01T18:30:00")),
        listing(without(listed_match(), "metadata", "started_at")),
        listing(without(listed_match(), "metadata", "map")),
        listing(without(listed_match(), "metadata", "region")),
        listing(without(listed_match(), "metadata", "match_id")),
        listing(without(listed_match(), "teams")),
        listing(without(listed_match(), "players")),
    ],
)
def test_unreadable_recent_matches_are_upstream_and_never_an_empty_list(
    tmp_path, response
):
    with pytest.raises(UpstreamUnavailable):
        recent(tmp_path, response)


def test_one_unreadable_standard_match_fails_the_whole_lookup(tmp_path):
    response = listing(listed_match(), listed_match(name="Someone"))

    with pytest.raises(UpstreamUnavailable):
        recent(tmp_path, response)


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(500, text="Kamil#EUW"),
        FakeResponse(200, None),
        listing(listed_match(name="Someone")),
        requests.ConnectionError("Kamil#EUW down"),
    ],
)
def test_recent_matches_logs_never_contain_the_riot_id(tmp_path, caplog, response):
    caplog.set_level(logging.DEBUG)

    with pytest.raises(UpstreamUnavailable):
        recent(tmp_path, response)

    assert caplog.records
    assert NAME not in caplog.text
    assert TAG not in caplog.text
