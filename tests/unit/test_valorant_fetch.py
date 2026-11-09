import json
from pathlib import Path

import pytest
import requests

from winprob.adapters.valorant.fetch import (
    CORPUS_REGION,
    REQUEST_TIMEOUT_SEC,
    HenrikMatchSource,
    MatchNotFound,
    UnsupportedMatchMode,
)
from winprob.errors import InputRejected, UpstreamUnavailable

UUID = "6f1c9e2a-3b4d-4c5e-8f60-112233445566"
KEY = "secret-key"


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
