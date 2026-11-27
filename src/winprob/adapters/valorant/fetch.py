import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID, uuid4

import requests

from winprob.errors import InputRejected, UpstreamUnavailable

logger = logging.getLogger(__name__)

CORPUS_REGION = "eu"
"""Every corpus match comes from this region, so no other has measured calibration."""

MATCH_URL = "https://api.henrikdev.xyz/valorant/v4/match/{region}/{match_uuid}"
RECENT_MATCHES_URL = (
    "https://api.henrikdev.xyz/valorant/v4/matches/{region}/{platform}/{name}/{tag}"
)
PLATFORM = "pc"
RECENT_MATCHES_SIZE = 10
"""One lookup is one request, so this is also its whole share of the rate limit."""
REQUEST_TIMEOUT_SEC = 15
STANDARD_MODE = "Standard"

KEY_REJECTED = "The Valorant data source rejected this server's API key."
RATE_LIMITED = "The Valorant data source is rate limiting this server. Try again later."
UNAVAILABLE = "The Valorant data source is unavailable. Try again later."


class MatchNotFound(InputRejected):
    pass


class UnsupportedMatchMode(InputRejected):
    pass


class PlayerNotFound(InputRejected):
    pass


@dataclass(frozen=True)
class RecentMatch:
    match_id: str
    map_name: str
    queue: str | None
    started_at: datetime
    region: str
    agent: str
    won: bool
    rounds_won: int
    rounds_lost: int


@dataclass(frozen=True)
class RecentMatches:
    games_checked: int
    matches: tuple[RecentMatch, ...]


class HenrikMatchSource:
    def __init__(
        self,
        api_key: str,
        matches_dir: Path,
        get: Callable[..., requests.Response] = requests.get,
    ) -> None:
        self._api_key = api_key
        self._matches_dir = matches_dir
        self._get = get

    def ensure_cached(self, match_uuid: str) -> None:
        path = self._matches_dir / f"{match_uuid}.json"
        if not path.is_file():
            save_atomically(self._download(match_uuid), path)

    def recent_matches(self, name: str, tag: str) -> RecentMatches:
        url = RECENT_MATCHES_URL.format(
            region=CORPUS_REGION,
            platform=PLATFORM,
            name=quote(name, safe=""),
            tag=quote(tag, safe=""),
        )
        try:
            response = self._get(
                url,
                headers=self._headers(),
                params={"size": RECENT_MATCHES_SIZE},
                timeout=REQUEST_TIMEOUT_SEC,
            )
        except requests.RequestException as error:
            logger.warning(
                "Henrik recent matches request failed: %s", type(error).__name__
            )
            raise UpstreamUnavailable(UNAVAILABLE) from error
        return standard_recent_matches(response, name, tag)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": self._api_key, "Accept": "application/json"}

    def _download(self, match_uuid: str) -> dict[str, Any]:
        url = MATCH_URL.format(region=CORPUS_REGION, match_uuid=match_uuid)
        try:
            response = self._get(
                url, headers=self._headers(), timeout=REQUEST_TIMEOUT_SEC
            )
        except requests.RequestException as error:
            logger.warning(
                "Henrik request for %s failed: %s", match_uuid, type(error).__name__
            )
            raise UpstreamUnavailable(UNAVAILABLE) from error
        return standard_match(response, match_uuid)


def standard_match(response: requests.Response, match_uuid: str) -> dict[str, Any]:
    status = response.status_code
    if status in (400, 404):
        raise MatchNotFound(
            f"Match {match_uuid} was not found in region {CORPUS_REGION}."
        )
    if status != 200:
        logger.warning("Henrik answered %d for %s", status, match_uuid)
        raise refusal(status)
    try:
        match = response.json()["data"]
        mode = match["metadata"]["queue"]["mode_type"]
    except (ValueError, KeyError, TypeError) as error:
        logger.warning("Henrik sent an unreadable match for %s", match_uuid)
        raise UpstreamUnavailable(UNAVAILABLE) from error
    if mode != STANDARD_MODE:
        raise UnsupportedMatchMode(f"Mode {mode} is not supported, only standard.")
    return match


def refusal(status: int) -> UpstreamUnavailable:
    if status in (401, 403):
        return UpstreamUnavailable(KEY_REJECTED)
    return UpstreamUnavailable(RATE_LIMITED if status == 429 else UNAVAILABLE)


def standard_recent_matches(
    response: requests.Response, name: str, tag: str
) -> RecentMatches:
    status = response.status_code
    if status in (400, 404):
        raise PlayerNotFound(
            f"Player {name}#{tag} was not found in region {CORPUS_REGION}."
        )
    if status != 200:
        logger.warning("Henrik answered %d for a recent matches lookup", status)
        raise refusal(status)
    try:
        listed = response.json()["data"]
        if not isinstance(listed, list):
            raise TypeError("data is not a list")
        return RecentMatches(
            games_checked=len(listed),
            matches=tuple(
                _recent_match(raw, name, tag) for raw in listed if _is_standard(raw)
            ),
        )
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        logger.warning("Henrik sent unreadable recent matches")
        raise UpstreamUnavailable(UNAVAILABLE) from error


def _is_standard(raw: dict[str, Any]) -> bool:
    queue = raw["metadata"]["queue"] or {}
    return queue.get("mode_type") == STANDARD_MODE


def _recent_match(raw: dict[str, Any], name: str, tag: str) -> RecentMatch:
    metadata = raw["metadata"]
    player = _find(
        raw["players"],
        lambda p: (
            p["name"].casefold() == name.casefold()
            and p["tag"].casefold() == tag.casefold()
        ),
    )
    team = _find(raw["teams"], lambda t: t["team_id"] == player["team_id"])
    started_at = datetime.fromisoformat(metadata["started_at"])
    if started_at.tzinfo is None:
        raise ValueError("started_at has no timezone")
    won = team["won"]
    if not isinstance(won, bool):
        raise ValueError("won is not a bool")
    return RecentMatch(
        match_id=str(UUID(metadata["match_id"])),
        map_name=metadata["map"]["name"],
        queue=metadata["queue"].get("name"),
        started_at=started_at,
        region=metadata["region"],
        agent=player["agent"]["name"],
        won=won,
        rounds_won=int(team["rounds"]["won"]),
        rounds_lost=int(team["rounds"]["lost"]),
    )


def _find(items: Iterable[Any], matches: Callable[[Any], bool]) -> Any:
    for item in items:
        if matches(item):
            return item
    raise LookupError("no matching item")


def save_atomically(match: dict[str, Any], path: Path) -> None:
    """A half-written cache file would be trusted forever, so it never gets the name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.{uuid4().hex}.tmp")
    try:
        with partial.open("x", encoding="utf-8") as file:
            json.dump(match, file, ensure_ascii=False)
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
