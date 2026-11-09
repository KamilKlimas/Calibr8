import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from winprob.errors import InputRejected, UpstreamUnavailable

logger = logging.getLogger(__name__)

CORPUS_REGION = "eu"
"""Every corpus match comes from this region, so no other has measured calibration."""

MATCH_URL = "https://api.henrikdev.xyz/valorant/v4/match/{region}/{match_uuid}"
REQUEST_TIMEOUT_SEC = 15
STANDARD_MODE = "Standard"

KEY_REJECTED = "The Valorant data source rejected this server's API key."
RATE_LIMITED = "The Valorant data source is rate limiting this server. Try again later."
UNAVAILABLE = "The Valorant data source is unavailable. Try again later."


class MatchNotFound(InputRejected):
    pass


class UnsupportedMatchMode(InputRejected):
    pass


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

    def _download(self, match_uuid: str) -> dict[str, Any]:
        url = MATCH_URL.format(region=CORPUS_REGION, match_uuid=match_uuid)
        headers = {"Authorization": self._api_key, "Accept": "application/json"}
        try:
            response = self._get(url, headers=headers, timeout=REQUEST_TIMEOUT_SEC)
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
        if status in (401, 403):
            raise UpstreamUnavailable(KEY_REJECTED)
        raise UpstreamUnavailable(RATE_LIMITED if status == 429 else UNAVAILABLE)
    try:
        match = response.json()["data"]
        mode = match["metadata"]["queue"]["mode_type"]
    except (ValueError, KeyError, TypeError) as error:
        logger.warning("Henrik sent an unreadable match for %s", match_uuid)
        raise UpstreamUnavailable(UNAVAILABLE) from error
    if mode != STANDARD_MODE:
        raise UnsupportedMatchMode(f"Mode {mode} is not supported, only standard.")
    return match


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
