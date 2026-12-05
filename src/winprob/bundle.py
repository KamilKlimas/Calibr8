import hashlib
import logging
import os
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from winprob.errors import ArtifactError
from winprob.report.schema import CorpusSource, GameName, Report

logger = logging.getLogger(__name__)

PLAYER_COLUMNS = ("actor_id", "victim_id")
PSEUDONYM_PREFIX = "player_"

BUNDLE_TAG = "bundle-v1"
BUNDLE_FILE = "calibr8-bundle.zip"
BUNDLE_URL = (
    "https://github.com/KamilKlimas/Calibr8/releases/download/"
    f"{BUNDLE_TAG}/{BUNDLE_FILE}"
)
BUNDLE_SHA256 = "82b9965ef83781ad9aed0d2207fe13e85713832eafe2dcbbc453f6fecaf938f4"
BUNDLE_URL_ENV = "WINPROB_BUNDLE_URL"
MARKER_NAME = ".bundle-sha256"

SHOWCASE_GAME_IDS: dict[GameName, int] = {"cs2": 12, "valorant": 1}
"""Mirrors SHOWCASE_GAME_ID in web/src/games.ts: the games the app opens with."""

ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
"""A fixed member time, so the same files always give the same archive bytes."""

DOWNLOAD_TIMEOUT_SEC = 60
CHUNK_BYTES = 1 << 20

Get = Callable[..., Any]


def pseudonymize_players(events: pd.DataFrame) -> pd.DataFrame:
    """Hides who played, keeping which events share a player: all attribution needs."""
    ids = pd.concat([events[column] for column in PLAYER_COLUMNS]).dropna().unique()
    width = len(str(len(ids)))
    pseudonyms = {
        player_id: f"{PSEUDONYM_PREFIX}{index:0{width}d}"
        for index, player_id in enumerate(sorted(ids), start=1)
    }
    hidden = events.copy()
    for column in PLAYER_COLUMNS:
        hidden[column] = events[column].map(pseudonyms)
    return hidden


def anonymize_report(report: Report, keep_names: bool) -> Report:
    """Swaps player ids, and names unless public, without touching any number."""
    width = len(str(len(report.players)))
    pseudonyms = {
        player_id: f"{PSEUDONYM_PREFIX}{index:0{width}d}"
        for index, player_id in enumerate(sorted(report.players), start=1)
    }
    data = report.model_dump(mode="json")
    data["players"] = {
        pseudonyms[player_id]: {
            **player,
            "name": player["name"] if keep_names else f"Player {index}",
        }
        for index, (player_id, player) in enumerate(
            sorted(data["players"].items()), start=1
        )
    }
    for round_ in data["rounds"]:
        for event in round_["events"]:
            for column in PLAYER_COLUMNS:
                if event[column] is not None:
                    event[column] = pseudonyms[event[column]]
    return Report.model_validate(data)


def write_bundle(members: Mapping[str, Path], output: Path) -> str:
    """Packs files under their archive names and returns the archive's SHA-256."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w") as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, members[name].read_bytes())
    return file_sha256(output)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_url() -> str:
    return os.environ.get(BUNDLE_URL_ENV) or BUNDLE_URL


def install_bundle(
    url: str,
    sha256: str,
    roots: Mapping[str, Path],
    marker: Path,
    get: Get | None = None,
) -> bool:
    """Installs the published artifacts once; returns False when already in place."""
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == sha256:
        return False
    if not marker.is_file():
        refuse_unmanaged_files(roots)

    marker.parent.mkdir(parents=True, exist_ok=True)
    archive_path = marker.parent / f"{MARKER_NAME}.download"
    try:
        download(url, archive_path, get or default_get())
        actual = file_sha256(archive_path)
        if actual != sha256:
            raise ArtifactError(
                f"Bundle from {url} has SHA-256 {actual}, expected {sha256}."
            )
        extract(archive_path, roots)
    finally:
        archive_path.unlink(missing_ok=True)
    marker.write_text(sha256, encoding="utf-8")
    return True


def default_get() -> Get:
    import requests

    return requests.get


def refuse_unmanaged_files(roots: Mapping[str, Path]) -> None:
    """Never overwrites a local corpus or model the bundle did not install."""
    occupied = [
        root
        for root in roots.values()
        if root.is_dir() and any(p.is_file() for p in root.rglob("*"))
    ]
    if occupied:
        raise ArtifactError(
            "Refusing to install the bundle over files it did not install: "
            + ", ".join(str(root) for root in occupied)
        )


def download(url: str, target: Path, get: Get) -> None:
    try:
        with get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_SEC) as response:
            response.raise_for_status()
            with target.open("wb") as file:
                for chunk in response.iter_content(CHUNK_BYTES):
                    file.write(chunk)
    except OSError as error:
        raise ArtifactError(
            f"Cannot download the bundle from {url}: {error}"
        ) from error


def extract(archive_path: Path, roots: Mapping[str, Path]) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        targets = {
            info.filename: member_target(info.filename, roots)
            for info in archive.infolist()
            if not info.is_dir()
        }
        for name, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            partial.write_bytes(archive.read(name))
            partial.replace(target)


def member_target(name: str, roots: Mapping[str, Path]) -> Path:
    """Maps an archive name to its install path, refusing any escape from the roots."""
    path = PurePosixPath(name)
    parts = path.parts
    if (
        path.is_absolute()
        or len(parts) < 2
        or parts[0] not in roots
        or any(part in ("", ".", "..") or ":" in part for part in parts)
    ):
        raise ArtifactError(f"Bundle member '{name}' is outside the install roots.")
    return roots[parts[0]].joinpath(*parts[1:])


def load_showcase(
    path: Path | None, game: GameName, artifact_id: str
) -> dict[int, Report]:
    """The stored report a corpus game falls back to when its demo or JSON is absent."""
    if path is None or not path.is_file():
        return {}
    report = Report.model_validate_json(path.read_text(encoding="utf-8"))
    if report.game != game or not isinstance(report.source, CorpusSource):
        raise ArtifactError(f"Showcase '{path.name}' is not a {game} corpus report.")
    if report.model.artifact_id != artifact_id:
        raise ArtifactError(
            f"Showcase '{path.name}' was scored by artifacts "
            f"{report.model.artifact_id}, but {game} serves {artifact_id}."
        )
    return {report.source.game_id: report}
