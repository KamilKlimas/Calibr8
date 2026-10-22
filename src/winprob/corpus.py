import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from winprob.core.ports import MatchAdapter
from winprob.errors import InputRejected

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ManifestEntry:
    source: str
    match_id: int
    game_id: int


def read_cs2_manifest(manifest_path: Path, demos_dir: Path) -> list[ManifestEntry]:
    manifest = pd.read_csv(manifest_path, sep=";")
    return [
        ManifestEntry(
            source=str(demos_dir / cast(str, row.demo_file)),
            match_id=int(cast(int, row.match_id)),
            game_id=int(cast(int, row.game_id)),
        )
        for row in manifest.itertuples(index=False)
    ]


def read_valorant_manifest(manifest_path: Path) -> list[ManifestEntry]:
    manifest = pd.read_csv(manifest_path)
    return [
        ManifestEntry(
            source=str(row.match_uuid),
            match_id=int(cast(int, row.id_match)),
            game_id=int(cast(int, row.id_game)),
        )
        for row in manifest.itertuples(index=False)
    ]


def build_corpus(
    adapter: MatchAdapter,
    entries: list[ManifestEntry],
    output_snaps: Path,
    output_events: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[ManifestEntry]]:
    """Writes both datasets; skips and returns entries raising `InputRejected`."""
    snapshot_rows: list[dict] = []
    event_rows: list[dict] = []
    skipped: list[ManifestEntry] = []

    for entry in entries:
        try:
            snapshots, events = adapter.parse(
                entry.source, entry.match_id, entry.game_id
            )
        except InputRejected as error:
            logger.warning(
                "Skipping %s (%s): %s", entry.source, type(error).__name__, error
            )
            skipped.append(entry)
            continue
        snapshot_rows.extend(snapshot.model_dump() for snapshot in snapshots)
        event_rows.extend(event.model_dump() for event in events)

    df_snaps = pd.DataFrame(snapshot_rows)
    df_events = pd.DataFrame(event_rows)
    if not entries or df_snaps.empty or df_events.empty:
        logger.warning("One of the datasets is empty. Check the manifest and sources.")

    output_snaps.parent.mkdir(parents=True, exist_ok=True)
    output_events.parent.mkdir(parents=True, exist_ok=True)
    df_snaps.to_parquet(output_snaps, index=False)
    df_events.to_parquet(output_events, index=False)
    return df_snaps, df_events, skipped
