import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from winprob.core.events import Side
from winprob.core.ports import MatchAdapter, ParsedGame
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


def roster_rows(parsed: ParsedGame, entry: ManifestEntry) -> list[dict]:
    """One row per player per round, everyone who played and not only the active."""
    metadata = parsed.metadata
    rows = []
    for id_round, info in sorted(metadata.rounds.items()):
        for player_id in sorted(info.roster):
            team_id = metadata.players[player_id].team_id
            attacks = team_id == info.attacking_team
            rows.append(
                {
                    "id_match": entry.match_id,
                    "id_game": entry.game_id,
                    "id_round": id_round,
                    "player_id": player_id,
                    "team_id": team_id,
                    "side": (Side.ATTACKERS if attacks else Side.DEFENDERS).value,
                }
            )
    return rows


def build_corpus(
    adapter: MatchAdapter,
    entries: list[ManifestEntry],
    output_snaps: Path,
    output_events: Path,
    output_rosters: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[ManifestEntry]]:
    """Writes all three datasets; skips and returns entries raising `InputRejected`."""
    snapshot_rows: list[dict] = []
    event_rows: list[dict] = []
    rosters: list[dict] = []
    skipped: list[ManifestEntry] = []

    for entry in entries:
        try:
            parsed = adapter.parse(entry.source, entry.match_id, entry.game_id)
        except InputRejected as error:
            logger.warning(
                "Skipping %s (%s): %s", entry.source, type(error).__name__, error
            )
            skipped.append(entry)
            continue
        snapshot_rows.extend(snapshot.model_dump() for snapshot in parsed.snapshots)
        event_rows.extend(event.model_dump() for event in parsed.events)
        rosters.extend(roster_rows(parsed, entry))

    df_snaps = pd.DataFrame(snapshot_rows)
    df_events = pd.DataFrame(event_rows)
    df_rosters = pd.DataFrame(rosters)
    if not entries or df_snaps.empty or df_events.empty or df_rosters.empty:
        logger.warning("One of the datasets is empty. Check the manifest and sources.")

    for frame, path in (
        (df_snaps, output_snaps),
        (df_events, output_events),
        (df_rosters, output_rosters),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    return df_snaps, df_events, df_rosters, skipped
