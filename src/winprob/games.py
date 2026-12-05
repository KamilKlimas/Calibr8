from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from winprob.paths import (
    DATA_DIR,
    DEMO_DIR,
    MODELS_DIR,
    RAW_MATCHES_DIR,
    VALORANT_MODELS_DIR,
)
from winprob.report.schema import GameName

if TYPE_CHECKING:
    from winprob.core.ports import MatchAdapter
    from winprob.corpus import ManifestEntry


@dataclass(frozen=True)
class GameDefaults:
    manifest: Path
    sources: Path
    snapshots: Path
    events: Path
    rosters: Path
    models: Path
    log_name: str
    demo_hashes: Path | None = None
    showcase: Path | None = None


GAMES: dict[GameName, GameDefaults] = {
    "cs2": GameDefaults(
        manifest=DATA_DIR / "manifest.csv",
        sources=DEMO_DIR,
        snapshots=DATA_DIR / "dataset.parquet",
        events=DATA_DIR / "dataset_events.parquet",
        rosters=DATA_DIR / "dataset_rosters.parquet",
        models=MODELS_DIR,
        log_name="build_dataset.log",
        demo_hashes=DATA_DIR / "demo_hashes.csv",
        showcase=DATA_DIR / "showcase_cs2.json",
    ),
    "valorant": GameDefaults(
        manifest=DATA_DIR / "raw" / "manifest.csv",
        sources=RAW_MATCHES_DIR,
        snapshots=DATA_DIR / "dataset_valorant.parquet",
        events=DATA_DIR / "dataset_valorant_events.parquet",
        rosters=DATA_DIR / "dataset_valorant_rosters.parquet",
        models=VALORANT_MODELS_DIR,
        log_name="build_valorant_dataset.log",
        showcase=DATA_DIR / "showcase_valorant.json",
    ),
}


def game_adapter(game: GameName, sources: Path | None = None) -> MatchAdapter:
    if game == "cs2":
        from winprob.adapters.cs2.adapter import Cs2Adapter

        return Cs2Adapter()

    from winprob.adapters.valorant.adapter import ValorantAdapter

    return ValorantAdapter(sources or GAMES[game].sources)


def manifest_entries(
    game: GameName, manifest: Path | None = None, sources: Path | None = None
) -> list[ManifestEntry]:
    from winprob.corpus import read_cs2_manifest, read_valorant_manifest

    defaults = GAMES[game]
    manifest = manifest or defaults.manifest
    if game == "cs2":
        return read_cs2_manifest(manifest, sources or defaults.sources)
    return read_valorant_manifest(manifest)
