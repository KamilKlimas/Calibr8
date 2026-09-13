import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from winprob.adapters.valorant.adapter import parse_match
from winprob.adapters.valorant.timeline import UnresolvedFirstHalfAttacker
from winprob.paths import DATA_DIR, LOGS_DIR, RAW_MATCHES_DIR


def build_valorant_dataset(manifest_path, matches_dir, out_snaps, out_events):
    manifest = pd.read_csv(manifest_path)

    all_rows_snaps = []
    all_rows_events = []
    skipped_matches = []

    for _, row in manifest.iterrows():
        match_uuid = row["match_uuid"]
        match_id = row["id_match"]
        game_id = row["id_game"]
        match_path = matches_dir / f"{match_uuid}.json"

        with match_path.open("r", encoding="utf-8") as match_file:
            payload = json.load(match_file)

        try:
            snapshots, events = parse_match(payload, match_id, game_id)
        except UnresolvedFirstHalfAttacker as error:
            logging.warning(
                "Skipping match %s due to unresolved first-half attacker: %s",
                match_id,
                error,
            )
            skipped_matches.append(match_id)
            continue

        all_rows_snaps.extend(snapshot.model_dump() for snapshot in snapshots)
        all_rows_events.extend(event.model_dump() for event in events)

    df_snaps = pd.DataFrame(all_rows_snaps)
    df_events = pd.DataFrame(all_rows_events)

    if manifest.empty or df_snaps.empty or df_events.empty:
        logging.warning(
            "One of the datasets is empty. Check the manifest and match files."
        )

    out_snaps.parent.mkdir(parents=True, exist_ok=True)
    out_events.parent.mkdir(parents=True, exist_ok=True)

    df_snaps.to_parquet(out_snaps, index=False)
    df_events.to_parquet(out_events, index=False)

    return df_snaps, df_events, skipped_matches


def main():
    log_path = LOGS_DIR / "build_valorant_dataset.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    parser = argparse.ArgumentParser(
        description="Build Valorant snapshot and event datasets from match JSON files."
    )
    parser.add_argument(
        "--manifest",
        default=DATA_DIR / "raw" / "manifest.csv",
        help="Path to the Valorant manifest CSV file",
        type=Path,
    )
    parser.add_argument(
        "--matches",
        default=RAW_MATCHES_DIR,
        help="Directory containing Valorant match JSON files",
        type=Path,
    )
    parser.add_argument(
        "--output-snaps",
        default=DATA_DIR / "dataset_valorant.parquet",
        help="Path to save the Valorant snapshot dataset",
        type=Path,
    )
    parser.add_argument(
        "--output-events",
        default=DATA_DIR / "dataset_valorant_events.parquet",
        help="Path to save the Valorant event dataset",
        type=Path,
    )

    args = parser.parse_args()

    df_snaps, df_events, skipped_matches = build_valorant_dataset(
        args.manifest,
        args.matches,
        args.output_snaps,
        args.output_events,
    )

    logging.info("Number of snapshots: %s", len(df_snaps))
    logging.info("Number of events: %s", len(df_events))
    logging.info("Skipped matches: %s", len(skipped_matches))


if __name__ == "__main__":
    main()
