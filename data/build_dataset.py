import argparse
import logging
from pathlib import Path

import pandas as pd

from winprob.adapters.cs2.adapter import Cs2Adapter, MatchStartMissing
from winprob.paths import DATA_DIR, DEMO_DIR, LOGS_DIR


def build_dataset(manifest_path, demos_dir, output_path_snaps, output_path_events):
    """Builds a dataset of snapshots and events from a manifest of demo files.

    Args:
        manifest_path: Path to the manifest CSV file.
        demos_dir: Directory containing the demo files.
        output_path_snaps: Path to save the snapshot dataset.
        output_path_events: Path to save the event dataset.

    Returns:
        A tuple of two DataFrames: the snapshot dataset and the event dataset.

    Note:
        The manifest CSV should have columns: `demo_file`, `match_id`, and `game_id`.
        The demo files should be in the specified `demos_dir`.
    """

    manifest = pd.read_csv(manifest_path, sep=";")
    adapter = Cs2Adapter()

    all_rows_snaps = []
    all_rows_events = []
    for row in manifest.iterrows():
        demopath = demos_dir / row[1]["demo_file"]
        match_id = row[1]["match_id"]
        game_id = row[1]["game_id"]
        try:
            snapshots, events = adapter.parse(str(demopath), match_id, game_id)
        except MatchStartMissing as e:
            logging.info(str(e))
            continue
        all_rows_snaps.extend(s.model_dump() for s in snapshots)
        all_rows_events.extend(e.model_dump() for e in events)

    df_snaps = pd.DataFrame(all_rows_snaps)
    df_events = pd.DataFrame(all_rows_events)
    if manifest.empty or df_snaps.empty or df_events.empty:
        logging.warning(
            "One of the datasets is empty. Check the manifest and demo files."
        )

    output_path_snaps.parent.mkdir(parents=True, exist_ok=True)
    output_path_events.parent.mkdir(parents=True, exist_ok=True)
    df_snaps.to_parquet(output_path_snaps)
    df_events.to_parquet(output_path_events)
    return df_snaps, df_events


def main():
    log_path = LOGS_DIR / "build_dataset.log"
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
        description="Build snapshot and event datasets from demo files."
    )
    parser.add_argument(
        "--manifest",
        default=DATA_DIR / "manifest.csv",
        help="Path to the manifest CSV file",
        type=Path,
    )
    parser.add_argument(
        "--demos",
        default=DEMO_DIR,
        help="Directory containing the demo files",
        type=Path,
    )
    parser.add_argument(
        "--output-snaps",
        default=DATA_DIR / "dataset.parquet",
        help="Path to save the snapshot dataset",
        type=Path,
    )
    parser.add_argument(
        "--output-events",
        default=DATA_DIR / "dataset_events.parquet",
        help="Path to save the event dataset",
        type=Path,
    )
    args = parser.parse_args()

    df_snaps, df_events = build_dataset(
        args.manifest, args.demos, args.output_snaps, args.output_events
    )

    logging.info(f"Number of snapshots: {len(df_snaps)}")
    logging.info(f"Number of events: {len(df_events)}")


if __name__ == "__main__":
    main()
