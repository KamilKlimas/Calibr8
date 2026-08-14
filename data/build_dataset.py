from pathlib import Path

import pandas as pd

from winprob.adapters.cs2.adapter import parse_demo


def build_dataset(manifest_path, demos_dir, output_path_snaps, output_path_events):
    manifest = pd.read_csv(manifest_path, sep=";")

    all_rows_snaps = []
    all_rows_events = []
    for row in manifest.iterrows():
        demopath = Path(demos_dir) / row[1]["demo_file"]
        match_id = row[1]["match_id"]
        game_id = row[1]["game_id"]
        snapshots, events = parse_demo(str(demopath), match_id, game_id)
        all_rows_snaps.extend(s.model_dump() for s in snapshots)
        all_rows_events.extend(e.model_dump() for e in events)

    df_snaps = pd.DataFrame(all_rows_snaps)
    df_events = pd.DataFrame(all_rows_events)

    Path(output_path_snaps).parent.mkdir(parents=True, exist_ok=True)
    df_snaps.to_parquet(output_path_snaps)
    df_events.to_parquet(output_path_events)
    return df_snaps, df_events


def main():
    manifest_path = "data/manifest.csv"
    demos_dir = "demo"
    output_path_snaps = "data/dataset.parquet"
    output_path_events = "data/dataset_events.parquet"

    df_snaps, df_events = build_dataset(
        manifest_path, demos_dir, output_path_snaps, output_path_events
    )
    print(len(df_snaps), "snapshots")
    print(len(df_events), "events")


if __name__ == "__main__":
    main()
