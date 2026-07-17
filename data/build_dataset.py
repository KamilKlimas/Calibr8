from pathlib import Path

import pandas as pd

from winprob.adapters.cs2.adapter import parse_demo


def build_dataset(manifest_path, demos_dir, output_path):
    manifest = pd.read_csv(manifest_path, sep=";")

    all_rows = []
    for row in manifest.iterrows():
        demopath = Path(demos_dir) / row[1]["demo_file"]
        match_id = row[1]["match_id"]

        print(f"Parsing demo: {row[1]['demo_file']}, match_id: {match_id}")
        snapshots = parse_demo(str(demopath), match_id)
        all_rows.extend(s.model_dump() for s in snapshots)

    df = pd.DataFrame(all_rows)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path)
    return df


def main():
    manifest_path = "data/manifest.csv"
    demos_dir = "demo"
    output_path = "data/dataset.parquet"

    df = build_dataset(manifest_path, demos_dir, output_path)
    print(len(df), "snapshots")
    print("unique match_ids:", sorted(df["id_match"].unique()))

if __name__ == "__main__":
    main()
