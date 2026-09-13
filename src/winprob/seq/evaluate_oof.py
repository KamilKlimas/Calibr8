import argparse
from pathlib import Path

import pandas as pd

from winprob.eval.plots import plot_reliability
from winprob.seq.transfer import evaluate_out_of_fold


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved sequence-model artifacts out of fold."
    )
    parser.add_argument(
        "--dataset_parquet",
        type=Path,
        required=True,
        help="Path to the snapshot dataset.",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        required=True,
        help="Directory containing fold_*.pt artifacts.",
    )
    parser.add_argument(
        "--reports_dir",
        type=Path,
        required=True,
        help="Directory for metrics and reliability plots.",
    )
    parser.add_argument(
        "--n_bins",
        type=int,
        default=10,
        help="Number of bins used for reliability plots.",
    )

    args = parser.parse_args()

    df = pd.read_parquet(args.dataset_parquet).reset_index(drop=True)

    results, scored, scopes = evaluate_out_of_fold(
        df=df,
        models_dir=args.models_dir,
    )

    args.reports_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        args.reports_dir / "seq_oof_metrics.csv",
        index=False,
    )

    for scope, mask in scopes.items():
        plot_reliability(
            y_true=scored.loc[mask, "attackers_won"].astype(int),
            y_prob=scored.loc[mask, "win_prob"],
            n_bins=args.n_bins,
            save_path=(args.reports_dir / f"seq_oof_{scope}_reliability.png"),
        )

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
