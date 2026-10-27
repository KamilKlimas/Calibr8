import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from winprob.paths import (
    DATA_DIR,
    DEMO_DIR,
    LOGS_DIR,
    MODELS_DIR,
    RAW_MATCHES_DIR,
    REPORTS_DIR,
    VALORANT_MODELS_DIR,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GameDefaults:
    manifest: Path
    sources: Path
    snapshots: Path
    events: Path
    rosters: Path
    models: Path
    log_name: str


GAMES = {
    "cs2": GameDefaults(
        manifest=DATA_DIR / "manifest.csv",
        sources=DEMO_DIR,
        snapshots=DATA_DIR / "dataset.parquet",
        events=DATA_DIR / "dataset_events.parquet",
        rosters=DATA_DIR / "dataset_rosters.parquet",
        models=MODELS_DIR,
        log_name="build_dataset.log",
    ),
    "valorant": GameDefaults(
        manifest=DATA_DIR / "raw" / "manifest.csv",
        sources=RAW_MATCHES_DIR,
        snapshots=DATA_DIR / "dataset_valorant.parquet",
        events=DATA_DIR / "dataset_valorant_events.parquet",
        rosters=DATA_DIR / "dataset_valorant_rosters.parquet",
        models=VALORANT_MODELS_DIR,
        log_name="build_valorant_dataset.log",
    ),
}


def configure_logging(log_name: str) -> None:
    log_path = LOGS_DIR / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def run_build_manifest(args: argparse.Namespace) -> None:
    from winprob.manifest import build_manifest, parse_demo_name

    rows, added, missing = build_manifest(args.manifest, args.demos, args.event)

    print(f"rows in manifest: {len(rows)} (added {len(added)})")
    print(f"match_id: {len({r['match_id'] for r in rows})} | game_id: {len(rows)}")
    if missing:
        print(f"\nWARNING: listed in the manifest but absent from {args.demos}:")
        for name in missing:
            print(f"  {name}")

    blank_event = [r["demo_file"] for r in rows if not r["event"]]
    if blank_event:
        print(
            f"\n{len(blank_event)} rows have an empty 'event' column - fill it by hand."
        )

    parts = [r["demo_file"] for r in rows if parse_demo_name(r["demo_file"])["part"]]
    if parts:
        print(
            f"\n{len(parts)} files are split halves (-p1/-p2) and got separate game_id:"
        )
        for name in parts:
            print(f"  {name}")


def adapter_and_entries(args: argparse.Namespace):
    from winprob.corpus import read_cs2_manifest, read_valorant_manifest

    defaults = GAMES[args.game]
    manifest = args.manifest or defaults.manifest
    sources = args.sources or defaults.sources

    if args.game == "cs2":
        from winprob.adapters.cs2.adapter import Cs2Adapter

        return Cs2Adapter(), read_cs2_manifest(manifest, sources)

    from winprob.adapters.valorant.adapter import ValorantAdapter

    return ValorantAdapter(sources), read_valorant_manifest(manifest)


def run_build_dataset(args: argparse.Namespace) -> None:
    from winprob.corpus import build_corpus

    defaults = GAMES[args.game]
    configure_logging(defaults.log_name)
    adapter, entries = adapter_and_entries(args)

    df_snaps, df_events, df_rosters, skipped = build_corpus(
        adapter,
        entries,
        args.output_snaps or defaults.snapshots,
        args.output_events or defaults.events,
        args.output_rosters or defaults.rosters,
    )
    logger.info("Number of snapshots: %s", len(df_snaps))
    logger.info("Number of events: %s", len(df_events))
    logger.info("Number of roster rows: %s", len(df_rosters))
    logger.info("Skipped matches: %s", len(skipped))


def run_export_report(args: argparse.Namespace) -> None:
    import pandas as pd

    from winprob.report.build import build_report
    from winprob.report.routing import load_fold_router
    from winprob.report.sanity import END_AGREEMENT_FLOOR, end_agreement
    from winprob.report.serving import compute_serving_stats

    defaults = GAMES[args.game]
    adapter, entries = adapter_and_entries(args)
    entry = next((e for e in entries if e.game_id == args.game_id), None)
    if entry is None:
        raise SystemExit(f"Game {args.game_id} is not in the {args.game} manifest.")

    corpus = pd.read_parquet(defaults.snapshots)
    router = load_fold_router(args.models_dir or defaults.models, corpus)
    stats = compute_serving_stats(corpus, pd.read_parquet(defaults.events), router)
    route = router.route(entry.match_id)

    report = build_report(
        args.game,
        adapter.parse(entry.source, entry.match_id, entry.game_id),
        route.predictor,
        stats.provenance(route),
        stats.threshold,
    )

    agreement = end_agreement(report)
    print(
        f"{args.game} game {entry.game_id} (match {entry.match_id}): "
        f"fold {route.fold} {route.routing}, {len(report.rounds)} rounds, "
        f"{sum(len(r.events) for r in report.rounds)} events, "
        f"curve ends on the winner's side in {agreement:.0%} of rounds"
    )
    if agreement < END_AGREEMENT_FLOOR:
        raise SystemExit(
            f"Sanity check failed: {agreement:.0%} is below "
            f"{END_AGREEMENT_FLOOR:.0%}. Nothing was written."
        )

    output = args.output or REPORTS_DIR / f"report_{args.game}_{entry.game_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.model_dump_json(), encoding="utf-8")
    print(f"Wrote {output}")


def run_train(args: argparse.Namespace) -> None:
    import pandas as pd

    from winprob.eval.run import evaluate_baseline
    from winprob.seq.run import evaluate_sequence_model

    configure_logging("seq_evaluation.log")
    snaps = pd.read_parquet(args.dataset)

    model_eval = evaluate_sequence_model(
        snaps,
        n_splits=args.n_splits,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        plot_filename_before=args.plot_before,
        plot_filename_after=args.plot_after,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )

    logger.info("LSTM Model Metrics (Before): %s", model_eval["metrics_before"])
    logger.info("LSTM Brier Decomp (Before): %s", model_eval["brier_before"])
    logger.info("LSTM Model Metrics (After): %s", model_eval["metrics_after"])
    logger.info("LSTM Brier Decomp (After): %s", model_eval["brier_after"])
    logger.info(
        "Calibrated Temperatures: %s", [round(t, 4) for t in model_eval["temperatures"]]
    )

    metrics = evaluate_baseline(snaps, n_splits=args.n_splits)
    logger.info("Baseline Metrics: %s", metrics[0])


def run_evaluate_oof(args: argparse.Namespace) -> None:
    import pandas as pd

    from winprob.eval.plots import plot_reliability
    from winprob.seq.transfer import evaluate_out_of_fold

    df = pd.read_parquet(args.dataset).reset_index(drop=True)
    results, scored, scopes = evaluate_out_of_fold(df=df, models_dir=args.models_dir)

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.reports_dir / "seq_oof_metrics.csv", index=False)

    for scope, mask in scopes.items():
        plot_reliability(
            y_true=scored.loc[mask, "attackers_won"].astype(int),
            y_prob=scored.loc[mask, "win_prob"],
            n_bins=args.n_bins,
            save_path=args.reports_dir / f"seq_oof_{scope}_reliability.png",
        )

    print(results.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="winprob",
        description="Win probability and impact attribution for FPS rounds.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    manifest = commands.add_parser(
        "build-manifest",
        help="Add unlisted demo files to the CS2 manifest, keeping existing ids.",
    )
    manifest.add_argument("--manifest", type=Path, default=DATA_DIR / "manifest.csv")
    manifest.add_argument("--demos", type=Path, default=DEMO_DIR)
    manifest.add_argument(
        "--event",
        default="",
        help="Event name written into the new rows. Left blank if not given.",
    )
    manifest.set_defaults(handler=run_build_manifest)

    dataset = commands.add_parser(
        "build-dataset",
        help="Build the snapshot and event datasets for one game.",
    )
    dataset.add_argument("--game", choices=sorted(GAMES), required=True)
    dataset.add_argument(
        "--manifest", type=Path, help="Defaults to the game's manifest."
    )
    dataset.add_argument(
        "--sources",
        type=Path,
        help="Demo directory for CS2, match JSON directory for Valorant.",
    )
    dataset.add_argument("--output-snaps", type=Path)
    dataset.add_argument("--output-events", type=Path)
    dataset.add_argument("--output-rosters", type=Path)
    dataset.set_defaults(handler=run_build_dataset)

    train = commands.add_parser(
        "train",
        help="Train and calibrate the LSTM per fold, then score the baseline.",
    )
    train.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    train.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    train.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--n-splits", type=int, default=5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--hidden-size", type=int, default=64)
    train.add_argument("--num-layers", type=int, default=1)
    train.add_argument("--plot-before", default="seq_reliability_before.png")
    train.add_argument("--plot-after", default="seq_reliability_after.png")
    train.set_defaults(handler=run_train)

    oof = commands.add_parser(
        "evaluate-oof",
        help="Score saved fold artifacts out of fold and plot reliability.",
    )
    oof.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    oof.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    oof.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    oof.add_argument("--n-bins", type=int, default=10)
    oof.set_defaults(handler=run_evaluate_oof)

    export = commands.add_parser(
        "export-report",
        help="Build the report of one corpus game, scored out of fold, as JSON.",
    )
    export.add_argument("--game", choices=sorted(GAMES), required=True)
    export.add_argument("--game-id", type=int, required=True)
    export.add_argument("--output", type=Path, help="Defaults to reports/.")
    export.add_argument("--manifest", type=Path)
    export.add_argument("--sources", type=Path)
    export.add_argument("--models-dir", type=Path)
    export.set_defaults(handler=run_export_report)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
