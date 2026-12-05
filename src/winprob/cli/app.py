from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from winprob.games import GAMES, game_adapter, manifest_entries
from winprob.paths import (
    DATA_DIR,
    DEMO_DIR,
    LOGS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    VALORANT_MODELS_DIR,
)
from winprob.report.schema import GameName

if TYPE_CHECKING:
    from winprob.core.ports import MatchAdapter
    from winprob.corpus import ManifestEntry
    from winprob.report.routing import Route
    from winprob.report.schema import Report

logger = logging.getLogger(__name__)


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
    return (
        game_adapter(args.game, args.sources),
        manifest_entries(args.game, args.manifest, args.sources),
    )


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


def run_build_demo_hashes(args: argparse.Namespace) -> None:
    from winprob.demo_hashes import write_demo_hashes

    entries = manifest_entries("cs2", args.manifest, args.demos)
    count = write_demo_hashes(entries, args.output)
    print(f"Wrote {count} demo hashes to {args.output}")


def corpus_game_report(
    game: GameName,
    entry: ManifestEntry,
    adapter: MatchAdapter,
    models_dir: Path,
    snapshots: Path,
    events: Path,
) -> tuple[Report, Route]:
    """One corpus game scored out of fold, as the API scores it."""
    from datetime import UTC, datetime

    import pandas as pd

    from winprob.report.build import build_report
    from winprob.report.routing import load_fold_router
    from winprob.report.schema import CorpusSource
    from winprob.report.serving import compute_serving_stats
    from winprob.seq.artifacts import compute_artifact_id

    corpus = pd.read_parquet(snapshots)
    router = load_fold_router(models_dir, corpus)
    artifact_id = compute_artifact_id(models_dir, snapshots, events)
    stats = compute_serving_stats(corpus, pd.read_parquet(events), router)
    route = router.route(entry.match_id)

    report = build_report(
        game,
        adapter.parse(entry.source, entry.match_id, entry.game_id),
        route.predictor,
        stats.provenance(route, artifact_id),
        stats.threshold,
        CorpusSource(game_id=entry.game_id),
        datetime.now(UTC),
    )
    return report, route


def run_export_report(args: argparse.Namespace) -> None:
    from winprob.report.sanity import END_AGREEMENT_FLOOR, end_agreement

    defaults = GAMES[args.game]
    adapter, entries = adapter_and_entries(args)
    entry = next((e for e in entries if e.game_id == args.game_id), None)
    if entry is None:
        raise SystemExit(f"Game {args.game_id} is not in the {args.game} manifest.")

    report, route = corpus_game_report(
        args.game,
        entry,
        adapter,
        args.models_dir or defaults.models,
        defaults.snapshots,
        defaults.events,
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


BUNDLE_ROOTS = {
    "data": DATA_DIR,
    "models": MODELS_DIR,
    "models_valorant": VALORANT_MODELS_DIR,
}
"""Archive top-level folder -> install directory; the archive mirrors this layout."""

PUBLIC_PLAYER_NAMES: dict[GameName, bool] = {"cs2": True, "valorant": False}
"""CS2 showcases professionals; Valorant showcases private ranked players."""


def bundle_name(path: Path) -> str:
    for root_name, root in BUNDLE_ROOTS.items():
        if path.is_relative_to(root):
            return f"{root_name}/{path.relative_to(root).as_posix()}"
    raise SystemExit(f"{path} is outside every bundle root.")


def run_build_bundle(args: argparse.Namespace) -> None:
    import tempfile

    import pandas as pd

    from winprob.bundle import (
        SHOWCASE_GAME_IDS,
        anonymize_report,
        pseudonymize_players,
        write_bundle,
    )
    from winprob.report.sanity import check_end_agreement
    from winprob.seq.artifacts import sorted_fold_artifacts

    members: dict[str, Path] = {}
    with tempfile.TemporaryDirectory() as staging_dir:
        staging = Path(staging_dir)
        for game, defaults in GAMES.items():
            folds = sorted_fold_artifacts(defaults.models)
            for fold in folds:
                members[bundle_name(fold)] = fold
            members[bundle_name(defaults.snapshots)] = defaults.snapshots
            members[bundle_name(defaults.manifest)] = defaults.manifest
            if defaults.demo_hashes is not None:
                members[bundle_name(defaults.demo_hashes)] = defaults.demo_hashes

            events = staging / defaults.events.name
            hidden = pseudonymize_players(pd.read_parquet(defaults.events))
            hidden.to_parquet(events, index=False)
            members[bundle_name(defaults.events)] = events

            game_id = SHOWCASE_GAME_IDS[game]
            entries = manifest_entries(game)
            entry = next(e for e in entries if e.game_id == game_id)
            report, route = corpus_game_report(
                game,
                entry,
                game_adapter(game),
                defaults.models,
                defaults.snapshots,
                events,
            )
            check_end_agreement(report)
            report = anonymize_report(report, keep_names=PUBLIC_PLAYER_NAMES[game])
            if defaults.showcase is None:
                raise SystemExit(f"{game} has no showcase path in GAMES.")
            showcase = staging / defaults.showcase.name
            showcase.write_text(report.model_dump_json(), encoding="utf-8")
            members[bundle_name(defaults.showcase)] = showcase
            print(
                f"{game}: {len(folds)} folds, showcase game {game_id} "
                f"(fold {route.fold}), artifact {report.model.artifact_id}"
            )

        sha256 = write_bundle(members, args.output)
    print(f"Wrote {args.output} ({len(members)} files)")
    print(f"SHA-256 {sha256}")


def run_fetch_bundle(args: argparse.Namespace) -> None:
    from winprob.bundle import BUNDLE_SHA256, MARKER_NAME, bundle_url, install_bundle

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    url = bundle_url()
    installed = install_bundle(url, BUNDLE_SHA256, BUNDLE_ROOTS, DATA_DIR / MARKER_NAME)
    print(
        f"Installed the bundle from {url}"
        if installed
        else "The bundle is already installed."
    )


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

    hashes = commands.add_parser(
        "build-demo-hashes",
        help="Hash every CS2 corpus demo so an upload of one routes out of fold.",
    )
    hashes.add_argument("--manifest", type=Path)
    hashes.add_argument("--demos", type=Path)
    hashes.add_argument("--output", type=Path, default=GAMES["cs2"].demo_hashes)
    hashes.set_defaults(handler=run_build_demo_hashes)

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

    build_bundle = commands.add_parser(
        "build-bundle",
        help="Pack models, corpora and showcase reports for publication.",
    )
    build_bundle.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "dist" / "calibr8-bundle.zip"
    )
    build_bundle.set_defaults(handler=run_build_bundle)

    fetch_bundle = commands.add_parser(
        "fetch-bundle",
        help="Download and install the published bundle, once.",
    )
    fetch_bundle.set_defaults(handler=run_fetch_bundle)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
