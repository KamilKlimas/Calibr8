import json
from dataclasses import replace
from datetime import UTC, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from winprob.adapters.cs2.adapter import Cs2Adapter
from winprob.adapters.valorant.adapter import ValorantAdapter
from winprob.cli import app
from winprob.paths import (
    DATA_DIR,
    DEMO_DIR,
    MODELS_DIR,
    RAW_MATCHES_DIR,
    REPORTS_DIR,
    VALORANT_MODELS_DIR,
)
from winprob.report.schema import CorpusSource
from winprob.seq.artifacts import compute_artifact_id


@pytest.fixture(autouse=True)
def no_log_files(monkeypatch):
    monkeypatch.setattr(app, "configure_logging", lambda log_name: None)


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for command in (
        "build-manifest",
        "build-dataset",
        "train",
        "evaluate-oof",
        "export-report",
    ):
        assert command in out


def test_each_game_is_served_by_its_own_models():
    assert app.GAMES["cs2"].models == MODELS_DIR
    assert app.GAMES["valorant"].models == VALORANT_MODELS_DIR


def test_export_of_a_game_outside_the_manifest_stops_before_loading_anything(
    monkeypatch,
):
    monkeypatch.setattr("winprob.corpus.read_cs2_manifest", lambda *args: [])
    monkeypatch.setattr("pandas.read_parquet", pytest.fail)

    with pytest.raises(SystemExit, match="Game 7 is not in the cs2 manifest"):
        app.main(["export-report", "--game", "cs2", "--game-id", "7"])


def test_export_report_names_corpus_source_artifact_of_given_models_dir_and_utc_time(
    monkeypatch, tmp_path
):
    def make_models(name: str, content: bytes):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "fold_0.pt").write_bytes(content)
        return directory

    given_models = make_models("given", b"given")
    default_models = make_models("default", b"default")
    snapshots = tmp_path / "snapshots.parquet"
    snapshots.write_bytes(b"snapshots")
    events = tmp_path / "events.parquet"
    events.write_bytes(b"events")
    defaults = replace(
        app.GAMES["cs2"], models=default_models, snapshots=snapshots, events=events
    )
    entry = SimpleNamespace(game_id=7, match_id=70, source="demo.dem")
    built: dict = {}

    class FakeAdapter:
        def parse(self, source, match_id, game_id):
            return "parsed"

    class FakeStats:
        threshold = "threshold"

        def provenance(self, route, artifact_id):
            return artifact_id

    def fake_build_report(game, parsed, predictor, provenance, threshold, source, now):
        built.update(provenance=provenance, source=source, created_at=now)
        return SimpleNamespace(
            rounds=[],
            model_dump_json=lambda: json.dumps({"artifact_id": provenance}),
        )

    monkeypatch.setitem(app.GAMES, "cs2", defaults)
    monkeypatch.setattr(
        app, "adapter_and_entries", lambda args: (FakeAdapter(), [entry])
    )
    monkeypatch.setattr("pandas.read_parquet", lambda path: pd.DataFrame())
    monkeypatch.setattr(
        "winprob.report.routing.load_fold_router",
        lambda models_dir, corpus: SimpleNamespace(
            route=lambda match_id: SimpleNamespace(
                predictor="predictor", fold=0, routing="out_of_fold"
            )
        ),
    )
    monkeypatch.setattr(
        "winprob.report.serving.compute_serving_stats",
        lambda corpus, events_frame, router: FakeStats(),
    )
    monkeypatch.setattr("winprob.report.build.build_report", fake_build_report)
    monkeypatch.setattr("winprob.report.sanity.end_agreement", lambda report: 1.0)
    output = tmp_path / "report.json"

    app.main(
        [
            "export-report",
            "--game",
            "cs2",
            "--game-id",
            "7",
            "--models-dir",
            str(given_models),
            "--output",
            str(output),
        ]
    )

    given_id = compute_artifact_id(given_models, snapshots, events)
    default_id = compute_artifact_id(default_models, snapshots, events)
    assert built["source"] == CorpusSource(game_id=7)
    assert built["provenance"] == given_id
    assert given_id != default_id
    assert built["created_at"].tzinfo is UTC
    assert built["created_at"].utcoffset() == timedelta(0)
    assert json.loads(output.read_text(encoding="utf-8")) == {"artifact_id": given_id}


def test_a_command_is_required():
    with pytest.raises(SystemExit) as exit_info:
        app.main([])
    assert exit_info.value.code == 2


def test_unknown_game_is_refused():
    with pytest.raises(SystemExit) as exit_info:
        app.main(["build-dataset", "--game", "dota"])
    assert exit_info.value.code == 2


def capture_corpus(monkeypatch, reader: str) -> dict:
    calls: dict = {}

    def fake_reader(*args):
        calls["reader_args"] = args
        return ["entry"]

    def fake_build_corpus(
        adapter, entries, output_snaps, output_events, output_rosters
    ):
        calls.update(
            adapter=adapter,
            entries=entries,
            output_snaps=output_snaps,
            output_events=output_events,
            output_rosters=output_rosters,
        )
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    monkeypatch.setattr(f"winprob.corpus.{reader}", fake_reader)
    monkeypatch.setattr("winprob.corpus.build_corpus", fake_build_corpus)
    return calls


def test_cs2_dataset_uses_the_cs2_defaults(monkeypatch):
    calls = capture_corpus(monkeypatch, "read_cs2_manifest")
    app.main(["build-dataset", "--game", "cs2"])
    assert calls["reader_args"] == (DATA_DIR / "manifest.csv", DEMO_DIR)
    assert isinstance(calls["adapter"], Cs2Adapter)
    assert calls["entries"] == ["entry"]
    assert calls["output_snaps"] == DATA_DIR / "dataset.parquet"
    assert calls["output_events"] == DATA_DIR / "dataset_events.parquet"
    assert calls["output_rosters"] == DATA_DIR / "dataset_rosters.parquet"


def test_valorant_dataset_uses_the_valorant_defaults(monkeypatch):
    calls = capture_corpus(monkeypatch, "read_valorant_manifest")
    app.main(["build-dataset", "--game", "valorant"])
    assert calls["reader_args"] == (DATA_DIR / "raw" / "manifest.csv",)
    assert isinstance(calls["adapter"], ValorantAdapter)
    assert calls["adapter"].matches_dir == RAW_MATCHES_DIR
    assert calls["output_snaps"] == DATA_DIR / "dataset_valorant.parquet"
    assert calls["output_events"] == DATA_DIR / "dataset_valorant_events.parquet"
    assert calls["output_rosters"] == DATA_DIR / "dataset_valorant_rosters.parquet"


def test_explicit_dataset_paths_override_the_defaults(monkeypatch, tmp_path):
    calls = capture_corpus(monkeypatch, "read_cs2_manifest")
    app.main(
        [
            "build-dataset",
            "--game",
            "cs2",
            "--manifest",
            str(tmp_path / "m.csv"),
            "--sources",
            str(tmp_path / "demos"),
            "--output-snaps",
            str(tmp_path / "s.parquet"),
            "--output-events",
            str(tmp_path / "e.parquet"),
            "--output-rosters",
            str(tmp_path / "r.parquet"),
        ]
    )
    assert calls["reader_args"] == (tmp_path / "m.csv", tmp_path / "demos")
    assert calls["output_snaps"] == tmp_path / "s.parquet"
    assert calls["output_events"] == tmp_path / "e.parquet"
    assert calls["output_rosters"] == tmp_path / "r.parquet"


def test_train_forwards_every_hyperparameter(monkeypatch, tmp_path):
    received: dict = {}
    frame = pd.DataFrame({"x": [1]})

    def fake_evaluate_sequence_model(snaps, **kwargs):
        received["snaps"] = snaps
        received.update(kwargs)
        return {
            "metrics_before": {},
            "metrics_after": {},
            "brier_before": {},
            "brier_after": {},
            "temperatures": [1.0],
        }

    def fake_evaluate_baseline(snaps, n_splits):
        received["baseline_splits"] = n_splits
        return {}, None, None

    monkeypatch.setattr("pandas.read_parquet", lambda path: frame)
    monkeypatch.setattr(
        "winprob.seq.run.evaluate_sequence_model", fake_evaluate_sequence_model
    )
    monkeypatch.setattr("winprob.eval.run.evaluate_baseline", fake_evaluate_baseline)

    app.main(
        [
            "train",
            "--dataset",
            str(tmp_path / "d.parquet"),
            "--epochs",
            "3",
            "--lr",
            "0.01",
            "--n-splits",
            "4",
            "--seed",
            "7",
            "--hidden-size",
            "16",
            "--num-layers",
            "2",
        ]
    )
    assert received["snaps"] is frame
    assert received["epochs"] == 3
    assert received["lr"] == 0.01
    assert received["n_splits"] == 4
    assert received["seed"] == 7
    assert received["hidden_size"] == 16
    assert received["num_layers"] == 2
    assert received["models_dir"] == MODELS_DIR
    assert received["reports_dir"] == REPORTS_DIR
    assert received["plot_filename_before"] == "seq_reliability_before.png"
    assert received["plot_filename_after"] == "seq_reliability_after.png"
    assert received["baseline_splits"] == 4


def test_evaluate_oof_writes_metrics_and_one_plot_per_scope(monkeypatch, tmp_path):
    scored = pd.DataFrame({"attackers_won": [True, False], "win_prob": [0.7, 0.2]})
    scopes = {"full": pd.Series([True, True]), "5v5": pd.Series([True, False])}
    plots: list = []

    monkeypatch.setattr("pandas.read_parquet", lambda path: scored)
    monkeypatch.setattr(
        "winprob.seq.transfer.evaluate_out_of_fold",
        lambda df, models_dir: (pd.DataFrame({"scope": ["full"]}), scored, scopes),
    )
    monkeypatch.setattr(
        "winprob.eval.plots.plot_reliability",
        lambda **kwargs: plots.append(kwargs["save_path"]),
    )

    app.main(["evaluate-oof", "--reports-dir", str(tmp_path)])
    assert (tmp_path / "seq_oof_metrics.csv").exists()
    assert plots == [
        tmp_path / "seq_oof_full_reliability.png",
        tmp_path / "seq_oof_5v5_reliability.png",
    ]


def test_build_manifest_forwards_its_arguments(monkeypatch, tmp_path):
    received: dict = {}

    def fake_build_manifest(manifest_path, demos_dir, event):
        received.update(manifest=manifest_path, demos=demos_dir, event=event)
        return [], [], []

    monkeypatch.setattr("winprob.manifest.build_manifest", fake_build_manifest)
    app.main(
        [
            "build-manifest",
            "--manifest",
            str(tmp_path / "m.csv"),
            "--demos",
            str(tmp_path),
            "--event",
            "IEM",
        ]
    )
    assert received == {
        "manifest": tmp_path / "m.csv",
        "demos": tmp_path,
        "event": "IEM",
    }
