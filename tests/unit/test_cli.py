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
