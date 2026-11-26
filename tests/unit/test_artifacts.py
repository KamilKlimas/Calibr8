import hashlib
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from tests.support.fold_artifacts import make_meta, make_model, make_scaler
from winprob.core.state import FEATURE_COLUMNS
from winprob.errors import ArtifactError
from winprob.seq.artifacts import (
    build_fold_index,
    compute_artifact_id,
    load_fold_artifact,
    save_fold_artifact,
    sorted_fold_artifacts,
)


def make_df(match_ids):
    return pd.DataFrame({"id_match": match_ids})


def test_weights_survive_the_round_trip(tmp_path):
    model = make_model()
    path = save_fold_artifact(
        model, make_scaler(), 0, tmp_path, make_meta([1], n_rows=4)
    )

    loaded, _ = load_fold_artifact(path)

    for name, tensor in model.state_dict().items():
        assert torch.allclose(tensor, loaded.state_dict()[name])


def test_scaler_survives_as_plain_numbers(tmp_path):
    scaler = make_scaler()
    path = save_fold_artifact(
        make_model(), scaler, 0, tmp_path, make_meta([1], n_rows=4)
    )

    _, payload = load_fold_artifact(path)

    assert scaler.mean_ is not None and scaler.scale_ is not None
    assert np.allclose(payload["scaler_mean"], scaler.mean_)
    assert np.allclose(payload["scaler_scale"], scaler.scale_)
    assert isinstance(payload["scaler_mean"], list)


def test_metadata_survives_the_round_trip(tmp_path):
    meta = make_meta([3, 4], n_rows=17)
    path = save_fold_artifact(make_model(), make_scaler(), 2, tmp_path, meta)

    _, payload = load_fold_artifact(path)

    assert payload["meta"] == meta


def test_architecture_is_rebuilt_from_metadata_not_defaults(tmp_path):
    model = make_model(hidden_size=16, num_layers=2)
    meta = make_meta([1], n_rows=4, hidden_size=16, num_layers=2)
    path = save_fold_artifact(model, make_scaler(), 0, tmp_path, meta)

    loaded, _ = load_fold_artifact(path)

    assert loaded.lstm.hidden_size == 16
    assert loaded.lstm.num_layers == 2


def test_loaded_model_is_in_eval_mode(tmp_path):
    path = save_fold_artifact(
        make_model(), make_scaler(), 0, tmp_path, make_meta([1], n_rows=4)
    )

    loaded, _ = load_fold_artifact(path)

    assert not loaded.training


def test_saving_an_unfitted_scaler_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="fitted"):
        save_fold_artifact(
            make_model(), StandardScaler(), 0, tmp_path, make_meta([1], n_rows=4)
        )


def test_saving_meta_without_a_required_key_is_rejected(tmp_path):
    meta = make_meta([1], n_rows=4)
    del meta["n_rows"]

    with pytest.raises(ValueError) as excinfo:
        save_fold_artifact(make_model(), make_scaler(), 0, tmp_path, meta)

    assert "n_rows" in str(excinfo.value)


def test_saving_meta_without_a_temperature_is_rejected(tmp_path):
    meta = make_meta([1], n_rows=4)
    del meta["temperature"]

    with pytest.raises(ValueError) as excinfo:
        save_fold_artifact(make_model(), make_scaler(), 0, tmp_path, meta)

    assert "temperature" in str(excinfo.value)


def test_temperature_survives_the_round_trip(tmp_path):
    meta = make_meta([1], n_rows=4, temperature=1.0723)
    path = save_fold_artifact(make_model(), make_scaler(), 0, tmp_path, meta)

    _, payload = load_fold_artifact(path)

    assert payload["meta"]["temperature"] == pytest.approx(1.0723)


def test_saving_meta_reports_every_missing_key(tmp_path):
    meta = make_meta([1], n_rows=4)
    del meta["hidden_size"]
    del meta["test_match_ids"]

    with pytest.raises(ValueError) as excinfo:
        save_fold_artifact(make_model(), make_scaler(), 0, tmp_path, meta)

    message = str(excinfo.value)
    assert "hidden_size" in message and "test_match_ids" in message


def test_output_directory_is_created_on_demand(tmp_path):
    target = tmp_path / "does" / "not" / "exist"

    path = save_fold_artifact(
        make_model(), make_scaler(), 0, target, make_meta([1], n_rows=4)
    )

    assert path.exists()


def test_index_maps_every_match_to_its_holdout_model(tmp_path):
    df = make_df([1, 1, 2, 2])
    save_fold_artifact(
        make_model(), make_scaler(), 0, tmp_path, make_meta([1], n_rows=len(df))
    )
    save_fold_artifact(
        make_model(), make_scaler(), 1, tmp_path, make_meta([2], n_rows=len(df))
    )

    index = build_fold_index(tmp_path, df)

    assert set(index) == {1, 2}


def test_dataset_of_a_different_size_is_rejected(tmp_path):
    df = make_df([1, 1])
    save_fold_artifact(
        make_model(), make_scaler(), 0, tmp_path, make_meta([1], n_rows=999)
    )

    with pytest.raises(ValueError, match="footprint"):
        build_fold_index(tmp_path, df)


def test_a_match_covered_by_two_artifacts_is_rejected(tmp_path):
    df = make_df([1, 2])
    save_fold_artifact(
        make_model(), make_scaler(), 0, tmp_path, make_meta([1, 2], n_rows=len(df))
    )
    save_fold_artifact(
        make_model(), make_scaler(), 1, tmp_path, make_meta([2], n_rows=len(df))
    )

    with pytest.raises(ValueError, match="multiple artifacts"):
        build_fold_index(tmp_path, df)


def test_artifacts_trained_on_a_reordered_feature_set_are_rejected(tmp_path):
    df = make_df([1])
    meta = make_meta([1], n_rows=len(df))
    meta["feature_columns"] = list(reversed(FEATURE_COLUMNS))
    save_fold_artifact(make_model(), make_scaler(), 0, tmp_path, meta)

    with pytest.raises(ValueError, match="[Ff]eature"):
        build_fold_index(tmp_path, df)


def test_a_match_with_no_artifact_is_rejected(tmp_path):
    df = make_df([1, 2])
    save_fold_artifact(
        make_model(), make_scaler(), 0, tmp_path, make_meta([1], n_rows=len(df))
    )

    with pytest.raises(ValueError) as excinfo:
        build_fold_index(tmp_path, df)

    assert "2" in str(excinfo.value)


def test_an_empty_models_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No models found"):
        build_fold_index(tmp_path, make_df([1]))


def test_fold_artifacts_sort_numerically(tmp_path):
    for fold in (10, 2, 1):
        (tmp_path / f"fold_{fold}.pt").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    assert [path.name for path in sorted_fold_artifacts(tmp_path)] == [
        "fold_1.pt",
        "fold_2.pt",
        "fold_10.pt",
    ]


def framed(name: str, content: bytes) -> bytes:
    return name.encode() + b"\0" + len(content).to_bytes(8, "big") + content


def fold_files(tmp_path, folds=(0, 1)):
    models = tmp_path / "models"
    models.mkdir()
    for fold in folds:
        (models / f"fold_{fold}.pt").write_bytes(f"fold {fold}".encode())
    snapshots = tmp_path / "snapshots.parquet"
    snapshots.write_bytes(b"snapshots")
    events = tmp_path / "events.parquet"
    events.write_bytes(b"events")
    return models, snapshots, events


def test_artifact_id_is_the_truncated_sha256_of_framed_folds_snapshots_and_events(
    tmp_path,
):
    files = fold_files(tmp_path)
    framed_bytes = (
        framed("fold_0.pt", b"fold 0")
        + framed("fold_1.pt", b"fold 1")
        + framed("snapshots.parquet", b"snapshots")
        + framed("events.parquet", b"events")
    )
    expected = hashlib.sha256(framed_bytes).hexdigest()[:16]

    assert compute_artifact_id(*files) == expected


@pytest.mark.parametrize("fold", [0, 1])
def test_artifact_id_changes_when_any_fold_file_changes(tmp_path, fold):
    models, snapshots, events = fold_files(tmp_path)
    before = compute_artifact_id(models, snapshots, events)

    (models / f"fold_{fold}.pt").write_bytes(b"retrained")

    assert compute_artifact_id(models, snapshots, events) != before


def test_artifact_id_changes_when_the_snapshots_file_changes(tmp_path):
    models, snapshots, events = fold_files(tmp_path)
    before = compute_artifact_id(models, snapshots, events)

    snapshots.write_bytes(b"rebuilt snapshots")

    assert compute_artifact_id(models, snapshots, events) != before


def test_artifact_id_changes_when_the_events_file_changes(tmp_path):
    models, snapshots, events = fold_files(tmp_path)
    before = compute_artifact_id(models, snapshots, events)

    events.write_bytes(b"rebuilt events")

    assert compute_artifact_id(models, snapshots, events) != before


def test_artifact_id_depends_on_fold_order(tmp_path):
    models, snapshots, events = fold_files(tmp_path)
    before = compute_artifact_id(models, snapshots, events)

    first, second = models / "fold_0.pt", models / "fold_1.pt"
    first_bytes = first.read_bytes()
    first.write_bytes(second.read_bytes())
    second.write_bytes(first_bytes)

    assert compute_artifact_id(models, snapshots, events) != before


def test_artifact_id_changes_when_a_fold_file_is_renamed_to_another_fold_number(
    tmp_path,
):
    models, snapshots, events = fold_files(tmp_path)
    before = compute_artifact_id(models, snapshots, events)

    (models / "fold_1.pt").rename(models / "fold_2.pt")

    assert compute_artifact_id(models, snapshots, events) != before


def test_artifact_id_does_not_depend_on_where_the_files_live(tmp_path):
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    first = fold_files(tmp_path / "first")
    second = fold_files(tmp_path / "second")

    assert compute_artifact_id(*first) == compute_artifact_id(*second)


def test_artifact_id_orders_folds_numerically_not_alphabetically(tmp_path):
    files = fold_files(tmp_path, folds=(2, 10))
    framed_bytes = (
        framed("fold_2.pt", b"fold 2")
        + framed("fold_10.pt", b"fold 10")
        + framed("snapshots.parquet", b"snapshots")
        + framed("events.parquet", b"events")
    )
    expected = hashlib.sha256(framed_bytes).hexdigest()[:16]

    assert compute_artifact_id(*files) == expected


def test_artifact_id_ignores_files_that_are_not_folds(tmp_path):
    models, snapshots, events = fold_files(tmp_path)
    before = compute_artifact_id(models, snapshots, events)

    (models / "notes.txt").write_bytes(b"x")

    assert compute_artifact_id(models, snapshots, events) == before


def test_artifact_id_without_any_fold_is_an_artifact_error(tmp_path):
    files = fold_files(tmp_path, folds=())

    with pytest.raises(ArtifactError):
        compute_artifact_id(*files)


@pytest.mark.parametrize("missing", ["snapshots", "events"])
def test_artifact_id_of_a_missing_data_file_is_a_missing_file(tmp_path, missing):
    models, snapshots, events = fold_files(tmp_path)
    {"snapshots": snapshots, "events": events}[missing].unlink()

    with pytest.raises(FileNotFoundError):
        compute_artifact_id(models, snapshots, events)


def test_artifact_id_of_a_file_whose_size_changes_while_hashing_is_an_artifact_error(
    tmp_path, monkeypatch
):
    files = fold_files(tmp_path)
    real_fstat = os.fstat

    def inflated_fstat(fd):
        return SimpleNamespace(st_size=real_fstat(fd).st_size + 1)

    monkeypatch.setattr("winprob.seq.artifacts.os.fstat", inflated_fstat)

    with pytest.raises(ArtifactError, match="fold_0.pt"):
        compute_artifact_id(*files)
