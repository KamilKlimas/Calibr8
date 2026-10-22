import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.artifacts import (
    build_fold_index,
    load_fold_artifact,
    save_fold_artifact,
    sorted_fold_artifacts,
)
from winprob.seq.model import SequenceModel

N_FEATURES = len(FEATURE_COLUMNS)


def make_model(hidden_size=8, num_layers=1):
    torch.manual_seed(0)
    return SequenceModel(
        input_size=N_FEATURES, hidden_size=hidden_size, num_layers=num_layers
    )


def make_scaler(n_rows=32):
    rng = np.random.default_rng(0)
    scaler = StandardScaler()
    scaler.fit(rng.normal(size=(n_rows, N_FEATURES)))
    return scaler


def make_meta(test_match_ids, n_rows, hidden_size=8, num_layers=1, temperature=1.0):
    return {
        "feature_columns": FEATURE_COLUMNS,
        "test_match_ids": test_match_ids,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "n_rows": n_rows,
        "temperature": temperature,
    }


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
