import numpy as np
import pandas as pd
import pytest
import torch

from winprob.core.state import FEATURE_COLUMNS
from winprob.seq.inference import attach_curves, predict_round_curve
from winprob.seq.model import SequenceModel

N_STEPS = 12


def make_model():
    torch.manual_seed(0)
    return SequenceModel(input_size=len(FEATURE_COLUMNS), hidden_size=4, num_layers=1)


def make_payload(temperature):
    return {
        "meta": {
            "feature_columns": FEATURE_COLUMNS,
            "hidden_size": 4,
            "num_layers": 1,
            "temperature": temperature,
        },
        "scaler_mean": [0.0] * len(FEATURE_COLUMNS),
        "scaler_scale": [1.0] * len(FEATURE_COLUMNS),
    }


def make_round(id_game=1, id_round=1, id_match=1, n_steps=N_STEPS):
    rng = np.random.default_rng(0)
    frame = {
        "id_game": id_game,
        "id_round": id_round,
        "id_match": id_match,
        "r_step_idx": np.arange(n_steps),
    }
    for offset, column in enumerate(FEATURE_COLUMNS):
        frame[column] = rng.normal(size=n_steps) + offset
    return pd.DataFrame(frame)


def raw_logits(df_round, model):
    x = df_round.sort_values("r_step_idx")[FEATURE_COLUMNS].astype(float).to_numpy()
    x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    lengths = torch.tensor([len(df_round)], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        return model(x_tensor, lengths)[0].numpy().astype(np.float64)


def test_temperature_of_one_leaves_the_curve_unchanged():
    model = make_model()
    df_round = make_round()

    curve = predict_round_curve(df_round, model, make_payload(1.0))
    expected = 1.0 / (1.0 + np.exp(-raw_logits(df_round, model)))

    assert np.allclose(curve, expected, atol=1e-6)


def test_temperature_above_one_pulls_every_point_toward_the_base_rate():
    model = make_model()
    df_round = make_round()

    neutral = predict_round_curve(df_round, model, make_payload(1.0))
    cooled = predict_round_curve(df_round, model, make_payload(2.0))

    assert np.all(np.abs(cooled - 0.5) < np.abs(neutral - 0.5))


def test_temperature_below_one_pushes_every_point_away_from_the_base_rate():
    model = make_model()
    df_round = make_round()

    neutral = predict_round_curve(df_round, model, make_payload(1.0))
    sharpened = predict_round_curve(df_round, model, make_payload(0.5))

    assert np.all(np.abs(sharpened - 0.5) > np.abs(neutral - 0.5))


def test_temperature_never_reorders_the_curve():
    model = make_model()
    df_round = make_round()

    orders = [
        np.argsort(predict_round_curve(df_round, model, make_payload(t))).tolist()
        for t in (0.5, 1.0, 2.0, 5.0)
    ]

    assert orders.count(orders[0]) == len(orders)


def test_curve_stays_in_the_unit_interval_for_extreme_temperatures():
    model = make_model()
    df_round = make_round()

    for temperature in (0.01, 1.0, 100.0):
        curve = predict_round_curve(df_round, model, make_payload(temperature))
        assert np.all((curve >= 0.0) & (curve <= 1.0))


def test_a_payload_without_a_temperature_is_rejected():
    model = make_model()
    payload = make_payload(1.0)
    del payload["meta"]["temperature"]

    with pytest.raises(KeyError):
        predict_round_curve(make_round(), model, payload)


def test_attach_curves_uses_each_folds_own_temperature():
    model = make_model()
    sharp_round = make_round(id_game=1, id_round=1, id_match=1)
    flat_round = make_round(id_game=2, id_round=1, id_match=2)
    df = pd.concat([sharp_round, flat_round], ignore_index=True)
    fold_index = {1: (model, make_payload(0.5)), 2: (model, make_payload(2.0))}

    out = attach_curves(df, fold_index)

    sharp = out[out["id_match"] == 1]["win_prob"].to_numpy()
    flat = out[out["id_match"] == 2]["win_prob"].to_numpy()

    assert np.allclose(
        sharp, predict_round_curve(sharp_round, model, make_payload(0.5))
    )
    assert np.allclose(flat, predict_round_curve(flat_round, model, make_payload(2.0)))
    assert np.all(np.abs(sharp - 0.5) > np.abs(flat - 0.5))
