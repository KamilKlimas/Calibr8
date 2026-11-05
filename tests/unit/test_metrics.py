import numpy as np
import pytest

from winprob.eval.metrics import (
    brier_decomposition,
    calibration_gap,
    compute_metrics,
)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_metrics(np.array([0, 1, 1]), np.array([0.2, 0.8]))


def test_single_class_labels_are_rejected():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 0, 0]), np.array([0.2, 0.3, 0.4]))


def test_probabilities_outside_the_unit_interval_are_rejected():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_metrics(np.array([0, 1, 1, 0]), np.array([-3.2, 2.8, 1.1, -0.4]))


def test_labels_outside_zero_and_one_are_rejected():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1, 2]), np.array([0.2, 0.8, 0.5]))


def test_valid_input_is_accepted():
    metrics = compute_metrics(np.array([0, 1, 1, 0]), np.array([0.2, 0.8, 0.7, 0.3]))

    assert set(metrics) == {"logloss", "brier", "AUC"}
    assert all(isinstance(v, float) for v in metrics.values())


def test_perfect_predictions_score_at_the_floor():
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = y_true.astype(float)

    metrics = compute_metrics(y_true, y_prob)

    assert metrics["brier"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["AUC"] == pytest.approx(1.0)
    assert metrics["logloss"] < 1e-6


def test_constant_prediction_at_the_base_rate_scores_the_variance():
    y_true = np.array([1] * 4 + [0] * 6)
    base_rate = y_true.mean()
    y_prob = np.full_like(y_true, base_rate, dtype=float)

    metrics = compute_metrics(y_true, y_prob)

    assert metrics["brier"] == pytest.approx(base_rate * (1 - base_rate))
    assert metrics["AUC"] == pytest.approx(0.5)


def test_auc_ignores_monotonic_rescaling_but_brier_does_not():
    y_true = np.array([0, 0, 1, 1])
    sharp = np.array([0.1, 0.2, 0.8, 0.9])
    squashed = 0.5 + (sharp - 0.5) * 0.1

    sharp_metrics = compute_metrics(y_true, sharp)
    squashed_metrics = compute_metrics(y_true, squashed)

    assert sharp_metrics["AUC"] == squashed_metrics["AUC"]
    assert squashed_metrics["brier"] > sharp_metrics["brier"]


def calibrated_sample():
    probs = np.array([0.1] * 10 + [0.5] * 10 + [0.9] * 10)
    labels = np.array([1] * 1 + [0] * 9 + [1] * 5 + [0] * 5 + [1] * 9 + [0] * 1)
    return labels, probs


def test_decomposition_reconstructs_the_brier_score():
    y_true, y_prob = calibrated_sample()

    brier = compute_metrics(y_true, y_prob)["brier"]
    decomp = brier_decomposition(y_true, y_prob, n_bins=10)

    assert decomp["brier_reconstructed"] == pytest.approx(brier, abs=1e-9)


def test_a_perfectly_calibrated_sample_has_no_reliability_term():
    y_true, y_prob = calibrated_sample()

    decomp = brier_decomposition(y_true, y_prob, n_bins=10)

    assert decomp["reliability"] == pytest.approx(0.0, abs=1e-12)


def test_uncertainty_is_a_property_of_the_labels_alone():
    y_true, y_prob = calibrated_sample()
    base_rate = y_true.mean()

    good = brier_decomposition(y_true, y_prob, n_bins=10)
    bad = brier_decomposition(y_true, 1.0 - y_prob, n_bins=10)

    assert good["uncertainty"] == pytest.approx(base_rate * (1 - base_rate))
    assert bad["uncertainty"] == pytest.approx(good["uncertainty"])


def test_resolution_rewards_a_model_that_separates_situations():
    y_true, y_prob = calibrated_sample()
    flat = np.full_like(y_prob, y_true.mean(), dtype=float)

    separating = brier_decomposition(y_true, y_prob, n_bins=10)
    constant = brier_decomposition(y_true, flat, n_bins=10)

    assert separating["resolution"] > constant["resolution"]
    assert constant["resolution"] == pytest.approx(0.0, abs=1e-12)


def test_calibration_gap_is_the_root_of_reliability_in_probability_units():
    assert calibration_gap(0.0016) == pytest.approx(0.04)
    assert calibration_gap(0.0) == 0.0


def test_negative_reliability_is_rejected():
    with pytest.raises(ValueError):
        calibration_gap(-1e-6)
