import numpy as np
import pytest
import torch

from winprob.seq.calibrate import fit_fold_temperatures, fit_temperature

N_FOLDS = 4
N_PER_FOLD = 400


def make_folds(n_folds=N_FOLDS, n_per_fold=N_PER_FOLD, scale=1.0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    fold_logits = []
    fold_targets = []

    for _ in range(n_folds):
        logits = torch.randn(n_per_fold, generator=generator) * 1.5
        probs = torch.sigmoid(logits * scale)
        targets = torch.bernoulli(probs, generator=generator)
        fold_logits.append(logits)
        fold_targets.append(targets)

    return fold_logits, fold_targets


def test_one_temperature_per_fold_is_returned():
    fold_logits, fold_targets = make_folds()

    temperatures = fit_fold_temperatures(fold_logits, fold_targets)

    assert len(temperatures) == N_FOLDS
    assert all(isinstance(t, float) for t in temperatures)
    assert all(t > 0 for t in temperatures)


def test_a_fold_does_not_influence_its_own_temperature():
    fold_logits, fold_targets = make_folds()
    before = fit_fold_temperatures(fold_logits, fold_targets)

    fold_targets[0] = 1.0 - fold_targets[0]
    after = fit_fold_temperatures(fold_logits, fold_targets)

    assert after[0] == pytest.approx(before[0], abs=1e-6)
    assert all(
        after[i] != pytest.approx(before[i], abs=1e-3) for i in range(1, N_FOLDS)
    )


def test_identical_folds_get_identical_temperatures():
    logits = torch.randn(N_PER_FOLD, generator=torch.Generator().manual_seed(1))
    targets = torch.bernoulli(torch.sigmoid(logits))

    temperatures = fit_fold_temperatures([logits] * N_FOLDS, [targets] * N_FOLDS)

    assert np.allclose(temperatures, temperatures[0], atol=1e-6)


def test_overconfident_logits_are_cooled_and_underconfident_ones_sharpened():
    overconfident = fit_fold_temperatures(*make_folds(scale=0.5))
    underconfident = fit_fold_temperatures(*make_folds(scale=2.0))

    assert all(t > 1.0 for t in overconfident)
    assert all(t < 1.0 for t in underconfident)


def test_mismatched_fold_counts_are_rejected():
    fold_logits, fold_targets = make_folds()

    with pytest.raises(ValueError, match="mismatch"):
        fit_fold_temperatures(fold_logits, fold_targets[:-1])


def test_cross_fitted_temperature_differs_from_the_pooled_one():
    fold_logits, fold_targets = make_folds()

    pooled = fit_temperature(torch.cat(fold_logits), torch.cat(fold_targets)).item()
    cross_fitted = fit_fold_temperatures(fold_logits, fold_targets)

    assert all(t != pytest.approx(pooled, abs=1e-6) for t in cross_fitted)
    assert np.allclose(cross_fitted, pooled, atol=0.15)
