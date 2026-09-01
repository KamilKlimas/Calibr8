import torch
from torch.nn import BCEWithLogitsLoss

from winprob.seq.train import masked_bce_loss


def make_batch():
    logits = torch.tensor([[2.0, -1.0, 0.5, 1.5], [-2.0, 0.7, 0.0, 0.0]])
    targets = torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    return logits, targets, mask


def test_padded_labels_do_not_affect_the_loss():
    logits, targets, mask = make_batch()
    before = masked_bce_loss(logits, targets, mask)

    poisoned = targets.clone()
    poisoned[1, 2] = 1.0
    poisoned[1, 3] = 1.0

    after = masked_bce_loss(logits, poisoned, mask)

    assert torch.allclose(before, after)


def test_padded_logits_do_not_affect_the_loss():
    logits, targets, mask = make_batch()
    before = masked_bce_loss(logits, targets, mask)

    poisoned = logits.clone()
    poisoned[1, 2] = 50.0
    poisoned[1, 3] = -50.0

    after = masked_bce_loss(logits=poisoned, targets=targets, mask=mask)

    assert torch.allclose(before, after)


def test_a_full_mask_reduces_to_plain_bce():
    logits, targets, _ = make_batch()
    full = torch.ones_like(targets, dtype=torch.bool)

    expected = BCEWithLogitsLoss(reduction="mean")(logits, targets)

    assert torch.allclose(masked_bce_loss(logits, targets, full), expected)


def test_loss_equals_the_mean_over_real_steps_only():
    logits, targets, mask = make_batch()

    flat_logits = torch.cat([logits[0, :4], logits[1, :2]])
    flat_targets = torch.cat([targets[0, :4], targets[1, :2]])
    expected = BCEWithLogitsLoss(reduction="mean")(flat_logits, flat_targets)

    assert torch.allclose(masked_bce_loss(logits, targets, mask), expected)


def test_padding_width_does_not_change_the_loss():
    logits, targets, mask = make_batch()
    narrow = masked_bce_loss(logits, targets, mask)

    pad = torch.zeros(2, 3)
    wide = masked_bce_loss(
        torch.cat([logits, pad], dim=1),
        torch.cat([targets, pad], dim=1),
        torch.cat([mask, pad.bool()], dim=1),
    )

    assert torch.allclose(narrow, wide)
