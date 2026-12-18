"""Validity excludes unavailable target elements without diluting patch weights."""

import pytest
import torch
import torch.nn.functional as F

from cell_observatory_platform.training.losses import L1_masked_loss, L2_masked_loss, smooth_L1_masked_loss


@pytest.mark.parametrize("loss_fn,element_loss", [
    (L1_masked_loss, lambda p: p.abs()),
    (L2_masked_loss, lambda p: p.square()),
    (smooth_L1_masked_loss, lambda p: F.smooth_l1_loss(p, torch.zeros_like(p), reduction="none")),
])
def test_validity_reduction_averages_observed_elements_then_valid_patches(loss_fn, element_loss):
    predictions = torch.tensor([[[1., 1., 1., 1.], [2., 2., 2., 2.]],
                                [[3., 3., float("nan"), float("nan")], [float("nan")] * 4]], requires_grad=True)
    valid = torch.tensor([[[True] * 4, [True] * 4], [[True, True, False, False], [False] * 4]])
    targets = torch.zeros_like(predictions).masked_fill(~valid, float("nan"))
    loss, auxiliary = loss_fn(targets, predictions, num_patches=4, valid_elements=valid)
    expected = element_loss(torch.tensor([1., 2., 3.])).mean()
    torch.testing.assert_close(loss, expected)
    assert auxiliary is None
    loss.backward()
    assert torch.isfinite(predictions.grad).all()
    assert torch.count_nonzero(predictions.grad[~valid]) == 0


@pytest.mark.parametrize("loss_fn", [L1_masked_loss, L2_masked_loss, smooth_L1_masked_loss])
def test_all_valid_reduction_matches_existing_loss(loss_fn):
    predictions = torch.randn(2, 3, 8, requires_grad=True)
    targets = torch.randn_like(predictions)
    expected, _ = loss_fn(targets, predictions, num_patches=6)
    actual, _ = loss_fn(targets, predictions, num_patches=6, valid_elements=torch.ones_like(predictions, dtype=torch.bool))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("loss_fn", [L1_masked_loss, L2_masked_loss, smooth_L1_masked_loss])
def test_empty_validity_has_finite_zero_loss_and_gradients(loss_fn):
    predictions = torch.full((1, 2, 4), float("nan"), requires_grad=True)
    loss, _ = loss_fn(predictions.detach(), predictions, num_patches=0, valid_elements=torch.zeros_like(predictions, dtype=torch.bool))
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(predictions.grad) == 0


@pytest.mark.parametrize("shape", [(1, 1, 131072), (2, 65536, 1)], ids=["large_patch", "many_patches"])
@pytest.mark.parametrize("loss_fn,expected,derivative", [
    (L1_masked_loss, 2.0, 1.0),
    (L2_masked_loss, 4.0, 4.0),
    (smooth_L1_masked_loss, 1.5, 1.0),
])
def test_fp16_validity_reduction_stays_finite_for_large_observation_counts(shape, loss_fn, expected, derivative):
    predictions = torch.full(shape, 2.0, dtype=torch.float16, requires_grad=True)
    targets = torch.zeros_like(predictions)
    valid = torch.ones_like(predictions, dtype=torch.bool)
    loss, _ = loss_fn(targets, predictions, num_patches=shape[0] * shape[1], valid_elements=valid)
    assert torch.isfinite(loss)
    assert loss.item() == expected
    loss.backward()
    torch.testing.assert_close(
        predictions.grad, torch.full_like(predictions, derivative / predictions.numel()), rtol=0, atol=0,
    )
