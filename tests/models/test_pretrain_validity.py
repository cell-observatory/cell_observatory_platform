"""Existing MAE/JEPA losses and predictions must ignore unavailable observations."""

import copy

import pytest
import torch

from cell_observatory_platform.models.layers.patch_embeddings import PatchEmbedding
from cell_observatory_platform.models.meta_arch.jepa import JEPA
from cell_observatory_platform.models.meta_arch.maskedautoencoder import MaskedAutoEncoder
from cell_observatory_platform.training.helpers import get_masked_input_data


def _model(kind, embedding, patch_args=None):
    kwargs = dict(
        input_fmt="ZYXC", input_shape=(4, 4, 4, 3), patch_shape=(2, 2, 2, None),
        embed_dim=24, num_heads=2, depth=1, drop_path_rate=0,
        abs_sincos_enc=True, rope_pos_enc=False, dtype=torch.float32, buffer_device="cpu",
        patch_embed_type=embedding,
        patch_embed_args=patch_args or {"channel_embed": "none", "channel_fusion": "attn_pool", "attn_pool_num_heads": 2},
    )
    if kind == "mae":
        return MaskedAutoEncoder(decoder_embed_dim=24, decoder_depth=1, decoder_num_heads=2, **kwargs).eval()
    return JEPA(predictor_embed_dim=24, predictor_depth=1, predictor_num_heads=2, **kwargs).eval()


@pytest.mark.parametrize("kind", ["mae", "jepa"])
@pytest.mark.parametrize("embedding", ["joint", "channel_adaptive"])
def test_pretraining_ignores_absent_channels_and_invalid_context_and_targets(kind, embedding):
    torch.manual_seed(9)
    model = _model(kind, embedding)
    (sample,) = get_masked_input_data(model, (1, 4, 4, 4, 3), device="cpu", mask_ratio=0.5)
    meta = sample["metainfo"]
    valid = torch.ones(1, 8, dtype=torch.bool)
    valid.scatter_(1, meta["context_masks"][0][:, :1], False)
    valid.scatter_(1, meta["target_masks"][0][:, :1], False)
    present = torch.tensor([[True, False, True]])
    meta.update(valid_tokens=valid, channel_present=present, channel_ids=torch.zeros(1, 3, 2, dtype=torch.long))
    clean_loss, clean_predictions = model(sample)

    patcher = PatchEmbedding(input_fmt="ZYXC", input_shape=(4, 4, 4, 3), patch_shape=(2, 2, 2), embed_dim=24, channels=3)
    patches = patcher._patchify(sample["data_tensor"]).reshape(1, 8, 8, 3)
    usable = valid[:, :, None, None] & present[:, None, None, :]
    corrupted = patches.masked_fill(~usable, float("nan")).flatten(2)
    changed = copy.deepcopy(sample)
    changed["data_tensor"] = patcher._unpatchify(corrupted, out_channels=3).requires_grad_()
    changed_loss, changed_predictions = model(changed)
    torch.testing.assert_close(changed_predictions, clean_predictions)
    torch.testing.assert_close(changed_loss["step_loss"], clean_loss["step_loss"])
    assert torch.isfinite(changed_loss["step_loss"])
    changed_loss["step_loss"].backward()
    gradients = patcher._patchify(changed["data_tensor"].grad).reshape(1, 8, 8, 3)
    assert torch.isfinite(gradients).all()
    assert torch.count_nonzero(gradients.masked_select(~usable.expand_as(gradients))) == 0


@pytest.mark.parametrize("kind", ["mae", "jepa"])
def test_no_valid_targets_returns_differentiable_zero(kind):
    model = _model(kind, "joint")
    (sample,) = get_masked_input_data(model, (1, 4, 4, 4, 3), device="cpu", mask_ratio=0.5)
    sample["metainfo"]["valid_tokens"] = torch.zeros(1, 8, dtype=torch.bool)
    sample["data_tensor"].fill_(float("nan"))
    losses, predictions = model(sample)
    assert torch.isfinite(predictions).all()
    assert losses["step_loss"].item() == 0
    losses["step_loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() and torch.count_nonzero(g) == 0 for g in gradients)


@pytest.mark.parametrize("kind", ["mae", "jepa"])
@pytest.mark.parametrize("embedding", ["joint", "channel_adaptive"])
def test_all_observed_pretraining_matches_legacy_loss_and_inference(kind, embedding):
    model = _model(kind, embedding)
    (sample,) = get_masked_input_data(model, (1, 4, 4, 4, 3), device="cpu", mask_ratio=0.5)
    meta = sample["metainfo"]
    # Production masks are binary target indicators. The summary-input helper
    # uses all ones, so set the actual target indicator for this parity check.
    meta["masks"] = [torch.zeros(1, 8, dtype=torch.long).scatter_(1, meta["target_masks"][0], 1)]
    expected_loss, expected_predictions = model(sample)
    expected_features = model.inference_step(sample)["features"]
    meta.update(valid_tokens=torch.ones(1, 8, dtype=torch.bool), channel_present=torch.ones(1, 3, dtype=torch.bool))
    actual_loss, actual_predictions = model(sample)
    torch.testing.assert_close(actual_loss["step_loss"], expected_loss["step_loss"])
    torch.testing.assert_close(actual_predictions, expected_predictions)
    torch.testing.assert_close(model.inference_step(sample)["features"], expected_features)


@pytest.mark.parametrize("kind", ["mae", "jepa"])
def test_single_channel_embedding_inference_preserves_default_ids(kind):
    model = _model(kind, "channel_adaptive", {
        "channel_embed": "single", "channel_fusion": "attn_pool", "attn_pool_num_heads": 2,
        "channel_vocab": {"localization": {"<unk>": 0}, "fluorophore": {"<unk>": 0}},
    })
    x = torch.randn(1, 4, 4, 4, 3)
    encoder = model.masked_encoder if kind == "mae" else model.input_encoder
    expected, _ = encoder(x, return_patches=False)
    actual = model.inference_step({"data_tensor": x, "metainfo": {}})["features"]
    torch.testing.assert_close(actual, expected)
    explicit = model.inference_step({
        "data_tensor": x, "metainfo": {"channel_ids": torch.arange(3)},
    })["features"]
    torch.testing.assert_close(actual, explicit)
    changed = model.inference_step({
        "data_tensor": x, "metainfo": {"channel_ids": torch.tensor([3, 4, 5])},
    })["features"]
    assert not torch.allclose(actual, changed)


@pytest.mark.parametrize("kind", ["mae", "jepa"])
def test_inference_propagates_channel_ids_presence_and_validity(kind):
    vocab = {"localization": {"<unk>": 0, "a": 1, "b": 2}, "fluorophore": {"<unk>": 0, "a": 1, "b": 2}}
    model = _model(kind, "channel_adaptive", {
        "channel_embed": "factorized", "channel_fusion": "attn_pool", "attn_pool_num_heads": 2,
        "channel_vocab": vocab,
    })
    x = torch.randn(1, 4, 4, 4, 3)
    valid = torch.tensor([[True, False, True, True, True, True, True, True]])
    meta = {"channel_present": torch.tensor([True, False, True]), "valid_tokens": valid,
            "channel_ids": torch.tensor([[[1, 1], [-1, -1], [2, 2]]])}
    expected = model.inference_step({"data_tensor": x, "metainfo": meta})["features"]
    x[..., 1] = float("nan")
    actual = model.inference_step({"data_tensor": x, "metainfo": meta})["features"]
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(actual[~valid]) == 0
    meta["channel_ids"][0, 0] = torch.tensor([2, 2])
    assert not torch.allclose(model.inference_step({"data_tensor": x, "metainfo": meta})["features"], expected)
    meta.pop("channel_ids")
    with pytest.raises(ValueError, match="channel_ids"):
        model.inference_step({"data_tensor": x, "metainfo": meta})


@pytest.mark.parametrize("kind", ["mae", "jepa"])
def test_hiera_explicitly_rejects_observation_validity(kind):
    kwargs = dict(
        input_fmt="ZYXC", input_shape=(4, 4, 4, 1), patch_shape=(2, 2, 2),
        embed_dim=24, depth=2, num_heads=2, drop_path_rate=0, buffer_device="cpu",
        rope_pos_enc=False, backbone_type="hiera", hiera_q_pool=1,
        hiera_q_stride=(2, 2, 2), hiera_stages=(1, 1), hiera_mask_unit_size=(2, 2, 2),
    )
    model = (MaskedAutoEncoder(decoder_embed_dim=24, decoder_depth=1, decoder_num_heads=2, **kwargs)
             if kind == "mae" else JEPA(predictor_embed_dim=24, predictor_depth=1, predictor_num_heads=2, **kwargs))
    sample = {"data_tensor": torch.randn(1, 4, 4, 4, 1), "metainfo": {"valid_tokens": torch.ones(1, 8, dtype=torch.bool)}}
    with pytest.raises(NotImplementedError, match="Hiera"):
        model(sample)
    with pytest.raises(NotImplementedError, match="Hiera"):
        model.inference_step(sample)


@pytest.mark.parametrize("kind", ["mae", "jepa"])
def test_validity_tracks_a_decoder_subset_in_original_grid_coordinates(kind):
    model = _model(kind, "joint")
    meta = {
        "context_masks": [torch.tensor([[0, 4]])],
        "target_masks": [torch.tensor([[2, 7]])],
        "patches_used": [torch.tensor([[0, 2, 4, 7]])],
        "original_patch_indices": [torch.tensor([[0, 2, 1, 3]])],
        "masks": [torch.tensor([[0, 0, 1, 0, 0, 0, 0, 1]])],
        "valid_tokens": torch.tensor([[True, True, False, True, True, True, True, True]]),
    }
    x = torch.randn(1, 4, 4, 4, 3)
    sample = {"data_tensor": x, "metainfo": meta}
    losses, predictions = model(sample)
    assert torch.count_nonzero(predictions[:, 0]) == 0
    assert torch.isfinite(losses["step_loss"])
    x[:, 0:2, 2:4, 0:2] = float("nan")  # original patch 2
    changed_loss, changed_predictions = model(sample)
    torch.testing.assert_close(changed_predictions, predictions)
    torch.testing.assert_close(changed_loss["step_loss"], losses["step_loss"])
