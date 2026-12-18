"""Padding validity and channel presence are independent of SSL token indices."""

import pytest
import torch

from cell_observatory_platform.models.backbones.maskedencoder import MaskedEncoder
from cell_observatory_platform.models.layers.attention import Attention
from cell_observatory_platform.models.layers.patch_embeddings import ChannelAdaptivePatchEmbedding
from cell_observatory_platform.models.layers.transformer import Transformer


def _encoder(embedding="joint", rope=False):
    return MaskedEncoder(
        model_template="me", input_fmt="ZYXC", input_shape=(2, 2, 2, 3),
        patch_shape=(1, 1, 1, None), embed_dim=24, num_heads=2, depth=2,
        drop_path_rate=0, abs_sincos_enc=not rope, rope_pos_enc=rope,
        patch_embed_type=embedding,
        patch_embed_args={"channel_embed": "none", "channel_fusion": "attn_pool", "attn_pool_num_heads": 2},
    ).eval()


def test_attention_excludes_invalid_keys_and_zeroes_invalid_queries():
    torch.manual_seed(4)
    attention = Attention(16, num_heads=2).eval()
    x = torch.randn(2, 5, 16)
    valid = torch.tensor([[True, False, True, False, True], [False] * 5])
    corrupted = x.masked_fill(~valid.unsqueeze(-1), float("nan")).requires_grad_()
    expected = attention(x[:1, valid[0]])
    out = attention(corrupted, valid_tokens=valid)
    torch.testing.assert_close(out[:1, valid[0]], expected)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[~valid]) == 0
    out.square().sum().backward()
    assert torch.isfinite(corrupted.grad).all()
    assert torch.count_nonzero(corrupted.grad[~valid]) == 0


def test_channel_pooling_matches_removing_absent_channels():
    torch.manual_seed(5)
    embedding = ChannelAdaptivePatchEmbedding(
        input_fmt="ZYXC", patch_shape=(1, 1, 1), embed_dim=16,
        channel_embed="single", channel_fusion="attn_pool", attn_pool_num_heads=2,
    ).eval()
    x = torch.randn(2, 2, 2, 2, 3)
    present = torch.tensor([[True, False, True], [False, False, False]])
    ids = torch.tensor([[0, 1, 2], [0, 1, 2]])
    expected = embedding(x[:1, ..., [0, 2]], channel_ids=ids[:1, [0, 2]])
    ids = ids.masked_fill(~present, -1)
    corrupted = x.masked_fill(~present[:, None, None, None, :], float("nan")).requires_grad_()
    out = embedding(corrupted, channel_ids=ids, channel_present=present)
    torch.testing.assert_close(out[:1], expected)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[1]) == 0
    out.square().sum().backward()
    assert torch.isfinite(corrupted.grad).all()
    assert torch.count_nonzero(corrupted.grad[0, ..., 1]) == 0
    assert torch.count_nonzero(corrupted.grad[1]) == 0


@pytest.mark.parametrize("embedding", ["joint", "channel_adaptive"])
@pytest.mark.parametrize("rope", [False, True])
@pytest.mark.parametrize("invalid_value", [float("nan"), 1e6])
def test_encoder_validity_survives_ssl_gather_and_missing_channels(embedding, rope, invalid_value):
    torch.manual_seed(6)
    encoder = _encoder(embedding, rope)
    x = torch.randn(2, 2, 2, 2, 3)
    valid = torch.tensor([[True, False, True, True, False, True, True, True], [True] * 8])
    present = torch.tensor([[True, False, True], [False, False, False]])
    keep = torch.tensor([[0, 1, 3, 5], [0, 2, 4, 6]])
    corrupted = x.clone().reshape(2, 8, 3)
    usable = valid.unsqueeze(-1) & present.unsqueeze(1)
    corrupted = corrupted.masked_fill(~usable, invalid_value).reshape_as(x).requires_grad_()
    kwargs = dict(masks=keep, valid_tokens=valid, channel_present=present)
    expected = encoder.forward_features(x, **kwargs)
    actual = encoder.forward_features(corrupted, **kwargs)
    torch.testing.assert_close(actual, expected)
    effective = valid.gather(1, keep) & present.any(1, keepdim=True)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[~effective]) == 0
    actual.square().sum().backward()
    assert torch.isfinite(corrupted.grad).all()
    assert torch.count_nonzero(corrupted.grad.reshape(2, 8, 3)[~usable]) == 0


def test_concat_fusion_masks_each_channel_token():
    encoder = MaskedEncoder(
        model_template="me", input_fmt="ZYXC", input_shape=(2, 2, 2, 3),
        patch_shape=(1, 1, 1), embed_dim=24, depth=1, num_heads=2,
        drop_path_rate=0, abs_sincos_enc=True, rope_pos_enc=False,
        patch_embed_type="channel_adaptive",
        patch_embed_args={"channel_embed": "none", "channel_fusion": "concat"},
    ).eval()
    x = torch.randn(1, 2, 2, 2, 3)
    present = torch.tensor([True, False, True])
    expected = encoder.forward_features(x, channel_present=present)
    x[..., 1] = float("nan")
    actual = encoder.forward_features(x, channel_present=present)
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(actual[:, 1::3]) == 0


def test_validity_requires_boolean_masks_with_the_declared_shape():
    encoder = _encoder()
    x = torch.randn(1, 2, 2, 2, 3)
    with pytest.raises((TypeError, ValueError), match="bool"):
        encoder.forward_features(x, valid_tokens=torch.ones(1, 8))
    with pytest.raises(ValueError, match="shape"):
        encoder.forward_features(x, valid_tokens=torch.ones(1, 7, dtype=torch.bool))
    with pytest.raises(ValueError, match="shape"):
        encoder.forward_features(x, channel_present=torch.ones(1, 2, dtype=torch.bool))


@pytest.mark.parametrize("embedding", ["joint", "channel_adaptive"])
def test_all_valid_masks_preserve_legacy_encoder_output(embedding):
    encoder = _encoder(embedding)
    x = torch.randn(1, 2, 2, 2, 3)
    expected = encoder.forward_features(x)
    actual = encoder.forward_features(
        x, valid_tokens=torch.ones(1, 8, dtype=torch.bool),
        channel_present=torch.ones(1, 3, dtype=torch.bool),
    )
    torch.testing.assert_close(actual, expected)


def test_deformable_attention_rejects_validity_before_calling_the_kernel():
    block = Transformer(dim=16, num_heads=2, rope_pos_enc=False, use_deformable_attn=True)
    with pytest.raises(NotImplementedError, match="deformable"):
        block(torch.randn(1, 4, 16), valid_tokens=torch.ones(1, 4, dtype=torch.bool))
