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












def test_deformable_attention_rejects_validity_before_calling_the_kernel():
    block = Transformer(dim=16, num_heads=2, rope_pos_enc=False, use_deformable_attn=True)
    with pytest.raises(NotImplementedError, match="deformable"):
        block(torch.randn(1, 4, 16), valid_tokens=torch.ones(1, 4, dtype=torch.bool))
