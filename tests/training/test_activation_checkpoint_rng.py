"""Checkpoint recomputation must reuse the forward pass's stochastic masks."""

import copy

import pytest
import torch
from timm.layers import DropPath
from torch import nn

from cell_observatory_platform.training.helpers import _apply_ac_to_module
from cell_observatory_platform.models.layers.mlp import Mlp_ListFwdMixin
from cell_observatory_platform.models.layers.transformer import Transformer


class StochasticBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 16)
        self.dropout = nn.Dropout(0.4)
        self.down = nn.Linear(16, 8)
        self.drop_path = DropPath(0.3)

    def forward(self, x):
        return x + self.drop_path(self.down(self.dropout(torch.nn.functional.gelu(self.up(x)))))


@pytest.mark.parametrize("mode,option", [("full", None), ("selective", "op"), ("selective", 1)])
def test_checkpoint_preserves_stochastic_outputs_and_gradients(mode, option):
    torch.manual_seed(41)
    reference = StochasticBlock().train()
    checkpointed = _apply_ac_to_module(
        copy.deepcopy(reference), act_ckpt_mode=mode, selective_ac_option=option,
    )
    data = torch.randn(4, 3, 8)

    def run(model):
        x = data.clone().requires_grad_()
        torch.manual_seed(137)
        y = model(x)
        rng_after_forward = torch.get_rng_state().clone()
        y.square().sum().backward()
        return y.detach(), x.grad, [p.grad for p in model.parameters()], rng_after_forward

    expected, input_grad, param_grads, _ = run(reference)
    actual, ckpt_input_grad, ckpt_param_grads, rng_after_forward = run(checkpointed)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(ckpt_input_grad, input_grad, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(ckpt_param_grads, param_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng_after_forward)


@pytest.mark.parametrize("mode,option", [("full", None), ("selective", "op"), ("selective", 1)])
def test_checkpoint_replays_sampled_residual_batch_indices(mode, option):
    torch.manual_seed(12)
    reference = Transformer(
        dim=16, num_heads=2, mlp_ratio=2, rope_pos_enc=False,
        mlp_layer=Mlp_ListFwdMixin, act_layer=nn.GELU, sample_drop_ratio=0.4,
    ).train()
    checkpointed = _apply_ac_to_module(copy.deepcopy(reference), mode, selective_ac_option=option)
    data = [torch.randn(4, 3, 16), torch.randn(3, 2, 16)]

    def run(model):
        inputs = [x.clone().requires_grad_() for x in data]
        torch.manual_seed(22)
        outputs = model(inputs)
        sum(y.square().sum() for y in outputs).backward()
        return outputs, [x.grad for x in inputs], [p.grad for p in model.parameters()]

    expected = run(reference)
    actual = run(checkpointed)
    for actual_group, expected_group in zip(actual, expected):
        for actual_tensor, expected_tensor in zip(actual_group, expected_group):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
