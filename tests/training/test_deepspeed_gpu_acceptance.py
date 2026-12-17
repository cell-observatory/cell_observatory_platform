"""Real one- and two-GPU DeepSpeed continuation with synthetic data and AdamW."""

import copy
import os
import random
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def _reset_ray_and_cuda_before_test():
    # Worker processes own CUDA. The repository's usual teardown synchronizes
    # CUDA in the pytest parent, which claims exclusive GPUs between cases.
    yield


class _StochasticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.dropout = nn.Dropout(0.25)
        self.rng = np.random.default_rng(42)

    def forward(self, value):
        return self.dropout(self.lin(value)) * float(self.rng.uniform(0.5, 1.5))


def _snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(item) for item in value)
    if not isinstance(value, (str, int, float, bool, type(None))) and \
            type(value).__module__.startswith("deepspeed") and hasattr(value, "__dict__"):
        # DeepSpeed serializes its loss-scaler object directly. Compare its
        # state, since two independently restored objects have different IDs.
        return {"type": f"{type(value).__module__}.{type(value).__qualname__}",
                "attributes": _snapshot(vars(value))}
    return copy.deepcopy(value)


def _assert_equal(actual, expected, path="state"):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected)):
            _assert_equal(left, right, f"{path}[{index}]")
    else:
        assert actual == expected, path


@pytest.mark.parametrize("zero_stage,world_size", [(0, 1), (2, 1), (2, 2)])
def test_real_deepspeed_resume_continues_optimizer_and_rng(tmp_path, zero_stage, world_size):
    # DeepSpeed caches process groups. Isolate stages so a torn-down group from
    # an earlier test cannot leak into a later engine's initialization.
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} GPUs")
    mp.spawn(_worker, args=(zero_stage, world_size, str(tmp_path)), nprocs=world_size, join=True)


def _worker(rank, zero_stage, world_size, directory):
    os.environ.update(LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE=str(world_size))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{directory}/process-group",
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=120))
    try:
        _exercise_resume(zero_stage, world_size, rank, Path(directory))
    finally:
        dist.destroy_process_group()


def _exercise_resume(zero_stage, world_size, rank, tmp_path):
    import deepspeed
    from cell_observatory_platform.training.checkpoint import CheckpointManager

    root = tmp_path / "checkpoints"

    def build(resume=False):
        model = _StochasticModel().cuda()
        model.rng = np.random.default_rng(42 + rank)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02, fused=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9 ** step)
        engine, _, _, _ = deepspeed.initialize(
            model=model, optimizer=optimizer, lr_scheduler=scheduler, dist_init_required=False,
            config={"train_micro_batch_size_per_gpu": 2, "train_batch_size": 2 * world_size,
                    "gradient_accumulation_steps": 1, "zero_optimization": {"stage": zero_stage},
                    "fp16": {"enabled": False}, "bf16": {"enabled": False},
                    "steps_per_print": 1000000, "zero_allow_untested_optimizer": True},
        )
        manager = CheckpointManager(
            model=engine, zero_stage=zero_stage, load_universal_checkpoint=False,
            save_checkpointdir=root, resume_checkpointdir=root if resume else None,
            checkpoint_tag="latest_model", rng_roots={"model": engine.module},
        )
        return engine, manager

    def step(engine, index):
        batch = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 4) / 8
        batch = batch + index * 0.01 + random.random() + float(np.random.random())
        batch = batch + torch.rand((), device="cuda")
        loss = engine(batch).square().mean()
        engine.backward(loss)
        engine.step()
        return float(loss.detach())

    torch.manual_seed(7)
    reference, writer = build()
    random.seed(8 + rank)
    np.random.seed(9 + rank)
    torch.manual_seed(10 + rank)
    torch.cuda.manual_seed(11 + rank)
    for index in range(2):
        step(reference, index)
    writer.save(prefix="latest_model", metadata={"iter": 2, "epoch": 0, "best_loss": 0.5})
    expected_losses = [step(reference, index) for index in range(2, 4)]
    expected_model = {key: value.detach().cpu().clone() for key, value in reference.module.state_dict().items()}
    expected_optimizer = _snapshot(reference.optimizer.state_dict())
    expected_scheduler = copy.deepcopy(reference.lr_scheduler.state_dict())

    torch.manual_seed(100)
    resumed, loader = build(resume=True)
    _, metadata = loader.load()
    assert metadata["iter"] == 2
    # Startup draws must not leak into the resumed training stream.
    random.random()
    np.random.random(5)
    torch.rand(7, device="cuda")
    resumed.module.rng.random(3)
    assert loader.restore_rng_state()
    actual_losses = [step(resumed, index) for index in range(2, 4)]
    assert actual_losses == expected_losses
    for key, value in resumed.module.state_dict().items():
        torch.testing.assert_close(value.detach().cpu(), expected_model[key], rtol=0, atol=0, msg=key)
    _assert_equal(_snapshot(resumed.optimizer.state_dict()), expected_optimizer)
    assert resumed.lr_scheduler.state_dict() == expected_scheduler
