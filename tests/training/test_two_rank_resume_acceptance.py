"""Two-GPU continuation across fresh worker processes, using synthetic batches.

The uninterrupted and resumed branches run on the same device topology. This
tests checkpoint integration with real FSDP2 parameters and AdamW moments; it
does not assert determinism across different hardware or data-loading actors.
"""

import os
import random
import socket
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

pytestmark = pytest.mark.cuda


class _RandomModel(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.lin = nn.Linear(8, 8)
        self.head = nn.Linear(8, 2)
        self.dropout = nn.Dropout(0.25)
        self.rng = np.random.default_rng(90 + rank)
        self.python_rng = random.Random(190 + rank)
        self.torch_rng = torch.Generator().manual_seed(290 + rank)

    def forward(self, value):
        scale = float(self.rng.uniform(0.5, 1.5))
        scale += self.python_rng.random() * 0.1
        scale += float(torch.rand((), generator=self.torch_rng)) * 0.1
        return self.head(self.dropout(torch.tanh(self.lin(value)))) * scale


class _Progress:
    def __init__(self):
        self.iteration = 0

    def state_dict(self):
        return {"iteration": self.iteration}

    def load_state_dict(self, state):
        self.iteration = int(state["iteration"])


def _cpu_state(value):
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        return value.full_tensor().detach().cpu().clone()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_state(item) for item in value)
    return value


def _worker(rank, root, phase, port):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from cell_observatory_platform.training.checkpoint import DCPCheckpointManager
    from cell_observatory_platform.training.optimizers import OptimizersContainer
    from cell_observatory_platform.training.schedulers import (
        LRSchedulersContainer,
        WDSchedulersContainer,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        torch.manual_seed(100)
        model = _RandomModel(rank).cuda()
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("dp_shard",))
        fully_shard(model.lin, mesh=mesh)
        fully_shard(model.head, mesh=mesh)
        fully_shard(model, mesh=mesh)
        optimizers = OptimizersContainer(
            [model], torch.optim.AdamW,
            {"lr": 0.002, "weight_decay": 0.02, "fused": False, "foreach": True},
        )
        schedulers = LRSchedulersContainer(optimizers, lambda step: 1.0 - 0.07 * step)
        wd = WDSchedulersContainer(optimizers, 0.02, 0.003, 6)
        progress = _Progress()
        manager = DCPCheckpointManager(
            model_parts=[model], optimizers=optimizers, lr_schedulers=schedulers,
            states={"train_state": progress, "wd_schedulers": wd},
            save_checkpointdir=Path(root) / "checkpoints",
            resume_checkpointdir=Path(root) / "checkpoints" if phase in ("resume", "recover") else None,
            rng_roots={"model": model},
        )
        random.seed(1000 + rank)
        np.random.seed(2000 + rank)
        torch.manual_seed(3000 + rank)
        torch.cuda.manual_seed(4000 + rank)
        if phase in ("resume", "recover"):
            resumed_step = 2 if phase == "recover" else 3
            assert manager.load()[0] == resumed_step
            # Fresh-process setup can consume randomness before the first
            # preprocessing boundary. Deferred restoration must erase it.
            random.random()
            np.random.random(9)
            torch.rand(11)
            torch.rand(13, device="cuda")
            model.rng.random(7)
            manager.restore_rng_state()
            assert progress.iteration == resumed_step

        losses, batches, rates = [], [], []
        target_step = 3 if phase == "prefix" else 6
        while progress.iteration < target_step:
            step = progress.iteration
            data_seed = torch.Generator().manual_seed(5000 + step * 2 + rank)
            batch = torch.randn(4, 8, generator=data_seed).cuda()
            batch = batch + random.random() + float(np.random.random())
            batch = batch + torch.rand(()).cuda() + torch.rand((), device="cuda")
            rates.append((optimizers[0].param_groups[0]["lr"], optimizers[0].param_groups[0]["weight_decay"]))
            batches.append(batch.detach().cpu())
            optimizers.zero_grad()
            loss = model(batch).square().mean()
            loss.backward()
            optimizers.step()
            schedulers.step()
            wd.step()
            progress.iteration += 1
            losses.append(float(loss.detach()))
            if phase == "prefix" and progress.iteration == 2:
                assert manager.save(curr_step=2, force=True)
        if phase == "prefix":
            assert manager.save(curr_step=3, last_step=True)
        else:
            payload = {
                "model": _cpu_state(model.state_dict()),
                "optimizer": _cpu_state(optimizers.state_dict()),
                "lr": schedulers.state_dict(), "wd": wd.state_dict(),
                "progress": progress.state_dict(), "losses": losses,
                "batches": batches, "rates": rates,
                "next_random": [random.random(), float(np.random.random()),
                                float(torch.rand(())), float(torch.rand((), device="cuda")),
                                float(model.rng.random()), model.python_rng.random(),
                                float(torch.rand((), generator=model.torch_rng))],
            }
            torch.save(payload, Path(root) / f"{phase}-rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _equal(expected, actual, path):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys(), path
        for key in expected:
            _equal(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual), path
        for index, (left, right) in enumerate(zip(expected, actual)):
            _equal(left, right, f"{path}[{index}]")
    else:
        assert expected == actual, path


def test_two_rank_fsdp2_fresh_process_resume_matches_uninterrupted(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs on one node")
    for phase in ("uninterrupted", "prefix", "resume"):
        mp.spawn(_worker, args=(str(tmp_path), phase, _port()), nprocs=2, join=True)
    next_streams = []
    for rank in range(2):
        expected = torch.load(tmp_path / f"uninterrupted-rank{rank}.pt", weights_only=True)
        actual = torch.load(tmp_path / f"resume-rank{rank}.pt", weights_only=True)
        for name in ("batches", "rates", "losses"):
            expected[name] = expected[name][3:]
        _equal(expected, actual, f"rank{rank}")
        next_streams.append(actual["next_random"])
    assert next_streams[0] != next_streams[1], "rank-specific streams collapsed to the same state"

    # Damage rank 1's newest state only. Both ranks must choose step 2 and
    # recover together instead of hanging or combining two checkpoints.
    (tmp_path / "checkpoints" / "step-3" / "rng_rank_1.json").write_text("{broken")
    mp.spawn(_worker, args=(str(tmp_path), "recover", _port()), nprocs=2, join=True)
    for rank in range(2):
        expected = torch.load(tmp_path / f"uninterrupted-rank{rank}.pt", weights_only=True)
        actual = torch.load(tmp_path / f"recover-rank{rank}.pt", weights_only=True)
        for name in ("batches", "rates", "losses"):
            expected[name] = expected[name][2:]
        _equal(expected, actual, f"recovered-rank{rank}")
