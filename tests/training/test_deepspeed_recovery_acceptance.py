"""DeepSpeed manager recovery with real files and a small synthetic engine.

This tests manager publication/selection, not DeepSpeed's distributed internals.
It uses the original public manager API to demonstrate failures on the baseline.
"""

from pathlib import Path

import pytest
import torch

from cell_observatory_platform.training.checkpoint import CheckpointManager


class _Engine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.module = torch.nn.Linear(3, 2)
        self.fail_after_write = False

    def save_checkpoint(self, save_dir, tag, client_state=None, save_latest=True, **kwargs):
        tag_dir = Path(save_dir) / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        payload = {"module": self.module.state_dict(),
                   "ds_config": {"zero_optimization": {"stage": 0}},
                   "client_state": client_state or {}}
        torch.save(payload, tag_dir / "mp_rank_00_model_states.pt")
        if self.fail_after_write:
            raise OSError("injected failure after DeepSpeed model writes")
        if save_latest:
            (Path(save_dir) / "latest").write_text(tag)
        return True

    def load_checkpoint(self, load_dir, tag, **kwargs):
        path = Path(load_dir) / tag / "mp_rank_00_model_states.pt"
        payload = torch.load(path, weights_only=False)
        self.module.load_state_dict(payload["module"])
        return str(path), payload["client_state"]


def _fill(engine, value):
    with torch.no_grad():
        for parameter in engine.module.parameters():
            parameter.fill_(value)


def _check(engine, value):
    for parameter in engine.module.parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, value))


def _manager(engine, root, resume=None, pretrained=None):
    return CheckpointManager(
        model=engine, zero_stage=0, load_universal_checkpoint=False,
        save_checkpointdir=root, resume_checkpointdir=resume,
        pretrained_checkpointdir=pretrained, checkpoint_tag="latest_model",
    )


def _save(manager, step):
    manager.save(prefix="latest_model", metadata={"iter": step, "epoch": 0})


def test_deepspeed_chain_first_link_uses_pretrained_then_resume(gloo_pg, tmp_path):
    pretrained = tmp_path / "pretrained"
    source = _Engine()
    _fill(source, 1.0)
    _save(_manager(source, pretrained), 1)
    run = tmp_path / "run"
    first_model = _Engine()
    first = _manager(first_model, run, resume=run, pretrained=pretrained)
    first.load()
    _check(first_model, 1.0)
    _fill(first_model, 2.0)
    _save(first, 2)
    next_model = _Engine()
    later = _manager(next_model, run, resume=run, pretrained=pretrained)
    later.load()
    _check(next_model, 2.0)
    assert later.load_optimizer is True


def test_deepspeed_repeated_failed_publications_keep_healthy_checkpoint(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    model = _Engine()
    writer = _manager(model, root)
    _fill(model, 1.0)
    _save(writer, 1)
    for step in (2, 3):
        _fill(model, float(step))
        model.fail_after_write = True
        with pytest.raises((OSError, RuntimeError)):
            _save(writer, step)
        restored = _Engine()
        _manager(restored, root, resume=root).load()
        _check(restored, 1.0)


def test_deepspeed_damaged_newest_recovers_prior_checkpoint(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    model = _Engine()
    writer = _manager(model, root)
    for step in (1, 2):
        _fill(model, float(step))
        _save(writer, step)
    (root / "latest_model" / "mp_rank_00_model_states.pt").write_bytes(b"broken")
    restored = _Engine()
    _manager(restored, root, resume=root).load()
    _check(restored, 1.0)
