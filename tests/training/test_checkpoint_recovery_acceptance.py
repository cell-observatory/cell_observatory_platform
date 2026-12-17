"""Black-box acceptance checks for checkpoint publication and recovery.

Uses the existing public manager API so the original implementation can run
these checks and demonstrate the recovery failures before the fix.
"""

import pytest
import torch

from cell_observatory_platform.training.checkpoint import DCPCheckpointManager


def _fill(model, value):
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)


def _assert_filled(model, value):
    for parameter in model.parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, value))


def _manager(model, root, *, resume=False):
    return DCPCheckpointManager(
        model_parts=[model],
        save_checkpointdir=root,
        resume_checkpointdir=root if resume else None,
        keep_latest_k=3,
    )


@pytest.fixture
def two_checkpoints(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    model = torch.nn.Linear(3, 2)
    writer = _manager(model, root)
    for step in (1, 2):
        _fill(model, float(step))
        assert writer.save(curr_step=step, force=True)
    return root


@pytest.mark.parametrize("damage", ["metadata", "shard", "shard_payload", "sidecar", "missing_sidecar"])
def test_auto_resume_recovers_from_damaged_newest(two_checkpoints, damage):
    root = two_checkpoints
    newest = root / "step-2"
    if damage == "metadata":
        metadata = newest / ".metadata"
        metadata.write_bytes(b"!" * metadata.stat().st_size)
    elif damage == "shard":
        shard = next(newest.glob("*.distcp"))
        shard.write_bytes(b"")
    elif damage == "shard_payload":
        shard = next(newest.glob("*.distcp"))
        shard.write_bytes(b"!" * shard.stat().st_size)
    elif damage == "missing_sidecar":
        (newest / "checkpoint_meta.json").unlink()
    else:
        (newest / "checkpoint_meta.json").write_text("{broken-json", encoding="utf-8")

    resumed_model = torch.nn.Linear(3, 2)
    _fill(resumed_model, -10.0)
    step, _ = _manager(resumed_model, root, resume=True).load()
    assert step == 1
    _assert_filled(resumed_model, 1.0)


def test_explicit_damaged_checkpoint_never_silently_substitutes_another(two_checkpoints):
    root = two_checkpoints
    (root / "step-2" / "checkpoint_meta.json").write_text("{broken-json", encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        _manager(torch.nn.Linear(3, 2), root, resume=True).load(step=2)


def test_incompatible_newest_shape_does_not_fall_back_to_compatible_old(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    old_model = torch.nn.Linear(3, 2)
    _fill(old_model, 1.0)
    assert _manager(old_model, root).save(curr_step=1, force=True)
    changed_model = torch.nn.Linear(4, 2)
    _fill(changed_model, 2.0)
    assert _manager(changed_model, root).save(curr_step=2, force=True)

    with pytest.raises((ValueError, RuntimeError), match="(?i)(shape|incompatib|size)"):
        _manager(torch.nn.Linear(3, 2), root, resume=True).load()


def test_repeated_failed_publications_preserve_last_good_checkpoint(gloo_pg, tmp_path, monkeypatch):
    import cell_observatory_platform.training.checkpoint as checkpoint_module

    root = tmp_path / "checkpoints"
    model = torch.nn.Linear(3, 2)
    writer = _manager(model, root)
    _fill(model, 1.0)
    assert writer.save(curr_step=1, force=True)
    original_save = checkpoint_module.dcp.save

    def fail_after_dcp_writes(*args, **kwargs):
        original_save(*args, **kwargs)
        raise OSError("injected failure after shard and DCP metadata writes")

    for value in (2.0, 3.0):
        _fill(model, value)
        with monkeypatch.context() as patch:
            patch.setattr(checkpoint_module.dcp, "save", fail_after_dcp_writes)
            with pytest.raises((OSError, RuntimeError)):
                writer.save(curr_step=2, force=True)

        resumed_model = torch.nn.Linear(3, 2)
        step, _ = _manager(resumed_model, root, resume=True).load()
        assert step == 1, "a failed save was published as a resumable checkpoint"
        _assert_filled(resumed_model, 1.0)

    _fill(model, 4.0)
    assert writer.save(curr_step=2, force=True)
    resumed_model = torch.nn.Linear(3, 2)
    step, _ = _manager(resumed_model, root, resume=True).load()
    assert step == 2
    _assert_filled(resumed_model, 4.0)


def test_read_failure_falls_back_when_older_optimizer_has_unused_parameter(gloo_pg, tmp_path):
    from cell_observatory_platform.training.optimizers import OptimizersContainer

    class WithUnused(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(3, 2)
            self.unused = torch.nn.Parameter(torch.ones(3))

    root = tmp_path / "checkpoints"

    def build(resume=False):
        model = WithUnused()
        optimizers = OptimizersContainer([model], torch.optim.AdamW, {"lr": 0.01, "fused": False})
        manager = DCPCheckpointManager(
            model_parts=[model], optimizers=optimizers,
            save_checkpointdir=root, resume_checkpointdir=root if resume else None,
        )
        return model, optimizers, manager

    model, optimizers, writer = build()
    model.used(torch.ones(2, 3)).sum().backward()
    optimizers.step()
    optimizers.zero_grad()
    assert writer.save(curr_step=1, force=True)
    expected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    # The newer checkpoint has optimizer entries the older one does not.
    (model.used(torch.ones(2, 3)).sum() + model.unused.sum()).backward()
    optimizers.step()
    assert writer.save(curr_step=2, force=True)
    shard = next((root / "step-2").glob("*.distcp"))
    shard.write_bytes(b"!" * shard.stat().st_size)

    restored, restored_optimizers, loader = build(resume=True)
    step, _ = loader.load()
    assert step == 1
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, expected[name])
    unused = restored_optimizers[0].state[restored.unused]
    assert torch.count_nonzero(unused["exp_avg"]) == 0
    assert torch.count_nonzero(unused["exp_avg_sq"]) == 0
    assert float(unused["step"]) == 0
