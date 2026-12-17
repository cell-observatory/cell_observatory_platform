"""Which DeepSpeed checkpoints a resume takes as they are.

* One written before checkpoints kept a sidecar and random-number states (a legacy
  checkpoint) still resumes, with a warning.
* One written with both that has lost either is damaged: the resume takes the version
  before it, and with none before it the resume is an error, never a silent restart of
  the counters and the random streams.
* A version written by another number of ranks is refused, not skipped.
* A resume loads the run's own checkpoint whole, whatever the filters of a pretrained
  start say.

Real files and a small engine in DeepSpeed's place, as in
test_deepspeed_recovery_acceptance.py; this engine keeps the client state beside its own
entries of the model states file. Only the manager's original interface is used, so the
tests run on the code before these changes too.
"""

import json
import logging
import shutil
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from cell_observatory_platform.training.checkpoint import CheckpointManager

TAG = "latest_model"
STATES = "mp_rank_00_model_states.pt"
SIDECAR = "checkpoint_meta.json"


def _states(engine, **client_state):
    """What a model states file holds: the engine's entries, and the client state beside them."""
    return {
        "module": engine.module.state_dict(),
        "ds_config": {"zero_optimization": {"stage": 0}},
        **client_state,
    }


class _Engine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.module = torch.nn.Sequential(
            OrderedDict(backbone=torch.nn.Linear(3, 3), head=torch.nn.Linear(3, 2))
        )

    def save_checkpoint(self, save_dir, tag, client_state=None, save_latest=True, **kwargs):
        tag_dir = Path(save_dir) / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        torch.save(_states(self, **(client_state or {})), tag_dir / STATES)
        if save_latest:
            (Path(save_dir) / "latest").write_text(tag)
        return True

    def load_checkpoint(self, load_dir, tag, custom_load_fn=None, **kwargs):
        path = Path(load_dir) / tag / STATES
        payload = torch.load(path, weights_only=False)
        if custom_load_fn is not None:
            custom_load_fn(payload["module"], self.module)
        else:
            self.module.load_state_dict(payload["module"])
        return str(path), {k: v for k, v in payload.items() if k not in ("module", "ds_config")}


def _fill(module, value):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.fill_(value)


def _check(module, value):
    for parameter in module.parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, value))


def _manager(engine, root, resume=None, pretrained=None, **kwargs):
    return CheckpointManager(
        model=engine, zero_stage=0, load_universal_checkpoint=False,
        save_checkpointdir=root, resume_checkpointdir=resume,
        pretrained_checkpointdir=pretrained, checkpoint_tag=TAG, **kwargs,
    )


def _save(manager, step):
    manager.save(prefix=TAG, metadata={"iter": step, "epoch": 0})


def _two_versions(root):
    """Versions of steps 1 and 2 under ``root``, their weights filled with the step."""
    model = _Engine()
    writer = _manager(model, root)
    for step in (1, 2):
        _fill(model, float(step))
        _save(writer, step)


def _damage(root, how):
    sidecar = root / TAG / SIDECAR
    if how == "sidecar_deleted":
        sidecar.unlink()
    else:  # the sidecar still reads, and no longer names the random-number states
        meta = json.loads(sidecar.read_text())
        meta.pop("rng_ranks", None)
        sidecar.write_text(json.dumps(meta))


DAMAGE = pytest.mark.parametrize("how", ["sidecar_deleted", "rng_ranks_deleted"])


@pytest.mark.parametrize("with_sidecar", [False, True], ids=["without_sidecar", "with_sidecar"])
def test_legacy_checkpoint_still_resumes(gloo_pg, tmp_path, caplog, with_sidecar):
    root = tmp_path / "checkpoints"
    saved = _Engine()
    _fill(saved, 1.0)
    lineage = {"iter": 5, "epoch": 1, "best_loss": 0.5}
    # as the code before the format key wrote it: no key, no random-number states
    (root / TAG).mkdir(parents=True)
    torch.save(_states(saved, **lineage), root / TAG / STATES)
    if with_sidecar:
        (root / TAG / SIDECAR).write_text(json.dumps(lineage))

    restored = _Engine()
    with caplog.at_level(logging.WARNING):
        _, meta = _manager(restored, root, resume=root).load()

    _check(restored, 1.0)
    if with_sidecar:
        assert (meta["iter"], meta["epoch"], meta["best_loss"]) == (5, 1, 0.5)
    else:
        assert meta["synthesized_default"] is True
        assert "MISSING" in caplog.text


@DAMAGE
def test_current_checkpoint_that_lost_its_metadata_falls_back_to_the_version_before(gloo_pg, tmp_path, how):
    root = tmp_path / "checkpoints"
    _two_versions(root)
    _damage(root, how)

    restored = _Engine()
    _, meta = _manager(restored, root, resume=root).load()

    _check(restored, 1.0)
    assert meta["iter"] == 1
    assert "saved with both" in (root / TAG / "UNUSABLE").read_text()


@DAMAGE
def test_current_checkpoint_that_lost_its_metadata_is_not_resumed_as_a_legacy_one(gloo_pg, tmp_path, how):
    root = tmp_path / "checkpoints"
    _save(_manager(_Engine(), root), 1)
    _damage(root, how)
    with pytest.raises(RuntimeError, match="saved with both"):
        _manager(_Engine(), root, resume=root).load()


def test_version_written_by_another_number_of_ranks_is_refused_not_skipped(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    _two_versions(root)
    # as if two ranks had written the newest version
    newest = root / TAG
    meta = json.loads((newest / SIDECAR).read_text())
    meta["rng_ranks"] = 2
    (newest / SIDECAR).write_text(json.dumps(meta))
    if (newest / "rng_rank_0.json").exists():  # the code before these changes wrote none
        shutil.copy(newest / "rng_rank_0.json", newest / "rng_rank_1.json")

    with pytest.raises(RuntimeError, match="written by 2 rank"):
        _manager(_Engine(), root, resume=root).load()
    assert not (newest / "UNUSABLE").exists()  # it is intact: the step-1 version is no substitute


def test_resume_under_a_changed_setting_is_refused_not_skipped(gloo_pg, tmp_path):
    from cell_observatory_platform.training.checkpoint_metadata import ResumeContractError, build_resume_contract

    def contract(dropout):
        return build_resume_contract({"models": {"dropout": dropout}}, world_size=1, steps_per_epoch=10)

    root = tmp_path / "checkpoints"
    writer = _manager(_Engine(), root)
    writer.resume_contract = contract(0.1)  # as the trainer sets it
    for step in (1, 2):
        _save(writer, step)

    reader = _manager(_Engine(), root, resume=root)
    reader.resume_contract = contract(0.0)
    with pytest.raises(ResumeContractError, match="models.dropout"):
        reader.load()
    assert not (root / TAG / "UNUSABLE").exists()


def test_resume_loads_every_weight_whatever_the_pretrained_filters_say(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    model = _Engine()
    _fill(model, 1.0)
    _save(_manager(model, root), 1)
    filters = dict(use_custom_state_dict_filter=True, ckpt_include_prefixes=["backbone"])

    pretrained = _Engine()
    _fill(pretrained, 0.0)
    _manager(pretrained, tmp_path / "new_run", pretrained=root, **filters).load()
    _check(pretrained.module.backbone, 1.0)  # a pretrained start takes the weights the filter names
    _check(pretrained.module.head, 0.0)

    resumed = _Engine()
    _fill(resumed, 0.0)
    _manager(resumed, root, resume=root, **filters).load()
    _check(resumed, 1.0)  # a resume takes all of them
