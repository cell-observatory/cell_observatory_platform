"""The resume contract: a full resume is refused, with the changed settings named, when the
run differs from the one that wrote the checkpoint in what fixes its data order, its model
or its optimizer and schedule trajectory. Where things are read from and written to, and
how fast, may change. Synthetic configs; the DCP manager on a gloo process group."""

import copy
import re

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from cell_observatory_platform.training.checkpoint import DCPCheckpointManager
from cell_observatory_platform.training.checkpoint_metadata import (
    ResumeContractError,
    build_resume_contract,
    check_resume_contract,
)
from cell_observatory_platform.training.optimizers import OptimizersContainer
from cell_observatory_platform.training.schedulers import build_lr_schedulers

CONFIG = {
    "backend": "TORCHTITAN",
    "seed": 3,
    "clusters": {"batch_size": 8, "batch_size_per_gpu": 2, "timelimit": "24:00"},
    "datasets": {
        "split": 0.9,
        "max_rows": 100,
        "roi_ids": [4, 5, 6],
        "databases": {"data_root": "/data/a", "table": "cubes", "verbose": False},
        "preprocessor": {"cache_dir": "/scratch/a", "dtype": "uint16"},
    },
    "models": {
        "depth": 12,
        "dropout": 0.1,
        "drop_path": 0.2,
        "decoder": {"fuser_layer_drop_path": 0.05},
        "weights_path": "/weights/a.pt",
    },
    "parallelism": {
        "training": {"data_parallel_shard_degree": -1, "data_parallel_replicate_degree": 1},
        "comm": {"train_timeout_seconds": 100},
    },
    "deepspeed": {"zero_optimization": {"stage": 2, "allgather_bucket_size": 5e8}, "gradient_clipping": 1.0},
    "optimizers": {"lr": 1e-4},
    "schedulers": {"epochs": 3, "warmup": 1},
    "paths": {"outdir": "/out/a"},
    "loggers": {"logdir": "/out/a/logs"},
    "hooks": {"hooks_list": [{"name": "periodic_checkpointer"}]},
}


def _changed(path, value):
    """CONFIG with the value at the dotted ``path`` replaced."""
    config = copy.deepcopy(CONFIG)
    *parents, leaf = path.split(".")
    node = config
    for key in parents:
        node = node[key]
    node[leaf] = value
    return config


def _contract(config=CONFIG, world_size=4, steps_per_epoch=10, total_steps=30):
    return build_resume_contract(
        OmegaConf.create(config), world_size=world_size, steps_per_epoch=steps_per_epoch, total_steps=total_steps
    )


def _sidecar(config=CONFIG):
    """What a checkpoint's sidecar holds of the run that wrote it."""
    return {"resume_contract": _contract(config), "hydra_config": copy.deepcopy(config)}


def test_unchanged_run_resumes():
    check_resume_contract(_sidecar(), _contract(), "step-10")
    check_resume_contract(_sidecar(), None, "step-10")  # a manager without a trainer checks nothing


@pytest.mark.parametrize(
    "path, value",
    [
        ("seed", 4),
        ("clusters.batch_size", 16),
        ("datasets.split", 0.8),
        ("datasets.roi_ids", [4, 5, 7]),  # as many rows, other rows
        ("datasets.preprocessor.dtype", "float32"),
        ("models.depth", 8),
        ("models.dropout", 0.0),  # every tensor keeps its shape: only this comparison can refuse it
        ("models.drop_path", 0.3),  # a rate, not a location
        ("models.decoder.fuser_layer_drop_path", 0.1),
        ("parallelism.training.data_parallel_shard_degree", 2),
        ("parallelism.training.data_parallel_replicate_degree", 2),
        ("deepspeed.zero_optimization.stage", 3),
        ("deepspeed.gradient_clipping", 0.5),
        ("optimizers.lr", 2e-4),
        ("schedulers.epochs", 4),
    ],
)
def test_changed_training_setting_is_refused_and_named(path, value):
    with pytest.raises(ResumeContractError, match=re.escape(path)) as error:
        check_resume_contract(_sidecar(), _contract(_changed(path, value)), "step-10")
    assert "pretrained_checkpointdir" in str(error.value)  # how to start from the weights alone


@pytest.mark.parametrize("changed", [{"world_size": 8}, {"steps_per_epoch": 12}, {"total_steps": 40}], ids=str)
def test_changed_world_size_or_step_count_is_refused(changed):
    (name,) = changed
    with pytest.raises(ResumeContractError, match=name):
        check_resume_contract(_sidecar(), _contract(**changed), "step-10")


@pytest.mark.parametrize(
    "path, value",
    [
        ("datasets.databases.data_root", "/data/b"),
        ("datasets.databases.verbose", True),
        ("datasets.preprocessor.cache_dir", "/scratch/b"),
        ("models.weights_path", "/weights/b.pt"),
        ("parallelism.comm.train_timeout_seconds", 600),
        ("deepspeed.zero_optimization.allgather_bucket_size", 1e9),
        ("clusters.timelimit", "12:00"),
        ("paths.outdir", "/out/b"),
        ("loggers.logdir", "/out/b/logs"),
        ("hooks.hooks_list", []),
    ],
)
def test_where_it_reads_and_writes_and_how_fast_may_change(path, value):
    check_resume_contract(_sidecar(), _contract(_changed(path, value)), "step-10")


def test_checkpoint_without_a_contract_is_compared_on_its_saved_config():
    legacy = {"hydra_config": copy.deepcopy(CONFIG)}
    check_resume_contract(legacy, _contract(world_size=8), "step-10")  # its world size is unknown
    with pytest.raises(ResumeContractError, match="models.dropout"):
        check_resume_contract(legacy, _contract(_changed("models.dropout", 0.0)), "step-10")


def test_contract_saved_before_a_setting_was_compared_is_completed_from_the_saved_config():
    sidecar = _sidecar()
    sidecar["resume_contract"] = {k: v for k, v in sidecar["resume_contract"].items() if not k.startswith("models.")}
    check_resume_contract(sidecar, _contract(), "step-10")
    with pytest.raises(ResumeContractError, match="models.dropout"):
        check_resume_contract(sidecar, _contract(_changed("models.dropout", 0.0)), "step-10")


# ------------------------------------------------------------ in the manager --
class _TrainState:
    def state_dict(self):
        return {"iteration": 0, "epoch": 0, "best_metric": float("inf")}

    def load_state_dict(self, state_dict):
        pass


def _manager(root, contract, resume=False):
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizers = OptimizersContainer(
        [model], torch.optim.AdamW,
        {"lr": 1e-3, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.01, "fused": False, "foreach": True},
    )
    schedulers = build_lr_schedulers(
        optimizers,
        {"schedule": "linear_warmup_stable_decay", "warmup": 1, "cooldown": 0,
         "decay_type": "cosine", "cos_min_ratio": 0.1},
        training_steps=30,
        steps_per_epoch=10,
    )
    manager = DCPCheckpointManager(
        model_parts=[model],
        optimizers=optimizers,
        lr_schedulers=schedulers,
        states={"train_state": _TrainState()},
        save_checkpointdir=root,
        save_period=1,
        keep_latest_k=0,
        resume_checkpointdir=root if resume else None,
    )
    manager.resume_contract = contract  # as the trainer sets it
    return model, optimizers, manager


def test_resume_with_a_changed_setting_is_refused_without_falling_back(gloo_pg, tmp_path):
    root = tmp_path / "checkpoints"
    model, optimizers, writer = _manager(root, _contract(world_size=1))
    for step in (1, 2):
        optimizers.zero_grad()
        model(torch.randn(3, 4)).sum().backward()
        optimizers.step()
        assert writer.save(curr_step=step, force=True)

    *_, reader = _manager(root, _contract(_changed("models.dropout", 0.0), world_size=1), resume=True)
    with pytest.raises(ResumeContractError, match="models.dropout"):
        reader.load()
    # the checkpoints are intact: the older one is no substitute, and the unchanged run resumes
    assert not list(root.glob("step-*/UNUSABLE"))
    *_, unchanged = _manager(root, _contract(world_size=1), resume=True)
    assert unchanged.load()[0] == 2
