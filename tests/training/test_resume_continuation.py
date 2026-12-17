"""A run that was killed, or told to stop, and then resumed by fresh objects -- as the next
job of a chain builds them -- goes on as the run that was never interrupted.

Both trainer contracts are driven through their real loops (run / run_epoch / run_step /
run_validation) with the real hooks, AdamW and checkpoint managers, on synthetic batches:

* TorchNativeTrainer with DCPCheckpointManager and the LR and WD schedules,
* EpochBasedTrainer with CheckpointManager and a small file-backed engine in the place of
  DeepSpeed's.

The trainers are made without their constructors, which need Ray, a device mesh and a
database; ``_native_resume`` and ``_epoch_based_resume`` repeat the constructors' last
lines, which turn the loaded state into loop counters. The data loader is replaced by one
with the contract the loops rely on: the order of an epoch depends on (seed, epoch) only,
and ``skip_batches`` drops the batches a resumed epoch has already used.

The tests that interrupt a run with a wall-clock save and a kill use nothing the original
code lacks, so they run there too, and fail there on the continuation.
"""

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

import cell_observatory_platform.training.loops as loops
from cell_observatory_platform.training.checkpoint import (
    CheckpointManager,
    DCPCheckpointManager,
    WallClockTrigger,
)
from cell_observatory_platform.training.helpers import (
    TRAINING_DONE_MARKER,
    initial_best_metric,
    log_loss_dict,
    resume_run,
    set_global_seed,
)
from cell_observatory_platform.training.hooks import (
    BestMetricSaver,
    EarlyStopHook,
    EMASchedulerHook,
    HookBase,
    LRScheduler,
    PeriodicCheckpointer,
    PeriodicWriter,
    WeightDecayScheduleHook,
)
from cell_observatory_platform.training.loggers import EventRecorder
from cell_observatory_platform.training.optimizers import OptimizersContainer
from cell_observatory_platform.training.schedulers import build_lr_schedulers, build_wd_schedulers

SEED = 11
STEPS_PER_EPOCH, EPOCHS, VAL_STEPS = 4, 3, 2
TOTAL_STEPS = STEPS_PER_EPOCH * EPOCHS
TAG = "latest_model"
ADAMW = {"lr": 0.05, "betas": (0.9, 0.95), "weight_decay": 0.05, "fused": False}
# a learning rate that differs at every step: a resume one step off shows in the trace
LR_SCHEDULE = {
    "schedule": "warmup_decay_cooldown_min",
    "warmup": 1,
    "cooldown": 0,
    "decay_type": "cosine",
    "cos_min_ratio": 0.1,
    "warmup_min_ratio": 0.2,
}
WD_SCHEDULE = {"enabled": True, "ref_wd": 0.05, "final_wd": 0.4}


class _Killed(Exception):
    """The job died here."""


class _Model(nn.Module):
    """Random in two ways -- dropout draws from the global torch generator, ``rng`` is a
    generator of the model's own, as SAM2.rng -- and with a buffer that the EMA hook advances."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(6, 6)
        self.head = nn.Linear(6, 1)
        self.dropout = nn.Dropout(0.3)
        self.rng = np.random.default_rng(5)
        self.register_buffer("ema", torch.zeros(6, 6))

    def forward(self, data_sample):
        scale = float(self.rng.uniform(0.5, 1.5))
        hidden = self.dropout(torch.tanh(self.lin(data_sample["input"])))
        loss = ((self.head(hidden) * scale - data_sample["target"]) ** 2).mean()
        return {"step_loss": loss}, None

    def ema_update(self, beta):
        with torch.no_grad():
            self.ema.mul_(beta).add_(self.lin.weight, alpha=1.0 - beta)


class _Preprocessor(nn.Module):
    """Random preprocessing: the Python, NumPy and torch global generators and a generator
    of its own, as the real preprocessors and their transforms draw."""

    def __init__(self, seen):
        super().__init__()
        self.seen = seen  # the id of every batch it was given, in order
        self.generator = torch.Generator().manual_seed(23)

    def forward(self, data_sample, data_time=None, idx=None):
        self.seen.append(data_sample["id"])
        noise = torch.randn(data_sample["input"].shape, generator=self.generator)
        scale = 1.0 + 0.1 * random.random() + 0.1 * float(np.random.rand())
        return {
            "input": (data_sample["input"] + 0.1 * noise) * scale + 0.1 * torch.rand(()),
            "target": data_sample["target"],
            "metainfo": {"id": data_sample["id"]},
        }


def _batch(split, epoch, i):
    generator = torch.Generator().manual_seed(7919 * epoch + i + (500 if split == "val" else 0))
    return {
        "id": (split, epoch, i),
        "input": torch.randn(3, 6, generator=generator),
        "target": torch.randn(3, 1, generator=generator),
    }


def _loader(seed, epoch, skip_batches=0):
    """In the place of get_dataloader_ray: (train batches, validation batches, None)."""
    # a permutation that (seed, epoch) fixes: 3, 2, 1, 0 in epoch 0, then 0, 3, 2, 1, then 1, 0, 3, 2
    order = [(3 * i + epoch + seed) % STEPS_PER_EPOCH for i in range(STEPS_PER_EPOCH)]
    train = [_batch("train", epoch, i) for i in order][skip_batches:]
    return train, [_batch("val", epoch, j) for j in range(VAL_STEPS)], None


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setattr(loops, "get_dataloader_ray", _loader)


class _Engine:
    """What the trainer and CheckpointManager use of a DeepSpeed engine, on a real module and
    optimizer, with one model states file per tag."""

    def __init__(self, module, optimizer):
        self.module, self.optimizer = module, optimizer

    def __getattr__(self, name):  # as the engine: what it does not define is the module's
        return getattr(self.module, name)

    def __call__(self, data_sample):
        return self.module(data_sample)

    def backward(self, loss):
        loss.backward()

    def step(self):
        self.optimizer.step()
        self.optimizer.zero_grad()

    def save_checkpoint(self, save_dir, tag=None, client_state=None, save_latest=True, **kwargs):
        folder = Path(save_dir) / tag
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "module": self.module.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "ds_config": {"zero_optimization": {"stage": 0}},
                **(client_state or {}),  # beside the engine's own entries
            },
            folder / "mp_rank_00_model_states.pt",
        )
        if save_latest:
            (Path(save_dir) / "latest").write_text(tag)
        return True

    def load_checkpoint(self, load_dir, tag=None, load_optimizer_states=True, custom_load_fn=None, **kwargs):
        path = Path(load_dir) / tag / "mp_rank_00_model_states.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        if custom_load_fn is not None:
            custom_load_fn(state["module"], self.module)
        else:
            self.module.load_state_dict(state["module"])
        if load_optimizer_states:
            self.optimizer.load_state_dict(state["optimizer"])
        return str(path), {k: v for k, v in state.items() if k not in ("module", "optimizer")}


class _NoWriters:
    def write(self):
        pass

    def close(self):
        pass


class _NoEvaluator:
    """The validation losses reach the recorder through log_loss_dict, as in a real run."""

    def process(self, data_sample, outputs, loss_dict):
        pass

    def evaluate(self):
        return {}

    def reset(self):
        pass


class _Script(HookBase):
    """Records what every step used, and plays the interruption of a run.

    ``save_at`` / ``stop_at``: a wall-clock save falls due, or a stop is requested, while
    the step that completes that many optimizer steps is running. ``kill_at``: the job
    dies in the step after that many."""

    def __init__(self, run, save_at=None, kill_at=None, stop_at=None):
        self.run, self.save_at, self.kill_at, self.stop_at = run, save_at, kill_at, stop_at

    def after_step(self, data_sample, outputs, loss_dict):
        t = self.trainer
        optimizer = t.optimizers[0] if isinstance(t.optimizers, OptimizersContainer) else t.optimizers
        group = optimizer.param_groups[0]
        # registered first: the schedule hooks have not yet moved on from what this step used
        self.run.trace.append((t._iter, float(loss_dict["step_loss"]), group["lr"], group["weight_decay"]))
        if t._iter + 1 == self.save_at:
            self.run.clock[0] += 10.0
        if t._iter + 1 == self.stop_at:
            from cell_observatory_platform.training.preemption import request_stop

            request_stop(t.cfg.paths.outdir, reason="test")
        if t._iter == self.kill_at:
            raise _Killed()

    def after_val_step(self, data_sample, outputs, loss_dict):
        log_loss_dict(self.trainer, loss_dict, phase="validation", scope="epoch")
        self.run.val_trace.append((self.trainer._epoch, float(loss_dict["step_loss"])))

    def after_validation(self):
        self.run.events.append(("validation", self.trainer._epoch))

    def after_epoch(self):
        self.run.events.append(("after_epoch", self.trainer._epoch))


def _cfg(outdir, backend):
    checkpoints = str(outdir / "checkpoints")
    return OmegaConf.create(
        {
            "backend": backend,
            "seed": SEED,
            "experiment_name": "resume_continuation",
            # as every job of a chain: resume from the run's own checkpoints, once there are any
            "paths": {"outdir": str(outdir), "resume_checkpointdir": checkpoints},
            "loggers": {"logdir": str(outdir / "logs")},
            "evaluation": {"val_mode": "min"},
            "schedulers": {"epochs": EPOCHS},
            "checkpoint": {
                "checkpoint_manager": {
                    "save_checkpointdir": checkpoints,
                    "resume_checkpointdir": checkpoints,
                    "checkpoint_tag": TAG,
                }
            },
        }
    )


def _set_up(t, cfg, run, module, hooks_before, backend, script):
    """What both constructors set: counters, recorder, preprocessor and hooks."""
    writers = _NoWriters()
    checkpointer = PeriodicCheckpointer(file_prefix=TAG, backend=backend, time_interval=3600)
    # the test's clock: a wall-clock save is due when _Script says so
    checkpointer._clock = WallClockTrigger(1.0, clock=lambda: run.clock[0])
    t.cfg = t.pristine_cfg = cfg
    t.stop_training, t._at_accumulation_boundary = False, True
    t._epoch, t._iter, t._val_iter = 0, 0, 0
    t.steps_per_epoch, t._max_epochs = STEPS_PER_EPOCH, EPOCHS
    t.val_begin, t.val_interval = 0, 1
    t.dataloader_config = {"seed": SEED}
    t.event_recorder = EventRecorder()
    t.event_writers_list = writers
    t.evaluator = _NoEvaluator()
    t.preprocessor = _Preprocessor(run.seen)
    t._hooks = []
    t.register_hooks(
        [
            _Script(run, **script),
            *hooks_before,
            EMASchedulerHook(ema_start=0.5, ema_end=0.9),
            EarlyStopHook(patience=100, stopping_threshold=0.0, mode="min", metric_name="step_loss"),
            BestMetricSaver(metric_name="step_loss", compare_fn="min"),
            PeriodicWriter(writers=writers),
            checkpointer,
        ]
    )
    run.trainer, run.module = t, module


def _as_the_constructors(t):
    """What the constructors add for a resume and a stop: the preprocessor's generators, the
    resume contract and the stop request. The original code has none of the three."""
    manager = t.checkpoint_manager
    if not hasattr(manager, "rng_roots"):
        return
    from cell_observatory_platform.training.checkpoint_metadata import build_resume_contract
    from cell_observatory_platform.training.preemption import StopRequest

    manager.rng_roots["preprocessor"] = t.preprocessor
    manager.resume_contract = build_resume_contract(
        t.pristine_cfg, world_size=1, steps_per_epoch=STEPS_PER_EPOCH, total_steps=TOTAL_STEPS
    )
    t.stop_request = StopRequest(t.cfg.paths.outdir, poll_interval_s=0.0)


def _new_run():
    return SimpleNamespace(trace=[], val_trace=[], events=[], seen=[], clock=[0.0])


def _native(outdir, **script):
    """A TorchNativeTrainer on ``outdir``: a fresh run, or the continuation of what is there."""
    run, cfg = _new_run(), _cfg(outdir, "TORCHTITAN")
    set_global_seed(SEED)
    model = _Model()
    t = object.__new__(loops.TorchNativeTrainer)
    t.model, t.model_parts = model, [model]
    t.optimizers = OptimizersContainer([model], torch.optim.AdamW, dict(ADAMW))
    t.schedulers = build_lr_schedulers(
        t.optimizers, LR_SCHEDULE, training_steps=TOTAL_STEPS, steps_per_epoch=STEPS_PER_EPOCH
    )
    t.wd_schedulers = build_wd_schedulers(t.optimizers, WD_SCHEDULE, training_steps=TOTAL_STEPS)
    t.iteration_mode, t.total_steps, t.val_every_n_steps = "epoch", TOTAL_STEPS, None
    t.checkpoint_save_period = STEPS_PER_EPOCH  # checkpoint_every_n_epochs: 1
    t.max_norm = 1e9
    t.timers = t.metrics_processor = None
    t._pg_timeouts_adjusted = True  # no mesh, no communication timeouts to adjust
    _set_up(
        t, cfg, run, model,
        [LRScheduler(backend="TORCHTITAN"), WeightDecayScheduleHook(backend="TORCHTITAN")],
        "TORCHTITAN", script,
    )
    manager_cfg = cfg.checkpoint.checkpoint_manager
    t.checkpoint_manager = DCPCheckpointManager(
        model_parts=t.model_parts,
        optimizers=t.optimizers,
        lr_schedulers=t.schedulers,
        states={"train_state": t, "wd_schedulers": t.wd_schedulers},
        save_checkpointdir=manager_cfg.save_checkpointdir,
        save_period=t.checkpoint_save_period,
        keep_latest_k=3,
        resume_checkpointdir=manager_cfg.resume_checkpointdir,
    )
    _as_the_constructors(t)
    _native_resume(t, cfg)
    return run


def _native_resume(t, cfg):
    """The last lines of TorchNativeTrainer.__init__."""
    best_metric, step, epoch = resume_run(t, cfg)
    t.start_epoch, t.start_iter, t.best_metric = epoch, step, best_metric
    t._iter, t._val_iter = t.start_iter, 0
    t._epoch = t._iter // t.steps_per_epoch
    t._epoch_step_offset = t._iter % t.steps_per_epoch
    t.start_epoch = t._epoch
    t._curr_val_metric = initial_best_metric(cfg)


def _epoch_based(outdir, **script):
    """An EpochBasedTrainer on ``outdir``: a fresh run, or the continuation of what is there."""
    run, cfg = _new_run(), _cfg(outdir, "DEEPSPEED")
    set_global_seed(SEED)
    module = _Model()
    optimizer = torch.optim.AdamW(module.parameters(), **ADAMW)
    t = object.__new__(loops.EpochBasedTrainer)
    manager_cfg = cfg.checkpoint.checkpoint_manager
    t.checkpoint_manager = CheckpointManager(
        model=module,
        zero_stage=0,
        load_universal_checkpoint=False,
        save_checkpointdir=manager_cfg.save_checkpointdir,
        save_period=1,
        resume_checkpointdir=manager_cfg.resume_checkpointdir,
        checkpoint_tag=TAG,
        use_custom_state_dict_filter=True,  # the default of configs/checkpoint/checkpoint.yaml
    )
    # as after deepspeed.initialize: the engine takes the module's place
    t.model = t.checkpoint_manager.model = _Engine(module, optimizer)
    t.optimizers = optimizer
    _set_up(t, cfg, run, module, [], "DEEPSPEED", script)
    _as_the_constructors(t)
    _epoch_based_resume(t, cfg)
    return run


def _epoch_based_resume(t, cfg):
    """The lines of EpochBasedTrainer.__init__ that follow the engine's construction. Its
    replay of the LR and WD schedules is left out: this run has a constant learning rate."""
    best_metric, step, epoch = resume_run(t, cfg)
    t.start_epoch, t.start_iter, t.best_metric = epoch, step, best_metric
    t._epoch, t._iter, t._val_iter = t.start_epoch, t.start_iter, 0
    t._epoch_step_offset = t._iter % t.steps_per_epoch
    t._curr_val_metric = initial_best_metric(cfg)


def _finish(run):
    """Run to the end, and keep what the run ends with."""
    t = run.trainer
    t.run()
    optimizer = t.optimizers[0] if isinstance(t.optimizers, OptimizersContainer) else t.optimizers
    run.final = {
        "model": {k: v.clone() for k, v in run.module.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "lr_schedule": t.schedulers.state_dict() if hasattr(t, "schedulers") else None,
        "wd_schedule": t.wd_schedulers.state_dict() if hasattr(t, "wd_schedulers") else None,
        "trainer": t.state_dict(),
        # the next number of every random stream
        "next_draws": [
            random.random(),
            float(np.random.rand()),
            float(torch.rand(())),
            float(run.module.rng.uniform()),
            float(torch.rand((), generator=t.preprocessor.generator)),
        ],
    }
    return run


def _other_startup_draws(run):
    """A resumed process draws other random numbers while it starts than the run it continues
    had drawn by its checkpoint. None of them may reach the resumed steps."""
    random.random()
    np.random.rand(3)
    torch.rand(5)
    run.module.rng.uniform(size=4)
    torch.rand(2, generator=run.trainer.preprocessor.generator)


def _same(a, b, where="final"):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for key in a:
            _same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def _position_of_train_step(reference, k):
    """Where, among the batches the reference run preprocessed, the batch of step ``k`` is."""
    return [i for i, batch in enumerate(reference.seen) if batch[0] == "train"][k]


def _assert_continues(reference, resumed, k):
    """``resumed`` picked the run up after ``k`` optimizer steps and went on as ``reference`` did:
    the loss, learning rate and weight decay of every step, the batches in their order, every
    validation and epoch end, and the state and random streams the run ends with."""
    assert resumed.trainer.start_iter == k
    assert resumed.trace == reference.trace[k:]
    assert resumed.seen == reference.seen[_position_of_train_step(reference, k):]
    first_epoch = k // STEPS_PER_EPOCH  # the first epoch whose end the resumed run reaches
    assert resumed.val_trace == [v for v in reference.val_trace if v[0] >= first_epoch]
    assert resumed.events == [e for e in reference.events if e[1] >= first_epoch]
    _same(resumed.final, reference.final)


BUILDERS = pytest.mark.parametrize("build", [_native, _epoch_based], ids=["torch_native", "deepspeed"])
# after 6 steps: in the middle of the second epoch. After 8: its last step, with the
# validation and the epoch-end hooks of that epoch still to run.
INTERRUPTIONS = pytest.mark.parametrize("k", [6, 8], ids=["mid_epoch", "last_step_of_epoch"])


def test_reference_run_is_what_the_tests_assume(gloo_pg, loader, tmp_path):
    """The run these tests compare against: every step differs from the one before, so a
    continuation that is off by a step, a batch or a draw cannot pass."""
    reference = _finish(_native(tmp_path / "reference"))
    steps, losses, lrs, wds = zip(*reference.trace)
    assert steps == tuple(range(TOTAL_STEPS))
    assert len(set(losses)) == len(set(lrs)) == len(set(wds)) == TOTAL_STEPS
    train = [batch for batch in reference.seen if batch[0] == "train"]
    assert len(set(train)) == TOTAL_STEPS and train != sorted(train)  # every batch once, shuffled
    assert reference.events == [(what, e) for e in range(EPOCHS) for what in ("validation", "after_epoch")]
    assert (tmp_path / "reference" / TRAINING_DONE_MARKER).exists()


@BUILDERS
@INTERRUPTIONS
def test_killed_run_continues_from_its_checkpoint_as_if_uninterrupted(gloo_pg, loader, tmp_path, build, k):
    reference = _finish(build(tmp_path / "reference"))

    first = build(tmp_path / "killed", save_at=k, kill_at=k)
    with pytest.raises(_Killed):
        first.trainer.run()
    assert not (tmp_path / "killed" / TRAINING_DONE_MARKER).exists()

    second = build(tmp_path / "killed")  # the next job: fresh objects that find the checkpoint
    _other_startup_draws(second)
    _finish(second)
    _assert_continues(reference, second, k)


@BUILDERS
@INTERRUPTIONS
def test_stop_request_saves_at_a_step_boundary_and_the_next_job_continues(gloo_pg, loader, tmp_path, build, k):
    from cell_observatory_platform.training import preemption
    from cell_observatory_platform.training.checkpoint import PROGRESS_MARKER

    reference = _finish(build(tmp_path / "reference"))
    outdir = tmp_path / "stopped"

    first = build(outdir, stop_at=k)
    first.trainer.run()  # returns: a stop on request is not an error

    # it stopped between two steps, with the completed ones saved, and says "resume me"
    assert first.trainer.preempted and first.trainer._iter == k
    assert first.trace == reference.trace[:k]
    assert first.seen == reference.seen[:_position_of_train_step(reference, k)]
    assert (outdir / "checkpoints" / PROGRESS_MARKER).read_text().split()[0] == str(k)
    assert (outdir / preemption.PREEMPTED_MARKER).exists()
    assert not (outdir / TRAINING_DONE_MARKER).exists()
    assert preemption.driver_exit_code(outdir) == preemption.PREEMPTED_EXIT_CODE

    preemption.clear_stop_request(outdir)  # the next job starts
    second = build(outdir)
    _other_startup_draws(second)
    _finish(second)
    _assert_continues(reference, second, k)
    # the two jobs together did what the uninterrupted run did: no epoch end skipped or repeated
    assert first.events + second.events == reference.events
    assert first.val_trace + second.val_trace == reference.val_trace
    assert (outdir / TRAINING_DONE_MARKER).exists()
    assert preemption.driver_exit_code(outdir) == 0
