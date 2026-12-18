import copy
import itertools
import logging
import math
import os
import random
import re
import time
from collections import defaultdict
from operator import attrgetter
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, TypedDict, Union, Iterable

# Wandb panel sections are derived from the metric category. Currently
# "timing", "loss", and "system" get their own sections (e.g.
# ``step_timing/...``, ``epoch_loss/...``). All other metrics pass
# ``category=None`` and land in the default ``step``/``epoch`` sections. See
# ``cell_observatory_platform.training.loggers.WandBEventWriter`` for how
# this is consumed.
METRIC_CATEGORIES = Literal["timing", "loss", "system"]
METRIC_CATEGORY_NAMES: tuple[METRIC_CATEGORIES, ...] = ("timing", "loss", "system")

# Canonical phase names for sample-scoped metric records. Producers should
# emit one of these; the hook calling ``log_data_sample_metrics`` injects a
# ``default_phase`` so records without an explicit ``phase`` still resolve.
METRIC_PHASES = Literal["training", "validation", "testing", "inference"]

# Mapping from canonical phase (and short legacy aliases) to the W&B prefix
# used in ``EventRecorder`` keys. ``training`` deliberately has no prefix to
# preserve current metric names like ``step_timing/data_time_sec``.
PHASE_TO_PREFIX: dict[str, Optional[str]] = {
    "training": None,
    "validation": "val",
    "testing": "test",
    "inference": "inference",
    "train": None,
    "val": "val",
    "test": "test",
}

# Per-category default units when a record does not specify ``units``. Timing
# records were historically stamped as ``_sec``; preserve that without forcing
# each producer to repeat the same string.
DEFAULT_UNITS_BY_CATEGORY: dict[Optional[str], Optional[str]] = {
    "timing": "sec",
    "loss": None,
    "system": None,
    None: None,
}


class DataSampleMetric(TypedDict, total=False):
    """Record shape stored under ``data_sample["metainfo"]["metrics"]``.

    Required keys: ``metric_name``, ``value``, ``reduce_method``.
    Optional keys: ``category``, ``phase``, ``units``.

    ``value`` may be a Python number, NumPy scalar, scalar tensor, or a
    tensor/sequence that should reduce by mean; ``log_data_sample_metrics``
    normalizes it before forwarding to ``EventRecorder.put_scalar``.
    """

    metric_name: str
    value: Any
    category: Optional[str]
    phase: Optional[str]
    reduce_method: List[str]
    units: Optional[str]


_REQUIRED_METRIC_FIELDS: tuple[str, ...] = ("metric_name", "value", "reduce_method")


def make_timing_metric(
    metric_name: str,
    value: Any,
    *,
    phase: Optional[str] = None,
    reduce_method: Optional[Sequence[str]] = None,
) -> DataSampleMetric:
    """Convenience builder for ``timing`` records used by preprocessors."""
    record: DataSampleMetric = {
        "metric_name": metric_name,
        "value": value,
        "category": "timing",
        "reduce_method": list(reduce_method) if reduce_method is not None else ["median", "max", "min"],
    }
    if phase is not None:
        record["phase"] = phase
    return record

import numpy as np
import polars as pl
import ray
import torch
import torch.nn as nn
import ujson
from omegaconf import DictConfig, open_dict
from timm.layers.weight_init import trunc_normal_
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper as ptd_checkpoint_wrapper
from torchinfo import summary

logger = logging.getLogger("ray")
logger.setLevel(logging.INFO)
logging.getLogger("ray.train._internal.checkpoint_manager").setLevel(logging.INFO)


def kill_stale_actor(name: str) -> None:
    """Kill a detached named Ray actor left over from a previous run, if present.

    A run that died without its ``finally`` (e.g. a SIGKILL'd driver) leaves its
    detached actors registered under stable names; creating our own with the same
    name would collide at init. Safe no-op when no such actor exists.
    """
    try:
        stale = ray.get_actor(name)
    except ValueError:
        return  # no such actor -- the normal case
    try:
        ray.kill(stale)
        logger.warning(f"Killed stale detached actor {name!r} from a previous run")
    except Exception as e:
        logger.warning(f"Failed to kill stale actor {name!r}: {e}")


def record_dataset_len(config, num_train_rows: int, num_val_rows: int):
    bs = config.clusters.batch_size_per_gpu

    def steps_from_rows(n_rows: int):
        return int(n_rows / bs)

    steps_per_epoch = steps_from_rows(num_train_rows)
    val_steps_per_epoch = steps_from_rows(num_val_rows) if num_val_rows > 0 else None

    with open_dict(config):
        config.runtime = {
            "train_steps_per_epoch": steps_per_epoch,
            "val_steps_per_epoch": val_steps_per_epoch,
            "n_train_rows": num_train_rows,
            "n_val_rows": num_val_rows,
        }


def _infer_steps_per_epoch(config, type: str = "train"):
    if config.datasets.dataset._target_.endswith("PretrainDatasourceRay"):
        if type == "train":
            return config.runtime.get("train_steps_per_epoch")
        elif type == "val":
            return config.runtime.get("val_steps_per_epoch")
    else:
        raise TypeError(
            f"Cannot infer steps/epoch for loader. "
            f"Extend the _infer_steps_per_epoch function to handle this type."
        )


def get_steps_per_epoch(
    config: DictConfig, 
    gradient_accumulation_steps: int = 1,
):
    with_validation_loop = isinstance(config.datasets.split, float) and config.datasets.split > 0
    # TODO: double check correctness
    steps_per_epoch = _infer_steps_per_epoch(config,type="train")
    val_steps_per_epoch = _infer_steps_per_epoch(config,
                                                 type="val") if with_validation_loop else None
    logger.info(
        f"Steps per epoch: {steps_per_epoch}, "
        f"Validation steps per epoch: {val_steps_per_epoch}"
    )

    if steps_per_epoch is None or steps_per_epoch <= 0:
        raise ValueError(
            f"Steps per epoch is None or <= 0. Cannot proceed with training."
        )
    
    if (val_steps_per_epoch is None or val_steps_per_epoch <= 0) and with_validation_loop:
        raise ValueError("Validation Dataloader is provided but validation steps per epoch is None or <= 0.")
    
    if gradient_accumulation_steps > 1:
        if steps_per_epoch % gradient_accumulation_steps != 0:
            logger.warning(
                "steps_per_epoch (%d) not divisible by gradient_accumulation_steps (%d); "
                "last %d microbatches of the epoch will be dropped.",
                steps_per_epoch,
                gradient_accumulation_steps,
                steps_per_epoch % gradient_accumulation_steps,
            )
        steps_per_epoch = steps_per_epoch // gradient_accumulation_steps
        if val_steps_per_epoch is not None:
            if val_steps_per_epoch % gradient_accumulation_steps != 0:
                logger.warning(
                    "val_steps_per_epoch (%d) not divisible by gradient_accumulation_steps (%d); "
                    "last %d microbatches of the epoch will be dropped.",
                    val_steps_per_epoch,
                    gradient_accumulation_steps,
                    val_steps_per_epoch % gradient_accumulation_steps,
                )
            val_steps_per_epoch = val_steps_per_epoch // gradient_accumulation_steps

        logger.info(
            f"Adjusted steps per epoch for gradient accumulation steps "
            f"{gradient_accumulation_steps}: {steps_per_epoch}, "
            f"Validation steps per epoch: {val_steps_per_epoch}"
        )

    return steps_per_epoch, val_steps_per_epoch


# NOTE: For DeepSpeed backend, we store best loss, starting epoch and step
#       with checkpoint manager in client state
#       resume model state is most useful when restarting a 
#       job from an earlier checkpoint.
#       With resume_model_state only the checkpoint directory
#       and the checkpoint tag need be specified whereafter
#       any checkpoint with corresponding iter, epoch, best_loss
#       will be loaded from the checkpoint directory.
def resume_model_state(config: DictConfig, checkpoint_manager):
    if config.backend.upper() == "DEEPSPEED":
        _resume_dir = config.checkpoint.checkpoint_manager.resume_checkpointdir
        if _resume_dir is None or not Path(_resume_dir).is_dir():
            # survives python -O
            raise ValueError(
                f"Checkpoint directory does not exist: {_resume_dir}. "
                "Checkpoint directory must be populated with a valid "
                "checkpoint to resume training."
            )
        
        _ckpt_path, checkpoint_meta = checkpoint_manager.load()

        # lineage from checkpoint_meta.json (mirrors former DeepSpeed client_state)
        best_loss = checkpoint_meta["best_loss"]
        if best_loss is None:
            # best_loss is None ONLY for a legacy sidecar-less checkpoint
            # (default_metadata fallback); a real sidecar always persists the
            # mode-aware best (initial_best_metric sentinel or a recorded value).
            # Refuse rather than fabricate one -- a substituted sentinel silently
            # resets best-checkpoint tracking for the whole resumed run.
            # (raise, not fallback: survives python -O)
            raise ValueError(
                "Cannot resume: checkpoint has no best_loss lineage (legacy "
                "checkpoint saved before checkpoint_meta.json existed, or a "
                "synthesized default_metadata). Re-save this checkpoint with the "
                "current trainer to write its sidecar, or start a fresh run."
            )
        starting_epoch, starting_iter = checkpoint_meta["epoch"], checkpoint_meta["iter"]
        epochs_left = config.schedulers.epochs - starting_epoch

        if epochs_left <= 0:
            logger.error(
                f"No epochs left to train. Starting epoch {starting_epoch} "
                f"exceeds total epochs {config.schedulers.epochs}."
            )
        
        if config.checkpoint.checkpoint_manager.resume_checkpointdir != \
            config.checkpoint.checkpoint_manager.save_checkpointdir:
            logger.warning(
                f"Checkpoint resume directory {config.checkpoint.checkpoint_manager.resume_checkpointdir} "
                f"does not match new save checkpoint directory {config.checkpoint.checkpoint_manager.save_checkpointdir}. "
                "New checkpoints will NOT be saved to the previous checkpoint directory!"
            )
            Path(config.checkpoint.checkpoint_manager.save_checkpointdir).mkdir(exist_ok=True, parents=True)
        
        if not Path(config.loggers.logdir).exists():
            logger.warning(
                f"Log directory {config.loggers.logdir} does not exist. "
                f"Creating new log directory. New logs from starting epoch {starting_epoch} "
                f"will not contain any previous training run data!"
            )
            Path(config.loggers.logdir).mkdir(exist_ok=True, parents=True)

        return best_loss, starting_iter, starting_epoch, checkpoint_meta

    elif config.backend.upper() == "TORCHTITAN":
        _resume_dir = config.checkpoint.checkpoint_manager.resume_checkpointdir
        if _resume_dir is None or not Path(_resume_dir).is_dir():
            # survives python -O
            raise ValueError(
                f"Checkpoint directory does not exist: {_resume_dir}. "
                "Checkpoint directory must be populated with a valid "
                "checkpoint to resume training."
            )

        # DCP restores every registered Stateful IN PLACE (model, optimizer,
        # lr/wd schedulers, train_state=trainer); the return values below are
        # recovered from the freshly loaded train_state for the caller contract.
        loaded_step, checkpoint_meta = checkpoint_manager.load()
        if loaded_step is None:
            raise ValueError(
                f"No DCP checkpoint (step-*/.metadata) found in {_resume_dir}."
            )
        train_state_sd = checkpoint_manager.states["train_state"].state_dict()
        starting_iter = int(train_state_sd["iteration"])
        starting_epoch = int(train_state_sd["epoch"])
        best_loss = train_state_sd.get("best_metric", None)
        if best_loss is None:
            # same refuse-don't-fabricate policy as the DeepSpeed branch above
            raise ValueError(
                "Cannot resume: DCP train_state has no best_metric lineage. "
                "Re-save this checkpoint with the current trainer or start a "
                "fresh run."
            )

        if config.checkpoint.checkpoint_manager.resume_checkpointdir != \
            config.checkpoint.checkpoint_manager.save_checkpointdir:
            logger.warning(
                f"Checkpoint resume directory {config.checkpoint.checkpoint_manager.resume_checkpointdir} "
                f"does not match new save checkpoint directory {config.checkpoint.checkpoint_manager.save_checkpointdir}. "
                "New checkpoints will NOT be saved to the previous checkpoint directory!"
            )
            Path(config.checkpoint.checkpoint_manager.save_checkpointdir).mkdir(exist_ok=True, parents=True)

        if not Path(config.loggers.logdir).exists():
            logger.warning(
                f"Log directory {config.loggers.logdir} does not exist. "
                f"Creating new log directory. New logs from starting epoch {starting_epoch} "
                f"will not contain any previous training run data!"
            )
            Path(config.loggers.logdir).mkdir(exist_ok=True, parents=True)

        return best_loss, starting_iter, starting_epoch, checkpoint_meta

    else:
        raise ValueError(f"Unsupported backend: {config.backend}")


def initial_best_metric(config: DictConfig) -> float:
    """Mode-aware initial "best" for fresh runs.

    ``+inf`` is only a valid sentinel for ``val_mode: min``; a max-mode run
    seeded with ``+inf`` can never record an improvement (BestMetricSaver
    compares against it with ``operator.gt``).
    """
    from omegaconf import OmegaConf as _OC

    mode = str(_OC.select(config, "evaluation.val_mode") or "min").lower()
    return -np.inf if mode == "max" else np.inf


def _resume_dir_has_checkpoint(config: DictConfig) -> bool:
    """True when the configured resume dir already holds a checkpoint tag.

    A run may be launched with ``resume_checkpointdir`` pre-pointed at its own
    FUTURE checkpoints dir (restart-friendly submission scripts). Before the
    first checkpoint exists this must mean "fresh start", not a crash.
    """
    resume_dir = config.checkpoint.checkpoint_manager.resume_checkpointdir
    if not resume_dir:
        return False
    # .get: minimal configs (tests) may not carry a backend key
    if str(config.get("backend", "DEEPSPEED")).upper() == "TORCHTITAN":
        # DCP layout: <resume_dir>/step-<N>/.metadata
        return Path(resume_dir).is_dir() and any(Path(resume_dir).glob("step-*/.metadata"))
    from cell_observatory_platform.training.checkpoint import CheckpointManager

    tag = config.checkpoint.checkpoint_manager.get("checkpoint_tag", None) or "best_model"
    # the tag or a version it replaced (<tag>.step-<N>): the same test the manager
    # makes when it chooses between a resume and a pretrained start
    return bool(CheckpointManager.versions(resume_dir, tag))


_DURATION_RE = re.compile(
    r"^\s*(?:(?P<h>\d+(?:\.\d+)?)h)?\s*(?:(?P<m>\d+(?:\.\d+)?)m)?\s*(?:(?P<s>\d+(?:\.\d+)?)s)?\s*$",
    re.IGNORECASE,
)


def parse_duration(value: Union[int, float, str]) -> float:
    """Seconds from ``12600``, ``"12600"``, ``"3h30m"``, ``"45m"``, ``"90s"`` or ``"1:30:00"``."""
    if isinstance(value, bool):  # bool is an int subclass; never a duration
        raise TypeError(f"duration must be a number or string, got {value!r}")
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip()
        if ":" in text:  # [HH:]MM:SS
            parts = [float(p) for p in text.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError(f"Bad clock duration {value!r}; expected MM:SS or HH:MM:SS")
            seconds = sum(p * 60**i for i, p in enumerate(reversed(parts)))
        else:
            try:
                seconds = float(text)  # plain number as a string
            except ValueError:
                m = _DURATION_RE.match(text)
                if not m or not any(m.groupdict().values()):
                    raise ValueError(
                        f"Bad duration {value!r}; use seconds, 'XhYmZs', or 'HH:MM:SS'"
                    ) from None
                seconds = (
                    float(m["h"] or 0) * 3600 + float(m["m"] or 0) * 60 + float(m["s"] or 0)
                )
    if seconds <= 0:
        raise ValueError(f"duration must be > 0, got {value!r}")
    return seconds


TRAINING_DONE_MARKER = "TRAINING_DONE"


def write_training_done(config: DictConfig, iter: int, epoch: int) -> Optional[Path]:
    """Write ``<outdir>/TRAINING_DONE`` once the run's training budget is complete.

    Rank 0 only. The LSF job chain (cluster/chain_lib.sh) reads the marker to
    stop resubmitting; it must therefore only ever exist for a run that
    finished for real (the trainers call this from ``after_train``, which a
    crash or a kill never reaches). Never raises: a failed write must not turn
    a finished run into a failed one.
    """
    from cell_observatory_platform.utils.context import is_main_process  # lazy: avoids an import cycle

    outdir = config.paths.get("outdir", None) if "paths" in config else None
    if not outdir or not is_main_process():
        return None
    try:
        marker = Path(outdir) / TRAINING_DONE_MARKER
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(ujson.dumps({"iter": int(iter), "epoch": int(epoch), "time": time.time()}))
        tmp.replace(marker)  # atomic: the wrapper never sees a partial file
        logger.info(f"[Trainer] training complete; wrote {marker}")
        return marker
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Trainer] could not write {TRAINING_DONE_MARKER} in {outdir}: {e}")
        return None


def resume_run(trainer, config: DictConfig):
    Path(config.paths.outdir).mkdir(exist_ok=True, parents=True)
    resume_requested = bool(config.paths.resume_checkpointdir)
    if resume_requested and _resume_dir_has_checkpoint(config):
        best_loss, iter, epoch, checkpoint_meta = resume_model_state(
            config, checkpoint_manager=trainer.checkpoint_manager
        )
        trainer.event_recorder.resume(iter=iter, epoch=epoch)
        # Restore trainer/hook state (early-stop counters, best-metric lineage)
        # persisted in the metadata sidecar. Hooks are registered in
        # BaseTrainer.__init__, i.e. before resume -- assert so a future
        # reordering fails loudly instead of silently dropping hook state.
        trainer_state = (checkpoint_meta or {}).get("trainer_state")
        if trainer_state is not None:
            if not getattr(trainer, "_hooks", None):
                raise RuntimeError(
                    "trainer_state restore requires hooks to be registered "
                    "before resume_run() -- hook sub-state has no owners."
                )
            trainer.load_state_dict(trainer_state)

    else:
        if resume_requested:
            logger.info(
                f"[Trainer] resume dir {config.checkpoint.checkpoint_manager.resume_checkpointdir} "
                f"has no checkpoint tag yet — starting fresh."
            )
        epoch, iter, best_loss = 0, 0, initial_best_metric(config)

        # Enforce the promise the trainer comment makes ("directories should be
        # empty if not resuming"): a fresh run pointed at an outdir that already
        # holds the save tag would silently OVERWRITE it on the first save.
        _save_dir = Path(config.checkpoint.checkpoint_manager.save_checkpointdir)
        # .get: minimal configs (tests) may not carry a backend key
        if str(config.get("backend", "DEEPSPEED")).upper() == "TORCHTITAN":
            _has_existing = _save_dir.is_dir() and any(_save_dir.glob("step-*/.metadata"))
        else:
            from cell_observatory_platform.training.checkpoint import CheckpointManager

            _tag = config.checkpoint.checkpoint_manager.get("checkpoint_tag", None) or "best_model"
            _has_existing = bool(CheckpointManager.versions(_save_dir, _tag))
        if _has_existing:
            raise RuntimeError(
                f"save_checkpointdir {_save_dir} already holds a checkpoint "
                "but resume is not active -- a fresh run here would "
                "overwrite it on the first save. Point outdir elsewhere or set "
                "resume_checkpointdir."
            )

        Path(config.loggers.logdir).mkdir(exist_ok=True, parents=True)
        Path(config.checkpoint.checkpoint_manager.save_checkpointdir).mkdir(exist_ok=True, parents=True)

        logger.info(f"Output dir: {config.paths.outdir}")
        logger.info(f"Log dir: {config.loggers.logdir}")
        logger.info(f"Checkpoint save dir: {config.checkpoint.checkpoint_manager.save_checkpointdir}")

    return best_loss, iter, epoch


def summarize_model(
    model: nn.Module,
    batch_size: int,
    logdir: Path | str,
    inputs: Optional[tuple] = None,
    input_data: Optional[dict] = None,
):
    logdir = Path(logdir)

    model_logbook = {}
    model_stats = summary(
        model=model,
        input_size=inputs if input_data is None else None,
        input_data=input_data,
        depth=5,
        col_width=25,
        col_names=["kernel_size", "output_size", "num_params"],
        row_settings=["var_names"],
        verbose=0,
        mode='eval'
    )
    train_stats = summary(
        model=model,
        input_size=inputs if input_data is None else None,
        input_data=input_data,
        depth=5,
        col_width=25,
        col_names=["kernel_size", "output_size", "num_params"],
        row_settings=["var_names"],
        verbose=1,
        mode="train",
    )

    with (logdir / "model.log").open("w") as f:
        f.write(str(model_stats))

    model_logbook["training_batch_size"] = batch_size
    model_logbook["input_bytes"] = model_stats.total_input
    model_logbook["total_params"] = model_stats.total_params
    model_logbook["trainable_params"] = model_stats.trainable_params
    model_logbook["param_bytes"] = model_stats.total_param_bytes

    model_logbook["eval_macs"] = model_stats.total_mult_adds
    model_logbook["training_macs"] = train_stats.total_mult_adds

    model_logbook["forward_pass_bytes"] = model_stats.total_output_bytes
    model_logbook["forward_backward_pass_bytes"] = train_stats.total_output_bytes

    model_logbook["eval_model_bytes"] = model_logbook["param_bytes"] + model_logbook["forward_pass_bytes"]
    model_logbook["training_model_bytes"] = model_logbook["param_bytes"] + model_logbook["forward_backward_pass_bytes"]

    model_logbook["eval_bytes"] = model_logbook["input_bytes"] + model_logbook["eval_model_bytes"]
    model_logbook["training_bytes"] = model_logbook["input_bytes"] + model_logbook["training_model_bytes"]

    model_logbook["layers"] = {}
    for layer in train_stats.summary_list:
        if layer.is_leaf_layer:
            model_logbook["layers"][f"{layer.class_name}_{layer.var_name}"] = {
                "macs": layer.macs,
                "params": max(layer.num_params, 0),
                "param_bytes": layer.param_bytes,
                "forward_pass_bytes": layer.output_bytes,
                "forward_backward_pass_bytes": layer.output_bytes * 2,  # x2 for gradients
                "output_shape": layer.output_size,
            }

    with (logdir / "model_logbook.json").open("w") as f:
        ujson.dump(model_logbook, f, indent=4, sort_keys=False, ensure_ascii=False, escape_forward_slashes=False)


def _normalize_metric_value(value: Any) -> Optional[float]:
    """Reduce a metric ``value`` to a single Python float.

    Accepts Python numbers, NumPy scalars/arrays, scalar tensors, multi-element
    tensors (reduced by mean), and numeric sequences (reduced by mean). Returns
    ``None`` for empty containers or values we cannot normalize.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        if value.numel() == 1:
            return float(value.detach().float().item())
        return float(value.detach().float().mean().item())
    if isinstance(value, np.generic):
        return float(value.item())
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.size == 1:
            return float(value.reshape(-1)[0])
        return float(np.mean(value))
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return float(np.mean(np.asarray(value, dtype=float)))
    return None


def _resolve_phase_prefix(phase: Optional[str]) -> Optional[str]:
    if phase is None:
        return None
    if phase in PHASE_TO_PREFIX:
        return PHASE_TO_PREFIX[phase]
    logger.warning("Unknown metric phase '%s'; using it as-is for prefix.", phase)
    return phase


def log_data_sample_metrics(
    trainer,
    data_sample: Optional[Mapping[str, Any]],
    *,
    default_phase: Optional[str] = None,
    scope: Literal["step", "epoch"] = "step",
    default_units_by_category: Optional[Mapping[Optional[str], Optional[str]]] = None,
) -> None:
    """Forward records from ``data_sample["metainfo"]["metrics"]`` to the recorder.

    Each record is a ``DataSampleMetric`` dict. ``default_phase`` is injected
    when a record omits ``phase``. ``default_units_by_category`` overlays the
    module-level ``DEFAULT_UNITS_BY_CATEGORY`` (e.g. timing -> ``sec``).
    """
    if data_sample is None:
        return
    metainfo = data_sample.get("metainfo")
    if not metainfo:
        return
    metrics = metainfo.get("metrics")
    if not metrics:
        return

    units_map = dict(DEFAULT_UNITS_BY_CATEGORY)
    if default_units_by_category:
        units_map.update(default_units_by_category)

    recorder = trainer.event_recorder
    for record in metrics:
        if not isinstance(record, Mapping):
            logger.warning("Skipping metric record (not a mapping): %r", record)
            continue
        missing = [k for k in _REQUIRED_METRIC_FIELDS if k not in record]
        if missing:
            logger.warning("Skipping metric record missing fields %s: %r", missing, record)
            continue

        name = record["metric_name"]
        reduce_method = record["reduce_method"]
        if not isinstance(reduce_method, (list, tuple)) or len(reduce_method) == 0:
            logger.warning(
                "Skipping metric '%s': reduce_method must be a non-empty list, got %r",
                name, reduce_method,
            )
            continue

        category = record.get("category")
        phase = record.get("phase") or default_phase
        prefix = _resolve_phase_prefix(phase)

        value = _normalize_metric_value(record["value"])
        if value is None:
            logger.warning(
                "Skipping metric '%s': could not normalize value %r", name, record["value"],
            )
            continue

        units = record.get("units", units_map.get(category))

        recorder.put_scalar(
            name=name,
            value=value,
            scope=scope,
            reduce_method=list(reduce_method),
            category=category,
            prefix=prefix,
            units=units,
        )


def log_loss_dict(
    trainer,
    loss_dict: Optional[Mapping[str, Any]],
    *,
    phase: Optional[str] = None,
    scope: Literal["step", "epoch"] = "step",
    reduce_method: Optional[Sequence[str]] = None,
) -> None:
    """Log a model loss dict to the recorder under the ``loss`` category.

    Sample metrics now live in ``metainfo["metrics"]`` but model-side losses
    are still produced per step by the trainer loop, so they have their own
    entry point. The prediction-based test flow may pass ``None``; that's a
    no-op.

    ``loss_dict`` values may be detached (GPU) tensors — the training loop keeps
    losses on-device until this logging boundary to avoid a per-step D2H sync
    before backward. The ``.item()`` here is the single materialization point.

    ``reduce_method`` registers how the recorder pools this metric across
    steps/ranks at epoch reduction; ``None`` keeps the recorder default
    (``["median"]``). Validation-loss logging passes the evaluator-configured
    reduction so checkpoint selection uses the configured statistic.
    """
    if not loss_dict:
        return
    prefix = _resolve_phase_prefix(phase)
    kwargs = {}
    if reduce_method is not None:
        kwargs["reduce_method"] = list(reduce_method)
    trainer.event_recorder.put_scalars(
        scope=scope,
        prefix=prefix,
        category="loss",
        **kwargs,
        **_loss_dict_to_floats(loss_dict),
    )


def _loss_dict_to_floats(loss_dict) -> Dict[str, float]:
    """One D2H transfer for the whole dict: per-key ``.item()`` is ~50 sequential
    syncs per step for DETR-family loss dicts, and the first blocks on the
    optimizer step draining."""
    keys = [k for k, v in loss_dict.items() if torch.is_tensor(v)]
    out = {k: float(v) for k, v in loss_dict.items() if not torch.is_tensor(v)}
    if keys:
        try:
            stacked = torch.stack(
                [loss_dict[k].detach().reshape(()).float() for k in keys]
            ).cpu()                                   # ONE sync
            out.update({k: float(x) for k, x in zip(keys, stacked)})
        except RuntimeError:                          # mixed devices -- rare; fall back
            out.update({k: float(loss_dict[k].detach().item()) for k in keys})
    return out

def get_metric_full_name(
    name: str,
    scope: Literal["step", "epoch"],
    category: Optional[METRIC_CATEGORIES] = None,
    units: Optional[str] = None,
    prefix: Optional[str] = None,
) -> str:
    section = f"{scope}_{category}" if category else scope
    name = f"{name}_{units}" if units else name
    name = f"{prefix}/{name}" if prefix else name
    return f"{section}/{name}"

def get_input_data(inputs, device: Optional[torch.device] = 'cuda'):
    input_data = ({"data_tensor": torch.randn(*inputs, device=device), "metainfo": {}},)
    return input_data


def get_masked_input_data(model, inputs, device: Optional[torch.device] = 'cuda', mask_ratio: float = 0.75):
    n_patches = model.get_num_patches()
    context_len = int(n_patches * (1 - mask_ratio))
    context_idx = torch.arange(context_len, dtype=torch.long, device=device).unsqueeze(0)
    target_idx  = torch.arange(context_len, n_patches, dtype=torch.long, device=device).unsqueeze(0)

    # FIXME: mu_mask is at MU (mask unit) level, not patch level; shape should be (num_mus,) per sample,
    # where num_mus depends on mask_unit_size. We cannot compute it here without model-specific
    # config (mask_unit_size, q_stride, q_pool). A proper fix would add a per-model helper
    # (e.g. model.get_mu_metadata()) for models that use mu_mask; not all models use it.
    # See training/loops.py where we catch this exception and skip the model summary for models that use mu_mask.
    mu_mask = torch.zeros(0, dtype=torch.bool, device=device)
    mu_keep_idx = torch.arange(n_patches, dtype=torch.long, device=device).unsqueeze(0)
    tgt_tok_idx = torch.arange(n_patches, dtype=torch.long, device=device).unsqueeze(0)

    meta = {
        "masks": [torch.ones(n_patches, dtype=torch.long, device=device).unsqueeze(0)],
        "context_masks": [context_idx],
        "target_masks": [target_idx],
        "original_patch_indices": [torch.arange(n_patches, dtype=torch.long, device=device)],
        "patches_used": [torch.arange(n_patches, dtype=torch.long, device=device).unsqueeze(0).expand(inputs[0],-1)],
        "mu_mask": [mu_mask],
        "mu_keep_idx": [mu_keep_idx],
        "tgt_tok_idx": [tgt_tok_idx],
    }

    # summary() will unpack the input data but the fwd function in
    # JEPA and MAE models expects a dict hence we wrap the input data
    # in a tuple with a single dict element
    input_data = ({"data_tensor": torch.randn(*inputs, device=device), "metainfo": meta},)
    return input_data


def enable_optimizations(cfg: DictConfig):
    # torch backend optimization flags for training
    if cfg.optimizations.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if cfg.optimizations.cudnn_deterministic:
        torch.backends.cudnn.deterministic = True
    if cfg.optimizations.cudnn_enabled:
        torch.backends.cudnn.enabled = True
    if cfg.optimizations.cudnn_allow_tf32:
        torch.backends.cudnn.allow_tf32 = True
    if cfg.optimizations.deterministic:
        torch.use_deterministic_algorithms(mode=True)


# many of the below functions are based on:
# https://github.com/pytorch/torchtitan/main/torchtitan/models/llama3/infra/parallelize.py
def apply_activation_checkpointing(cfg: DictConfig, model: nn.Module):
    """Apply activation checkpointing to the model."""
    num_blocks = apply_ac_over_discovered_stacks(cfg.activation_checkpoint, model)
    logger.info(f"Applied activation checkpointing to {num_blocks} transformer blocks.")


# TODO: ensure set is exhaustive
# identify all the MM functions that we want to count
# for activation checkpointing
_MM_FUNCS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
    torch.ops.aten.matmul.default,
}
# for selective op activation checkpointing
_save_list = {
    *tuple(_MM_FUNCS),
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops._c10d_functional.reduce_scatter_tensor.default,
    # for low precision training, it's useful to always save
    # the result of max, since the absolute maximum is
    # used to compute the scaling factor for quantization.
    torch.ops.aten.max.default,
}


def _as_stack(
    path_str: str,
    parent,
    block_names: str
) -> Tuple[str, nn.ModuleList]:
    if not hasattr(parent, block_names):
        raise TypeError(
            f"Config path '{path_str}' resolved to {type(parent).__name__}, "
            f"which has no '.{block_names}' attribute. "
            f"Expected a *parent* module containing a '{block_names}' ModuleList."
        )
    stack = getattr(parent, block_names)
    if not isinstance(stack, nn.ModuleList):
        raise TypeError(
            f"Attribute '{block_names}' on '{path_str}' is "
            f"{type(stack).__name__}; expected nn.ModuleList."
        )
    return f"{path_str}.{block_names}", stack


def yield_transformer_stacks(
    cfg_module_blocks: Sequence[Tuple[str, Union[str, Sequence[str]]]],
    model: nn.Module,
):
    for module_fqn, block_names in cfg_module_blocks:
        submod = attrgetter(module_fqn)(model)
        # allow either a single block name or a list/tuple of block names per module
        if isinstance(block_names, str):
            block_names = [block_names]
        for bn in block_names:
            stack_fqn, stack = _as_stack(module_fqn, submod, block_names=bn)
            yield (stack_fqn, stack)
    return


def apply_ac_over_discovered_stacks(cfg, model: nn.Module):
    cfg_modules = cfg.get("modules", None)
    cfg_module_blocks: List[Tuple[str, Union[str, Sequence[str]]]] = []
    for entry in cfg_modules:
        if isinstance(entry, str) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError(
                "Activation checkpointing 'modules' entries must be "
                "(module_fqn, block_names_or_list)."
            )
        cfg_module_blocks.append((entry[0], entry[1]))

    wrapped = 0
    for stack_fqn, stack in yield_transformer_stacks(cfg_module_blocks, model):
        for i, block in enumerate(stack):
            wrapped_block = _apply_ac_to_module(
                module=block,
                act_ckpt_mode=cfg.mode,
                selective_ac_option=cfg.selective_ac_option,
                per_op_sac_force_recompute_mm_shapes_by_fqns=\
                    cfg.per_op_sac_force_recompute_mm_shapes_by_fqns,
                base_fqn=f"{stack_fqn}.{i}",
                mm_recompute_frac=cfg.mm_recompute_frac,
            )
            stack[i] = wrapped_block
            wrapped += 1
    return wrapped


# args info from: https://github.com/pytorch/pytorch/aten/src/ATen/native/native_functions.yaml
def _rhs_shape_for(func, args):
    # return the (K, N) rhs shape
    if func == torch.ops.aten.mm.default:
        # func: mm(Tensor self, Tensor mat2) -> Tensor
        return tuple(args[1].shape)
    if func == torch.ops.aten.addmm.default:
        # func: addmm.out(Tensor self, Tensor mat1, Tensor mat2, *, ...)
        # addmm(input, mat1[M,K], mat2[K,N], beta, alpha)
        return tuple(args[2].shape)
    if func in (torch.ops.aten.matmul.default, torch.ops.aten.bmm.default):
        # matmul: func: matmul(Tensor self, Tensor other) -> Tensor
        # bmm: func: bmm(Tensor self, Tensor mat2) -> Tensor
        # (..., M, K) @ (..., K, N)
        return tuple(args[1].shape[-2:])
    return None


def _apply_ac_to_module(
    module: nn.Module,
    act_ckpt_mode: str,
    base_fqn: Optional[str] = None,
    selective_ac_option: Optional[Union[str, int]] = None,
    per_op_sac_force_recompute_mm_shapes_by_fqns: Optional[List[str]] = None,
    mm_recompute_frac: Optional[int] = 2,
):
    valid_ac_modes = ("full", "selective")
    if act_ckpt_mode not in valid_ac_modes:
        raise ValueError(
            f"Invalid AC mode: {act_ckpt_mode}. Valid modes: {valid_ac_modes}"
        )

    if act_ckpt_mode == "full":
        # Dropout, stochastic depth and sampled residual branches must replay
        # the same random choices during backward recomputation.
        return ptd_checkpoint_wrapper(module, preserve_rng_state=True)

    assert act_ckpt_mode == "selective", f"{act_ckpt_mode}"

    use_op_sac = selective_ac_option == "op"
    use_layer_sac = isinstance(selective_ac_option, (str, int)) \
        and str(selective_ac_option).isdigit()
    if not use_op_sac and not use_layer_sac:
        raise ValueError(
            f"Invalid selective AC option: {selective_ac_option}. "
            f"Valid options: 'op' or a positive int representing layer frequency"
        )

    if use_op_sac:
        from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

        mm_recompute_shapes, per_op_act_ckpt_fqns = set(), []
        # True if len(per_op_sac_force_recompute_mm_shapes_by_fqns) > 0 or
        # per_op_sac_force_recompute_mm_shapes_by_fqns is not None
        if per_op_sac_force_recompute_mm_shapes_by_fqns:
            for module_fqn, submod in module.named_modules():
                fqn = module_fqn
                if base_fqn is not None:
                    fqn = f"{base_fqn}.{module_fqn}"

                if not any(
                    filter_fqn in fqn
                    for filter_fqn in per_op_sac_force_recompute_mm_shapes_by_fqns
                ):
                    continue

                if not isinstance(submod, nn.Linear):
                    raise ValueError(
                        "per_op_sac_force_recompute_mm_shapes_by_fqns expected to match "
                        f"a nn.Linear, but got: {submod}"
                    )

                # use rhs shapes to identify the mm ops to recompute
                out_f, in_f = submod.weight.shape
                mm_recompute_shapes.add((in_f, out_f))

                logger.info(
                    f"Selective op AC force recompute mm shape for {fqn}: "
                    f"{(in_f, out_f)}"
                )

                per_op_act_ckpt_fqns.append(fqn)

            logger.info(
                f"Activation checkpointing summary:     \n"
                f"Selective op AC mode: {act_ckpt_mode} \n"
                f"Selective op AC option: {selective_ac_option} \n"
                f"Selective op AC force recompute functions: {per_op_act_ckpt_fqns} \n"
                f"Selective op AC force recomputing mms with rhs shapes {mm_recompute_shapes}"
            )

        assert mm_recompute_frac is not None and mm_recompute_frac > 0, \
            f"mm_recompute_frac must be a positive integer, got: {mm_recompute_frac}"

        def _get_custom_policy(meta, mm_recompute_frac, mm_recompute_shapes):
            def _custom_policy(ctx, func, *args, **kwargs):
                mode = "recompute" if ctx.is_recompute else "forward"
                mm_count_key = f"{mode}_mm_count"

                is_mm = func in _MM_FUNCS
                if is_mm:
                    rhs = _rhs_shape_for(func, args)
                    # force-recompute if rhs matches a targeted Linear
                    if rhs is not None and rhs in mm_recompute_shapes:
                        # PREFER_XXX may be overridden
                        # but MUST_XXX is always respected
                        return CheckpointPolicy.PREFER_RECOMPUTE
                    meta[mm_count_key] += 1

                # saves output of all compute ops, except every mm_recompute_frac mm
                to_save = func in _save_list and not (
                    is_mm and meta[mm_count_key] % mm_recompute_frac == 0
                )
                return (
                    CheckpointPolicy.MUST_SAVE
                    if to_save
                    else CheckpointPolicy.PREFER_RECOMPUTE
                )

            return _custom_policy

        def selective_checkpointing_context_fn():
            meta = defaultdict(int)
            return create_selective_checkpoint_contexts(_get_custom_policy(meta,
                                                                           mm_recompute_frac,
                                                                           mm_recompute_shapes))

        # selective checkpointing of mm ops as well every mm_recompute_frac-th
        # mm op in the module
        return ptd_checkpoint_wrapper(
            module,
            context_fn=selective_checkpointing_context_fn,
            preserve_rng_state=True,
        )

    elif use_layer_sac:
        # checkpoint every `selective_ac_option` of the modules passed to this function
        ac_freq = int(selective_ac_option)
        ptd_checkpoint_wrapper.__dict__.setdefault("_count", 0)
        ptd_checkpoint_wrapper._count += 1
        if not ac_freq or ptd_checkpoint_wrapper._count % ac_freq == 0:
            return ptd_checkpoint_wrapper(module, preserve_rng_state=True)
        else:
            return module
        
    else:
        raise ValueError(
            f"Invalid selective AC option: {selective_ac_option}. "
            f"Valid options: 'op' or a positive int representing layer frequency"
        )


def apply_compile(cfg: DictConfig, model: nn.Module):
    cfg_compile = cfg.torch_compile
    if cfg_compile.range == "full":
        logger.info("Applying torch.compile to the whole model.")
        model = torch.compile(
            model,
            dynamic=cfg_compile.dynamic,
            mode=cfg_compile.mode,
            # DS causes graph breaks -> keep False there; the torch-native
            # backend can opt into fullgraph via config.
            fullgraph=cfg_compile.get("fullgraph", False),
        )
        # mark whole-model compilation so printer can tag the root
        setattr(model, "_is_compiled", True)
        setattr(model, "_compiled_fqns", set(["<whole_model>"]))
    elif cfg_compile.range == "block_based":
        num_blocks_compiled = _apply_compile_over_discovered_stacks(cfg_compile, model)
        logger.info(f"Applied torch.compile to {num_blocks_compiled} transformer blocks.")
    else:
        raise ValueError(
            f"Invalid torch compile mode: {cfg_compile.mode}. "
            "Valid modes: 'full' or 'block_based'"
        )

    return model


def _apply_compile_over_discovered_stacks(cfg, model: nn.Module):
    """
    Apply torch.compile to each Transformer block, and record which blocks were compiled
    so the tree printer can show [TC].
    """
    cfg_modules = cfg.get("modules")

    num_blocks_compiled = 0
    compiled_fqns = set()

    if cfg_modules is None:
        raise ValueError(
            "torch_compile config must specify "
            "'modules' (list[(module, block_names)])."
        )

    cfg_module_blocks: List[Tuple[str, Union[str, Sequence[str]]]] = []
    for entry in cfg_modules:
            if isinstance(entry, str) or not isinstance(entry, Sequence) or len(entry) != 2:
                raise ValueError(
                    "torch_compile 'modules' entries must be "
                    "(module_fqn, block_names_or_list)."
                )
            cfg_module_blocks.append((entry[0], entry[1]))

    # In-place compile (nn.Module.compile) keeps parameter FQNs canonical (no
    # `_orig_mod.` segment) — required for DCP checkpoints on the torch-native
    # path; the default wrapper mode is kept for DeepSpeed-path compatibility
    # (its checkpoint filter already strips `_orig_mod`).
    inplace = getattr(cfg, "inplace", False)

    for stack_fqn, stack in yield_transformer_stacks(cfg_module_blocks, model):
        for i, block in enumerate(stack):
            compile_kwargs = dict(
                fullgraph=getattr(cfg, "blockbased_fullgraph", False),
                dynamic=getattr(cfg, "dynamic", None),
                mode=getattr(cfg, "mode", None),
                backend=getattr(cfg, "backend", None) or "inductor",
            )
            if inplace:
                block.compile(**compile_kwargs)
                compiled = block
            else:
                compiled = torch.compile(block, **compile_kwargs)
                stack[i] = compiled
            # mark and re-register
            setattr(compiled, "_is_compiled", True)  # helpful heuristic for printer
            compiled_fqns.add(f"{stack_fqn}.{i}")
            num_blocks_compiled += 1

    # stash a summary for the printer
    setattr(model, "_compiled_fqns", compiled_fqns)
    return num_blocks_compiled


def get_model_optimizations_node(
    cfg: Optional[DictConfig],
    models_path: str = "optimizations.models",
    leaf_keys: Iterable[str] = ("activation_checkpoint", "torch_compile"),
    max_depth: int = 42,
):
    """
    Return the DictConfig node that contains model-specific optimization settings,
    even if cfg.optimizations.models is nested through multiple single-key dict layers.

    It will:
      1) Resolve cfg.<models_path>
      2) If that node already contains any of `leaf_keys`, return it (legacy layout).
      3) Otherwise, repeatedly "peel" one level deeper IF the node has exactly one
         non-internal key, until it finds a node containing any of `leaf_keys`.
      4) Raise if it encounters ambiguity (0 or >1 keys) before reaching a leaf.
    """
    if cfg is None:
        return None

    # Walk down dotted path to cfg.optimizations.models
    node = cfg
    for part in models_path.split("."):
        if node is None or not hasattr(node, "get"):
            return None
        node = node.get(part, None)
        if node is None:
            return None

    def has_leaf(n: DictConfig) -> bool:
        return any(n.get(k, None) is not None for k in leaf_keys)

    # If already at leaf (legacy), return immediately
    if has_leaf(node):
        return node

    # Otherwise peel through single-key dict layers
    cur = node
    for _ in range(max_depth):
        if cur is None or not hasattr(cur, "keys"):
            return None

        if has_leaf(cur):
            return cur

        keys = [k for k in cur.keys() if not str(k).startswith("_")]
        if len(keys) != 1:
            raise ValueError(
                f"Expected exactly one key while peeling cfg.{models_path}, "
                f"but got keys={keys}. (Reached node={cur})"
            )
        cur = cur[keys[0]]

    raise ValueError(
        f"Exceeded max_depth={max_depth} while peeling cfg.{models_path}. "
        f"Likely a cycle or unexpected structure."
    )


# helpers for printing model structure with
# activation checkpointing to ensure correctness
def unwrap_checkpoint(m):
    if isinstance(m, CheckpointWrapper):
        inner = getattr(m, "_checkpoint_wrapped_module", None)
        if inner is None:
            inner = getattr(m, "module", None)
        return True, m, inner
    return False, None, m


def print_model_tree_with_opt(model, max_depth=99, treat_wrappers_as_leaves=False):
    compiled_fqns = getattr(model, "_compiled_fqns", set())

    def is_compiled(mod, fqn):
        return getattr(mod, "_is_compiled", False) or (fqn in compiled_fqns)

    def walk(mod, prefix="", fqn="", depth=0):
        is_ckpt, wrap, inner = unwrap_checkpoint(mod)
        label = mod.__class__.__name__
        tags = []

        if is_ckpt:
            inner_name = inner.__class__.__name__ if inner is not None else "?"
            label = f"{label} -> {inner_name}"
            tags.append("AC")
        if is_compiled(mod, fqn):
            tags.append("TC")

        tag_str = ("  [" + ",".join(tags) + "]") if tags else ""
        print(prefix + label + tag_str)

        if depth >= max_depth:
            return
        if is_ckpt and treat_wrappers_as_leaves:
            return

        children = list(mod.named_children())
        for i, (name, child) in enumerate(children):
            last = i == (len(children) - 1)
            branch = "└─ " if last else "├─ "
            indent = "   " if last else "│  "
            child_fqn = f"{fqn}.{name}" if fqn else name
            print(prefix + branch + f"{name}: ", end="")
            walk(child, prefix + indent, child_fqn, depth + 1)

    walk(model)


# from: https://github.com/rwightman/timm/timm/models/_manipulate.py
def named_apply(
        fn: Callable,
        module: nn.Module, name='',
        depth_first: bool = True,
        include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = '.'.join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def get_data_dim(layout_order: str) -> int:
    if layout_order == "TZYXC":
        return 4
    elif layout_order == "ZYXC":
        return 3
    elif layout_order == "YXC":
        return 2
    elif layout_order == "TYXC":
        return 3
    else:
        raise ValueError(f"Unknown dataset layout order: {layout_order}")


def get_patch_sizes(input_format: str, patch_shape: List[int]):
    if input_format == "TZYXC":
        # temporal, axial, lateral
        return (patch_shape[0], patch_shape[1], patch_shape[2])
    
    elif input_format == "TYXC":
        # temporal, lateral
        return (patch_shape[0], None, patch_shape[1])
    
    elif input_format == "ZYXC":
        # axial, lateral
        return (None, patch_shape[0], patch_shape[1])

    elif input_format == "YXC":
        # lateral only
        return (None, None, patch_shape[0])

    elif input_format == "XC":
        # lateral only (1D)
        return (None, None, patch_shape[0])

    else:
        raise ValueError(f"Unknown dataset layout order: {input_format}")


def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def get_image_sizes(
    input_format: str,
    input_shape: Tuple[int, ...],
    batch_size: int,
    metadata: Dict[str, Any],
    device: Optional[torch.device] = None,
):
    """
    Get image sizes and a 3D padding mask for each sample in the batch.

    Args:
        input_format (str): Input format string (e.g. "TZYXC", "ZYXC").
        input_shape (tuple): Shape of the input (no batch), matching input_format.
        batch_size (int): Number of samples in the batch.
        metadata (dict): Batch metadata; each key maps to a 1D array of
                         length `batch_size` (e.g. "y_size", "x_size", ...).
        device (torch.device, optional): Device on which to allocate the padding
                         mask. If None, uses CPU.

    Returns:
        image_sizes:        list[tuple], per-sample "current" sizes
        orig_image_sizes:   list[tuple], per-sample original sizes (or image_sizes)
        image_sizes_padded: list[tuple], per-sample sizes including any padding
        padding_mask:       torch.BoolTensor of shape [B, Z, Y, X] or [B, Y, X]
                            True = padded voxel, False = valid voxel.
        (order matches the actual return statement -- orig before padded)
    """
    if input_format == "TZYXC":
        ax_names = ("time", "z", "y", "x")
    elif input_format == "ZYXC":
        ax_names = ("z", "y", "x")
    elif input_format == "TCZYX":
        ax_names = ("time", "channel", "z", "y", "x")
    elif input_format == "CZYX":
        ax_names = ("channel", "z", "y", "x")
    else:
        raise ValueError(f"Unsupported input_format: {input_format}")

    spatiotemporal_axes = [ax for ax in ("T", "Z", "Y", "X") if ax in input_format]

    # map axis -> full size from input_shape
    axis_to_size = dict(zip(input_format, input_shape))
    full_sizes = {ax: int(axis_to_size[ax]) for ax in spatiotemporal_axes}

    # spatial mask shape
    spatiotemporal_shape = tuple(full_sizes[ax] for ax in spatiotemporal_axes)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_sizes: List[Tuple[int, ...]] = []
    for i in range(batch_size):
        spatiotemporal_dims = [int(metadata[f"{ax}_size"][i]) for ax in ax_names]
        image_sizes.append(tuple(spatiotemporal_dims))

    image_sizes_padded: List[Tuple[int, ...]] = [spatiotemporal_shape] * batch_size

    # orig_image_sizes is the authoritative "restore to this shape" target used
    # by inference post-processing (resize predictions back up) and by eval
    # (compute metrics at original resolution). It MUST be the true per-tile
    # size from the DB (z/y/x_size), NOT the padded buffer shape -- otherwise a
    # restored mask would be upsized to the global-max buffer instead of the
    # actual source tile. Prefer explicit orig_* columns when present; otherwise
    # fall back to the true per-tile image_sizes (decoded above), never the
    # padded buffer.
    if all(f"orig_{ax}_size" in metadata for ax in ax_names):
        orig_image_sizes: List[Tuple[int, ...]] = []
        for i in range(batch_size):
            spatiotemporal_dims = [int(metadata[f"orig_{ax}_size"][i]) for ax in ax_names]
            orig_image_sizes.append(tuple(spatiotemporal_dims))
    else:
        orig_image_sizes = list(image_sizes)

    padding_mask = torch.zeros(
        (batch_size, *spatiotemporal_shape),
        dtype=torch.bool,
        device=device,
    )

    # metadata keys for sizes: z_size, y_size, x_size
    size_keys = {ax: f"{ax.lower()}_size" for ax in ax_names}
    
    # Map lowercase ax_names to uppercase axis names for consistency
    ax_to_upper = {"time": "T", "z": "Z", "y": "Y", "x": "X", "channel": "C"}

    for b in range(batch_size):
        # actual sizes along each spatial axis (default: full size if missing)
        actual = {}
        for ax in ax_names:
            key = size_keys[ax]
            ax_upper = ax_to_upper[ax]
            if key in metadata:
                actual[ax_upper] = int(metadata[key][b])
            else:
                actual[ax_upper] = full_sizes[ax_upper]

        # Mark padded voxels as True
        # We want: padded if index >= actual[ax] along ANY spatial axis.
        if spatiotemporal_axes == ["Z", "Y", "X"]:
            Z_full, Y_full, X_full = full_sizes["Z"], full_sizes["Y"], full_sizes["X"]
            z_lim, y_lim, x_lim = actual["Z"], actual["Y"], actual["X"]

            if z_lim < Z_full:
                padding_mask[b, z_lim:, :, :] = True
            if y_lim < Y_full:
                padding_mask[b, :, y_lim:, :] = True
            if x_lim < X_full:
                padding_mask[b, :, :, x_lim:] = True

        elif spatiotemporal_axes == ["T", "Z", "Y", "X"]:
            T_full, Z_full, Y_full, X_full = full_sizes["T"], full_sizes["Z"], full_sizes["Y"], full_sizes["X"]
            t_lim, z_lim, y_lim, x_lim = actual["T"], actual["Z"], actual["Y"], actual["X"]

            if t_lim < T_full:
                padding_mask[b, t_lim:, :, :, :] = True
            if z_lim < Z_full:
                padding_mask[b, :, z_lim:, :, :] = True
            if y_lim < Y_full:
                padding_mask[b, :, :, y_lim:, :] = True
            if x_lim < X_full:
                padding_mask[b, :, :, :, x_lim:] = True

        else:
            raise ValueError(f"Unsupported spatiotemporal_axes combination: {spatiotemporal_axes}")

    return image_sizes, orig_image_sizes, image_sizes_padded, padding_mask


def set_global_seed(seed: int):
    # Python built-in RNG
    random.seed(seed)
    # Numpy RNG
    np.random.seed(seed)
    # Torch CPU RNG
    torch.manual_seed(seed)
    # Torch CUDA RNG (all devices)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def aggregate_microbatch_losses(
    loss_dicts: Sequence[dict],
    gradient_accumulation_steps: int
) -> dict:
    """
    Aggregate scalar losses across microbatches.
    - Sums scalar entries (tensors or floats/ints) across all loss_dicts
    - Averages by gradient_accumulation_steps
    - Returns a new dict with detached CPU tensors
    - Ensures 'step_loss' exists and is a tensor
    """
    agg: dict[str, torch.Tensor] = {}
    denom = float(gradient_accumulation_steps)

    for d in loss_dicts:
        for k, v in d.items():
            if torch.is_tensor(v):
                if v.numel() != 1:
                    continue
                val = v.detach().float().cpu()
            elif isinstance(v, (float, int)):
                val = torch.tensor(float(v))
            else:
                continue

            if k in agg:
                agg[k] = agg[k] + val
            else:
                agg[k] = val

    # Average over microbatches
    for k in agg:
        agg[k] = agg[k] / denom

    if "step_loss" not in agg:
        raise KeyError(
            "Expected 'step_loss' in loss_dicts when aggregating microbatch losses."
        )

    if not torch.is_tensor(agg["step_loss"]):
        agg["step_loss"] = torch.as_tensor(agg["step_loss"])

    return agg


def configure_torch_comm_env(comm_config):
    def _warn_overwrite_env(env, val):
        if env in os.environ:
            logger.warning(
                f"ENV[{env}] = {os.environ[env]} will be overridden to {val} based on job config."
            )
        os.environ[env] = val

    TRACE_BUFFER_SIZE = "TORCH_FR_BUFFER_SIZE"
    TRACE_FILE = "TORCH_FR_DUMP_TEMP_FILE"
    DUMP_ON_TIMEOUT = "TORCH_NCCL_DUMP_ON_TIMEOUT"
    ASYNC_ERROR_HANDLING = "TORCH_NCCL_ASYNC_ERROR_HANDLING"
    SKIP_CLEANUP = "3"

    # FlightRecorder is incompatible with =1 mode where watchdog aborts work, must use =3 (skipcleanup)
    # to get flight recorder dumps. See https://github.com/pytorch/pytorch/issues/121055
    # This could be done only when flight recorder is enabled, but its nice 
    # to be consistent to avoid subtle behavior differences
    _warn_overwrite_env(ASYNC_ERROR_HANDLING, SKIP_CLEANUP)

    # enable torch nccl flight recorder in the mode that would dump files if timeout is detected
    _warn_overwrite_env(TRACE_BUFFER_SIZE, str(comm_config.trace_buf_size))
    if comm_config.trace_buf_size > 0:
        # dump on timeout by default if trace buffer is enabled
        _warn_overwrite_env(DUMP_ON_TIMEOUT, "1")
        dump_dir = os.path.join(comm_config.dump_base_folder, comm_config.save_traces_folder)
        prefix = comm_config.save_traces_file_prefix
        os.makedirs(dump_dir, exist_ok=True)
        _warn_overwrite_env(TRACE_FILE, f"{dump_dir}/{prefix}")


def get_nparams_and_flops(
    model: nn.Module,
    data_sample: dict,
    seq_len: int,
) -> dict:
    """
    Convenience helper to get parameter counts and MACs/FLOPs
    for the given model + example batch, using torchinfo.summary.
    """

    if isinstance(data_sample, dict):
        input_data = (data_sample,)
    elif isinstance(data_sample, (list, tuple)):
        input_data = data_sample
    else:
        input_data = (data_sample,)

    eval_stats = summary(
        model=model,
        input_data=input_data,
        depth=3,
        col_width=25,
        col_names=["num_params", "mult_adds"],
        row_settings=["var_names"],
        verbose=0,
        mode="eval",
    )

    train_stats = summary(
        model=model,
        input_data=input_data,
        depth=3,
        col_width=25,
        col_names=["num_params", "mult_adds"],
        row_settings=["var_names"],
        verbose=0,
        mode="train",
    )

    total_params = int(eval_stats.total_params)
    trainable_params = int(eval_stats.trainable_params)

    eval_macs = int(eval_stats.total_mult_adds or 0)
    training_macs = int(train_stats.total_mult_adds or 0)

    # FLOPs ≈ 2 * MACs (mult + add)
    eval_flops = 2 * eval_macs
    training_flops = 2 * training_macs

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "eval_macs": eval_macs,
        "training_macs": training_macs,
        "eval_flops": eval_flops,
        "training_flops": training_flops,
        "training_flops_per_token": training_flops // seq_len
    }


def get_dense_model_nparams_and_flops(
    num_layers: int,
    num_heads: int,
    head_dims: int,
    model: nn.Module,
    seq_len: int,
) -> tuple[int, float]:
    """
    Args:
        num_layers: The number of layers in the model.
        num_heads: The number of attention heads in the model.
        model: nn.Module representing the model.
        head_dims: The sum of qk and v head dimensions.
        seq_len: The sequence length in training configs.

    Returns:
        Tuple of (nparams, num_flops_per_token):
            nparams: Total number of model parameters.
            num_flops_per_token: Estimated number of floating point operations per token.
    """
    nparams = sum(p.numel() for p in model.parameters())
    nparams_embedding = sum(
        sum(p.numel() for p in m.parameters())
        for m in model.children()
        if isinstance(m, nn.Embedding)
    )

    # Reasoning behind the factor of 6 for the self-attention part of the formula:
    # 1. each self-attention has 2 matmul (attention scores and value aggregation,
    #    combined in head_dims, counted as 1) in the forward and 4 (counted as 2)
    #    in the backward                                                      (3)
    # 2. the flash attention does 1 more matmul recomputation in the backward
    #    but recomputation should not be counted in calculating MFU           (+0)
    # 3. each matmul performs 1 multiplication and 1 addition                 (*2)
    # 4. we follow the convention and do not account for sparsity in causal attention
    num_flops_per_token = (
        6 * (nparams - nparams_embedding)
        + 6 * num_layers * num_heads * head_dims * seq_len
    )

    return nparams, num_flops_per_token


HASH_COLS = ["roi_id", "tile_name", "z_start", "y_start", "x_start", "time_start"]


def df_signature_polars(df_pd) -> int:
    df_pl = pl.from_pandas(df_pd[HASH_COLS])
    # UInt64 per row
    row_hashes = df_pl.hash_rows(seed=0)
    # Reduce to one scalar
    h = row_hashes.to_numpy()
    sig_u64 = np.bitwise_xor.reduce(h)
    # convert to a signed int64
    return int(sig_u64.view(np.int64))


def named_replace(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        module = fn(module=module, name=name)
    for child_name_o, child_module in list(module.named_children()):
        child_name = ".".join((name, child_name_o)) if name else child_name_o
        new_child = named_replace(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )
        setattr(module, child_name_o, new_child)

    if depth_first and include_root:
        module = fn(module=module, name=name)
    return module

# --------------------------------------------------------------------------- #
# PARKED (planned return; do NOT delete): cross-rank db-hash check
# --------------------------------------------------------------------------- #
# def assert_same_db_hash_across_ranks(local_hash: int, group=None):
#     if group is None:
#         group = dist.group.WORLD
#     hash_tensor = torch.tensor([local_hash], dtype=torch.int64, device="cuda")
#     dist.all_reduce(hash_tensor, op=dist.ReduceOp.BXOR, group=group)
#     if hash_tensor.item() != 0:
#         raise RuntimeError(
#             f"[RANK {dist.get_rank()}] Database hash mismatch across ranks "
#             f"(xor != 0) - shards / filters not identical!"
#         )
