"""
Canonical checkpoint sidecar metadata (checkpoint_meta.json) + model_name_slug for inference.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

CHECKPOINT_META_FILENAME = "checkpoint_meta.json"
SCHEMA_VERSION = "1"


def slugify(s: str, max_len: int = 64) -> str:
    if not s:
        return "unknown"
    s = s.lower()
    s = re.sub(r"[/\\:.]+", "-", s)
    s = re.sub(r"[^a-z0-9_-]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    if not s:
        s = "unknown"
    return s[:max_len].rstrip("-")


def build_run_tag(wandb_run_id: Optional[str], saved_at_iso: str) -> str:
    if wandb_run_id:
        return f"run_{slugify(wandb_run_id, max_len=32)}"
    return f"run_{slugify(saved_at_iso, max_len=48)}"


def build_model_name_slug(model_class_name: str, run_tag: str, epoch: int, iter_: int) -> str:
    return f"{slugify(model_class_name)}__{run_tag}__e{int(epoch)}_i{int(iter_)}"


def unwrap_model_for_class_name(model: torch.nn.Module) -> str:
    """Resolve real nn.Module class (DeepSpeed wraps .module; torch.compile uses _orig_mod)."""
    m: torch.nn.Module = model
    m = getattr(m, "module", m)
    m = getattr(m, "_orig_mod", m)
    return m.__class__.__name__


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    return str(obj)


def _hydra_config_dict(cfg: Union[DictConfig, Mapping[str, Any]]) -> Dict[str, Any]:
    if isinstance(cfg, DictConfig):
        raw = OmegaConf.to_container(cfg, resolve=True)
    else:
        raw = dict(cfg)
    return _sanitize_for_json(raw)


def hydra_config_hash(hydra_config: Dict[str, Any]) -> str:
    canonical = json.dumps(hydra_config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_metadata(
    model: torch.nn.Module,
    cfg: Union[DictConfig, Mapping[str, Any]],
    epoch: Optional[int],
    iter_: Optional[int],
    best_loss: Optional[float],
    wandb_run_id: Optional[str] = None,
    wandb_entity: Optional[str] = None,
    trainer_state: Optional[Dict[str, Any]] = None,
    channel_vocab: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    saved_at = datetime.now(timezone.utc).isoformat()
    model_class_name = unwrap_model_for_class_name(model)
    run_tag = build_run_tag(wandb_run_id, saved_at)
    model_name_slug = build_model_name_slug(model_class_name, run_tag, epoch or 0, iter_ or 0)

    hydra_config = _hydra_config_dict(cfg)
    hsh = hydra_config_hash(hydra_config)
    # Frozen channel-token vocab (data/channel_vocab.py): surfaced at top level so
    # a warm start can read it without walking hydra_config. The resolver injects
    # it into the LIVE config at dataloader construction, after the pristine
    # copy `cfg` was taken, so callers pass it explicitly; the config lookup is
    # the fallback for a config that pinned it.
    if channel_vocab is None:
        try:
            channel_vocab = hydra_config["datasets"]["preprocessor"]["channel_vocab"]
        except (KeyError, TypeError):
            channel_vocab = None
    if channel_vocab is not None:
        channel_vocab = _sanitize_for_json(
            OmegaConf.to_container(channel_vocab, resolve=True)
            if isinstance(channel_vocab, DictConfig) else dict(channel_vocab)
        )

    experiment_name = ""
    wandb_project = ""
    if isinstance(cfg, DictConfig):
        experiment_name = str(OmegaConf.select(cfg, "experiment_name") or "")
        wandb_project = str(OmegaConf.select(cfg, "wandb_project") or "")
    else:
        experiment_name = str(cfg.get("experiment_name", "") or "")
        wandb_project = str(cfg.get("wandb_project", "") or "")

    return {
        "schema_version": SCHEMA_VERSION,
        "saved_at": saved_at,
        "model_class_name": model_class_name,
        "model_name_slug": model_name_slug,
        "experiment_name": experiment_name,
        "wandb_project": wandb_project,
        "wandb_entity": wandb_entity,
        "wandb_run_id": wandb_run_id,
        "epoch": epoch,
        "iter": iter_,
        "best_loss": best_loss,
        "hydra_config": hydra_config,
        "hydra_config_hash": hsh,
        "channel_vocab": channel_vocab,
        # JSON-serializable BaseTrainer.state_dict() (includes hook sub-state:
        # early-stop counters, best-metric lineage); None for legacy sidecars.
        "trainer_state": trainer_state,
    }


def write_metadata_json(path: Union[str, Path], metadata: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = json.dumps(metadata, indent=2, default=str)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())  # part of a checkpoint: on disk before it is renamed into place
    os.replace(tmp, path)


def default_metadata(reason: str = "") -> Dict[str, Any]:
    """Synthesized fallback metadata for legacy checkpoints with no sidecar.

    Every schema key is present with a safe default so downstream consumers
    (``best_loss`` / ``epoch`` / ``iter`` / ``model_name_slug`` / ...) keep
    working. ``best_loss`` is ``+inf`` so a ``BestCheckpointer`` treats the first
    post-resume loss as an improvement rather than inheriting a bogus best.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "saved_at": None,
        "model_class_name": "unknown",
        "model_name_slug": "legacy__unknown",
        "experiment_name": "",
        "wandb_project": "",
        "wandb_entity": None,
        "wandb_run_id": None,
        "epoch": 0,
        "iter": 0,
        # None sentinel: this fallback has no config in scope, so it cannot
        # know min-vs-max mode -- a hardcoded +inf is UNBEATABLE for
        # val_mode: max (best-checkpoint tracking dead for the whole resumed
        # run). resume_model_state substitutes initial_best_metric(config).
        "best_loss": None,
        "hydra_config": None,
        "hydra_config_hash": None,
        "trainer_state": None,
        "synthesized_default": True,
        "synthesized_reason": reason,
    }


def read_metadata_json(
    path: Union[str, Path], allow_missing: bool = False
) -> Dict[str, Any]:
    """Read a checkpoint_meta.json sidecar.

    With ``allow_missing=True`` (used by the load paths), a missing sidecar is
    NOT fatal: it logs a loud warning and returns :func:`default_metadata`, so
    pre-sidecar (legacy) checkpoints remain loadable. Saving still requires real
    metadata. With ``allow_missing=False`` (default) a missing sidecar raises.
    """
    path = Path(path)
    if not path.is_file():
        if allow_missing:
            logger.warning(
                "Checkpoint metadata sidecar %s is MISSING — treating this as a "
                "legacy checkpoint (saved before checkpoint_meta.json was "
                "required) and proceeding with synthesized defaults "
                "(epoch=0, iter=0, best_loss=inf, model_name_slug='legacy__unknown'). "
                "Re-save with the current trainer to silence this warning.",
                path,
            )
            return default_metadata(reason=f"missing sidecar at {path}")
        raise FileNotFoundError(
            f"Missing checkpoint metadata: {path}. "
            "Expected checkpoint_meta.json next to checkpoint (same tag directory). "
            "Old checkpoints need metadata added or re-saved with new trainer."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def metadata_path_for_tag(checkpoint_root: Union[str, Path], tag: str) -> Path:
    return Path(checkpoint_root) / tag / CHECKPOINT_META_FILENAME


# ------------------------------------------------------------- resume contract --
# Config values that fix the data order, the batches, the model and the optimizer and
# scheduler trajectory, as dotted paths into the resolved config. A full resume needs
# them unchanged. Left out on purpose: where things are read from and written to, logging,
# checkpoint and validation cadence, and communication and memory tuning.
RESUME_CONTRACT_CONFIG_KEYS = (
    "backend",
    "seed",
    "quantization",
    "dataset_dtype",
    "storage_dtype",
    "dataset_layout_order",
    "clusters.batch_size",
    "clusters.batch_size_per_gpu",
    # which rows the query returns, and how they are split and batched
    "datasets.databases",
    "datasets.max_rows",
    "datasets.row_sample_seed",
    "datasets.max_rois",
    "datasets.max_tiles",
    "datasets.max_hypercubes",
    "datasets.hpf_list",
    "datasets.roi_ids",
    "datasets.tile_list",
    "datasets.timepoint_list",
    "datasets.synthetic_only",
    "datasets.has_annotations",
    "datasets.cdf_threshold",
    "datasets.cdf_target",
    "datasets.split",
    "datasets.last_batch_policy",
    # what a sample is
    "datasets.input_shape",
    "datasets.patch_shape",
    "datasets.mask_channel_idx",
    "datasets.array_subpath",
    "datasets.selected_channel_localizations",
    "datasets.masking",
    "datasets.transforms",
    "datasets.preprocessor",
    # the model that is trained: layers and widths, dropout and masking rates, losses.
    # A change that keeps every tensor shape (a dropout rate, an activation) loads without
    # complaint, so only this comparison can refuse it.
    "tasks",
    "models",
    # how the ranks share the model, and at which precision (parallelism.comm is tuning)
    "parallelism.training",
    "parallelism.quantize",
    "deepspeed.zero_optimization.stage",
    "deepspeed.zero_optimization.zero_quantized_weights",
    "deepspeed.zero_optimization.zero_quantized_gradients",
    "deepspeed.zero_optimization.zero_hpz_partition_size",
    "deepspeed.fp16",
    "deepspeed.bf16",
    "deepspeed.gradient_clipping",
    "deepspeed.gradient_accumulation_steps",
    "deepspeed.train_batch_size",
    "trainer_loop.iteration_mode",
    "trainer_loop.max_steps",
    "optimizers",
    "schedulers",
)
# Under those, not these: where the data is read from and how, which a resumed run may change.
_CONTRACT_SKIPPED_NAMES = frozenset(
    {"verbose", "diagnostic_verbose", "protocol", "statement_timeout_ms", "node_local_table_keys"}
)
_CONTRACT_SKIPPED_SUFFIXES = ("_path", "_dir", "_root")


def _is_location(key: Any, value: Any) -> bool:
    """A filesystem location by its name -- and not a rate that happens to end the same
    way (``drop_path``, ``fuser_layer_drop_path``)."""
    key = str(key)
    return (
        key.endswith(_CONTRACT_SKIPPED_SUFFIXES)
        and not key.endswith("drop_path")
        and not isinstance(value, (int, float))
    )


class ResumeContractError(RuntimeError):
    """A full resume was asked for with settings the checkpoint cannot be continued under."""


def _contract_config_values(config: Mapping[str, Any]) -> Dict[str, Any]:
    """The contract keys a resolved config dict holds, flattened to dotted leaves."""
    values: Dict[str, Any] = {}

    def flatten(path: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for k, v in value.items():
                if k not in _CONTRACT_SKIPPED_NAMES and not _is_location(k, v):
                    flatten(f"{path}.{k}", v)
        elif isinstance(value, (list, tuple)):
            values[f"{path}.#"] = len(value)
            for i, v in enumerate(value):
                flatten(f"{path}.{i}", v)
        else:
            values[path] = value

    for key in RESUME_CONTRACT_CONFIG_KEYS:
        node: Any = config
        for part in key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                break
            node = node[part]
        else:
            flatten(key, node)
    return values


def build_resume_contract(
    cfg: Union[DictConfig, Mapping[str, Any]],
    world_size: int,
    steps_per_epoch: int,
    total_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """What a full resume of this run must find unchanged; saved in the checkpoint sidecar."""
    contract = _contract_config_values(_hydra_config_dict(cfg))
    contract.update(world_size=int(world_size), steps_per_epoch=int(steps_per_epoch))
    if total_steps is not None:
        contract["total_steps"] = int(total_steps)
    # through JSON, so it compares equal to the copy a sidecar returns
    return json.loads(json.dumps(_sanitize_for_json(contract), default=str))


def check_resume_contract(
    metadata: Optional[Mapping[str, Any]],
    current: Optional[Mapping[str, Any]],
    checkpoint: Union[str, Path],
) -> None:
    """Raise :class:`ResumeContractError` when ``current`` differs from the checkpoint's contract.

    A checkpoint written before the contract existed is compared on the config values of
    its saved ``hydra_config``; its world size and step counts are unknown and not checked.
    No ``current`` contract (a manager used without a trainer) checks nothing.
    """
    if current is None:
        return
    metadata = metadata or {}
    saved = metadata.get("resume_contract")
    # the config the checkpoint was saved with, read with today's list of keys
    saved_config = _contract_config_values(metadata.get("hydra_config") or {})
    if saved is None:
        saved = saved_config
        logger.warning(
            "Checkpoint %s predates the resume contract: its world size and steps per epoch "
            "cannot be compared with this run%s.",
            checkpoint,
            "" if saved else ", and it holds no config to compare either",
        )
        current = {k: v for k, v in current.items() if k in saved}
    else:
        # a contract saved before a key joined the list is completed from that config
        saved = {**saved_config, **saved}
    changed = [
        f"{key}: checkpoint {saved.get(key, '<absent>')!r}, this run {current.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(current))
        if saved.get(key, "<absent>") != current.get(key, "<absent>")
    ]
    if changed:
        raise ResumeContractError(
            f"Cannot resume from {checkpoint}: this run differs from the run that wrote it in\n  "
            + "\n  ".join(changed)
            + "\nA resumed run continues the saved data order, optimizer and schedules, which "
            "these settings define, so it must keep them. To start a new run from the saved "
            "weights only, set paths.pretrained_checkpointdir instead of resuming."
        )
