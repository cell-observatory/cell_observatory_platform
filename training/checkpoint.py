import logging
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Tuple, Union

import ray
import torch
from omegaconf import DictConfig, OmegaConf
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.stateful import Stateful

from cell_observatory_platform.data.data_types import TORCH_DTYPES
from cell_observatory_platform.training import rng_state
from cell_observatory_platform.training.checkpoint_metadata import (
    CHECKPOINT_META_FILENAME,
    build_metadata,
    check_resume_contract,
    default_metadata,
    metadata_path_for_tag,
    read_metadata_json,
    write_metadata_json,
)
from cell_observatory_platform.utils.context import (
    barrier,
    gather_and_reduce,
    get_world_size,
    is_main_process,
    is_torch_dist_initialized,
    process_rank,
)

logger = logging.getLogger(__name__)


def _collective_device() -> torch.device:
    """NCCL needs a CUDA tensor; gloo / single-process take CPU."""
    if is_torch_dist_initialized() and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


class WallClockTrigger:
    """Fires once per multiple of ``interval_s`` on the wall clock since construction.

    ``due()`` is COLLECTIVE: every rank must call it at the same point of the
    step loop. Ranks' clocks start a few seconds apart, so the local verdicts
    are OR-ed across ranks (one 1-element all_reduce) and every rank gets the
    same answer -- the checkpoint save that follows is itself collective and
    would hang if ranks disagreed. Deadlines are anchored to the clock start,
    not to the last save: a step-cadence save does not push the next
    wall-clock save past the job's time limit.
    """

    def __init__(
        self,
        interval_s: float,
        clock: Callable[[], float] = time.monotonic,  # injectable for tests
    ):
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        self.interval_s = float(interval_s)
        self._clock = clock
        self.start = clock()
        self.next_deadline = self.start + self.interval_s

    def elapsed(self) -> float:
        return self._clock() - self.start

    def due(self) -> bool:
        """Collective. True on every rank iff ANY rank's clock passed the deadline."""
        local = self._clock() >= self.next_deadline
        flag = torch.tensor([float(local)], device=_collective_device())
        fire = bool(gather_and_reduce(flag, "max").item())
        if fire:
            # advance on EVERY rank (not only the one whose clock tripped), and
            # past `now` so a long stall cannot queue up several back-to-back saves
            now = self._clock()
            self.next_deadline += self.interval_s
            while self.next_deadline <= now:
                self.next_deadline += self.interval_s
        return fire


# a save in progress, or one that did not finish (<dir>/tmp-...): never read
STAGING_PREFIX = "tmp-"
# written into a checkpoint whose tensor data could not be read; a resume skips it
UNUSABLE_MARKER = "UNUSABLE"
# <save_checkpointdir>/TRAINING_PROGRESS: the optimizer step of the newest checkpoint
PROGRESS_MARKER = "TRAINING_PROGRESS"
# Saved inside the checkpoint's own payload (the DCP state, DeepSpeed's client state), so
# the payload itself says that the checkpoint was written with a sidecar and per-rank
# random-number states and needs both to load. A checkpoint without the key predates
# them (a legacy checkpoint) and resumes without, with a warning.
FORMAT_KEY = "__checkpoint_format__"
FORMAT_VERSION = 2


def _mark_unusable(path: Union[str, Path], problem: str) -> None:
    """Rank 0: note in a checkpoint why a resume could not use it, so that later resumes
    skip it. Never raises: the fallback that follows matters more than the note."""
    if not is_main_process():
        return
    try:
        (Path(path) / UNUSABLE_MARKER).write_text(
            f"{problem} ({time.strftime('%Y-%m-%d %H:%M:%S')}); "
            "delete this file to let a resume try the checkpoint again\n",
            encoding="utf-8",
        )
    except OSError as e:
        logger.error(f"could not mark {path} {UNUSABLE_MARKER}: {e}")


class _ResumeState:
    """What a full resume needs beyond the saved tensors, the same for both managers:
    the settings the resumed run must keep, each rank's random-number state
    (training/rng_state.py), and agreement between the ranks on what one of them
    could not do."""

    # objects whose random generators a checkpoint keeps, by name; the trainer adds
    # its preprocessor
    rng_roots: Dict[str, Any]
    # what a resume must find unchanged (checkpoint_metadata.build_resume_contract);
    # set by the trainer, None checks nothing
    resume_contract: Optional[Dict[str, Any]] = None
    # this rank's random-number state from the resumed checkpoint, until
    # restore_rng_state() applies it
    _pending_rng_state: Optional[Dict[str, Any]] = None

    @staticmethod
    def _on_every_rank(what: str, fn: Callable[[], Any]) -> Any:
        """Collective: run the rank-local ``fn``, then agree on the outcome.

        When ``fn`` failed on any rank, every rank raises here -- the failing one its
        own error -- so no rank goes on into a later collective to wait for a rank
        that has stopped. The agreement is one all_reduce, which is also the point
        where every rank has finished ``fn``.
        """
        result, error = None, None
        try:
            result = fn()
        except Exception as e:  # noqa: BLE001 -- re-raised below, after the ranks agree
            error = e
        flag = torch.tensor([float(error is not None)], device=_collective_device())
        failed = bool(gather_and_reduce(flag, "max").item())
        if error is not None:
            raise error
        if failed:
            raise RuntimeError(f"another rank failed while {what}; its log has the error")
        return result

    @staticmethod
    def _record_progress(save_dir: Path, step: Optional[int]) -> None:
        """Rank 0, after a publication: ``<save_dir>/TRAINING_PROGRESS`` starts with the
        optimizer step of the checkpoint just published. The job chain compares it between
        links and stops when links no longer advance it (cluster/chain_lib.sh). Never
        raises: the checkpoint is published, and a missing note must not fail the save."""
        if step is None:
            return
        try:
            marker = Path(save_dir) / PROGRESS_MARKER
            tmp = marker.with_name(marker.name + ".tmp")
            tmp.write_text(f"{int(step)} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n", encoding="utf-8")
            os.replace(tmp, marker)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"could not write {PROGRESS_MARKER} in {save_dir}: {e}")

    def _resume_rng_state(self, meta: Dict[str, Any], checkpoint_id: Union[str, Path]) -> Optional[Dict[str, Any]]:
        """Before a resume loads anything: refuse a checkpoint this run cannot continue,
        and return this rank's saved random-number state (None when it holds none)."""
        check_resume_contract(meta, self.resume_contract, checkpoint_id)
        ranks = meta.get("rng_ranks")
        if not ranks:
            logger.warning(
                f"[{type(self).__name__}] {checkpoint_id} holds no random-number state (it was "
                "written before checkpoints kept one): the random streams of this run start "
                "from the seed, not from where the saved run stopped."
            )
            return None
        if int(ranks) != get_world_size():
            raise RuntimeError(
                f"Cannot resume from {checkpoint_id}: it was written by {ranks} rank(s) and this "
                f"run has {get_world_size()}. The data order and each rank's random streams belong "
                "to that world size. To start a new run from the saved weights only, set "
                "paths.pretrained_checkpointdir instead of resuming."
            )
        return rng_state.read_rng_state(Path(checkpoint_id) / rng_state.rng_file(process_rank()))

    def restore_rng_state(self) -> bool:
        """Collective. Apply the random-number state of the checkpoint this run resumed from, once.

        The trainer calls this at its first step boundary, so nothing the start-up drew
        is left in the streams. Returns False when there is nothing to apply: a fresh
        run, a model-only load, a checkpoint without a state, or a second call.
        """
        state, self._pending_rng_state = self._pending_rng_state, None
        if state is None:
            return False
        self._on_every_rank(
            "restoring its random-number state",
            lambda: rng_state.restore_rng_state(state, self.rng_roots),
        )
        logger.info(f"[{type(self).__name__}] restored this rank's random-number state")
        return True


class CheckpointManager(_ResumeState):
    """DeepSpeed checkpoints: the engine's files under a tag directory, with a sidecar.

    ``save`` publishes a version of its tag. The engine writes into ``tmp-<tag>``; once
    every rank has written its part, rank 0 moves the version published before to
    ``<tag>.step-<its iter>`` and renames the new one to ``<tag>``. So ``<tag>`` is
    always the newest complete version, a save that fails or is killed publishes
    nothing, and the ``keep_latest_k`` newest usable versions stay on disk.

    A resume takes the newest version whose files pass the checks of
    ``_unusable_reason`` (the same on every rank) and whose model states file reads;
    it never turns a directory that holds versions into a fresh start. What the engine
    then refuses to load (another architecture, another ZeRO stage) is an error, never
    a reason to fall back. A pretrained or evaluation load reads ``<tag>`` only.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        zero_stage: int,
        load_universal_checkpoint: bool,
        save_checkpointdir: Union[str, Path],
        save_period: int = 1,
        # None -> "load optimizer state only when resuming" (the documented
        # default below); an explicit bool always wins. A `True` default made
        # the else-branch unreachable.
        load_optimizer: Optional[bool] = None,
        load_dtype: Optional[str] = None,
        resume_checkpointdir: Optional[Union[str, Path]] = None,
        pretrained_checkpointdir: Optional[Union[str, Path]] = None,
        backend: Literal["DEEPSPEED"] = "DEEPSPEED",
        checkpoint_tag: str = "best_model",
        use_custom_state_dict_filter: Optional[List[str]] = None,
        ckpt_include_prefixes: Optional[List[str]] = None,
        ckpt_translate_map: Optional[Dict[str, str]] = None,
        # usable versions of a tag kept on disk (the newest and the ones before it); 0 keeps all
        keep_latest_k: int = 3,
        # objects whose random generators a checkpoint keeps, by name
        # (training/rng_state.py); None -> the model
        rng_roots: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.backend = backend.upper()
        self.save_period = save_period
        self.zero_stage = zero_stage
        self.load_dtype = load_dtype
        self.checkpoint_tag = checkpoint_tag
        self.load_universal_checkpoint = load_universal_checkpoint
        self.keep_latest_k = int(keep_latest_k)
        # the module given here, not the engine that later replaces `self.model`:
        # the names of its generators must not depend on what wraps it
        self.rng_roots: Dict[str, Any] = dict(rng_roots) if rng_roots is not None else {"model": model}
        self._last_saved_step: Optional[int] = None

        self.ckpt_translate_map = ckpt_translate_map
        self.ckpt_include_prefixes = ckpt_include_prefixes

        if resume_checkpointdir is not None and pretrained_checkpointdir is not None:
            # A chained fine-tuning run carries both: every link points at the run's
            # own checkpoint dir to resume, and the first link, which finds nothing
            # there, starts from the pretrained weights. Once a version exists the
            # resume wins (weights, optimizer, schedulers, counters).
            if self.versions(resume_checkpointdir, checkpoint_tag):
                logger.info(
                    "[CheckpointManager] resuming from %s; the pretrained checkpoint %s "
                    "is ignored", resume_checkpointdir, pretrained_checkpointdir,
                )
                pretrained_checkpointdir = None
            else:
                logger.info(
                    "[CheckpointManager] no checkpoint under %s yet; starting from the "
                    "pretrained checkpoint %s", resume_checkpointdir, pretrained_checkpointdir,
                )
                resume_checkpointdir = None

        self.resume_checkpointdir = resume_checkpointdir
        self.pretrained_checkpointdir = pretrained_checkpointdir

        # NOTE: if the user does not explicitly set load_optimizer,
        #       we default to loading optimizer state only when resuming
        if load_optimizer is not None:
            logger.info("[CheckpointManager] loading optimizer state with DeepSpeed.")
            self.load_optimizer = load_optimizer
        else:
            self.load_optimizer = self.resume_checkpointdir is not None
            logger.info(f"[CheckpointManager] `load_optimizer` set to {self.load_optimizer}.")

        self.load_scheduler, self.load_module_only = self.load_optimizer, not self.load_optimizer

        if resume_checkpointdir is not None:
            self.load_checkpointdir = Path(resume_checkpointdir)
        elif pretrained_checkpointdir is not None:
            self.load_checkpointdir = Path(pretrained_checkpointdir)
        else:
            self.load_checkpointdir = None

        self.save_checkpointdir = (
            Path(save_checkpointdir) if isinstance(save_checkpointdir, str) else save_checkpointdir
        )

        self.use_custom_state_dict_filter = use_custom_state_dict_filter

    # ------------------------------------------------------------ versions --
    @staticmethod
    def versions(ckpt_dir: Union[str, Path], tag: str) -> List[str]:
        """Tags of the versions of ``tag`` in ``ckpt_dir``, newest first: ``<tag>`` itself,
        then the versions it replaced, ``<tag>.step-<N>``, by falling N. A version is a
        directory with a model states file; whether it is usable is another question."""
        ckpt_dir = Path(ckpt_dir)
        if not ckpt_dir.is_dir():
            return []
        archive = f"{tag}.step-"
        replaced = sorted(
            (
                (int(p.name[len(archive):]), p.name)
                for p in ckpt_dir.iterdir()
                if p.name.startswith(archive) and p.name[len(archive):].isdigit()
            ),
            reverse=True,
        )
        return [
            name
            for name in [tag] + [name for _, name in replaced]
            if (ckpt_dir / name).is_dir() and any((ckpt_dir / name).glob("*model_states.pt"))
        ]

    @staticmethod
    def _unusable_reason(path: Path, sidecar_required: bool = True) -> Optional[str]:
        """Why a resume cannot use the version in ``path``, or None. Reads no tensor data.

        Checked: no ``UNUSABLE`` marker; the sidecar is there and parses; every file the
        sidecar lists is there and at least as long as when it was published; every
        rank's random-number state reads and validates. A sidecar written before these
        lists existed names neither, and passes on its own.

        ``sidecar_required=False`` lets a version without a sidecar pass: it may be a
        legacy checkpoint, which only its model states can tell (``_resume_version``).
        """
        try:
            marker = path / UNUSABLE_MARKER
            if marker.exists():
                return f"marked {UNUSABLE_MARKER}: {marker.read_text(encoding='utf-8').strip()}"
            sidecar = path / CHECKPOINT_META_FILENAME
            if not sidecar.is_file():
                return f"{CHECKPOINT_META_FILENAME} is missing" if sidecar_required else None
            meta = read_metadata_json(sidecar)
            if not isinstance(meta, dict):
                return f"{CHECKPOINT_META_FILENAME} is not a JSON object"
            for name, size in sorted((meta.get("files") or {}).items()):
                if not (path / name).is_file():
                    return f"{name} is missing"
                if (path / name).stat().st_size < size:
                    return f"{name} holds {(path / name).stat().st_size} of {size} bytes"
            for rank in range(int(meta.get("rng_ranks") or 0)):
                rng_state.read_rng_state(path / rng_state.rng_file(rank))
        except Exception as e:  # noqa: BLE001 -- any failure to read it makes it unusable
            return f"{type(e).__name__}: {e}"
        return None

    def _choose_version(self, candidates: List[str]) -> str:
        """Collective: the newest usable version of ``candidates``, the same on every rank
        (rank 0 checks, the ranks take its choice). Raises when none is usable."""
        chosen, skipped = -1, []
        if is_main_process():
            for i, tag in enumerate(candidates):
                reason = self._unusable_reason(self.load_checkpointdir / tag, sidecar_required=False)
                if reason is None:
                    chosen = i
                    break
                skipped.append(f"{tag}: {reason}")
                logger.warning(f"[CheckpointManager] skipping unusable checkpoint {tag} in {self.load_checkpointdir}: {reason}")
        flag = torch.tensor([chosen], dtype=torch.int64, device=_collective_device())
        chosen = int(gather_and_reduce(flag, "max").item())
        if chosen < 0:
            raise RuntimeError(
                f"No usable checkpoint among {candidates} in {self.load_checkpointdir}"
                + (": " + "; ".join(skipped) if skipped else " (rank 0 logs the reasons)")
            )
        if skipped:
            logger.warning(f"[CheckpointManager] falling back to {candidates[chosen]} in {self.load_checkpointdir}")
        return candidates[chosen]

    # ---------------------------------------------------------------- save --
    def save(
        self,
        prefix: str,
        metadata: Optional[Dict] = None,
    ) -> bool:
        """Collective. Publish the engine's state as the newest version of ``prefix``.

        Never saves the step this run resumed from, or the same step twice.
        """
        if self.backend != "DEEPSPEED":
            # When implementing TORCH/plain save, write checkpoint_meta.json atomically next to weights.
            raise NotImplementedError("Saving checkpoints for " "other backends not implemented yet.")
        if metadata is None:
            raise ValueError(
                "CheckpointManager.save() requires `metadata` dict "
                "(use training.checkpoint_metadata.build_metadata)."
            )
        step = metadata.get("iter")
        if step is not None and step == self._last_saved_step:
            return False
        staging_tag = STAGING_PREFIX + prefix
        staging = self.save_checkpointdir / staging_tag
        replaced = self.save_checkpointdir / f"{STAGING_PREFIX}replaced-{prefix}"

        def prepare():
            rng = rng_state.capture_rng_state(self.rng_roots)  # first: nothing below may draw before it
            if is_main_process():
                self.save_checkpointdir.mkdir(parents=True, exist_ok=True)
                for leftover in (staging, replaced):
                    if leftover.exists():
                        shutil.rmtree(leftover)  # a save that did not finish
            return rng

        def publish():
            if not is_main_process():
                return
            sidecar = dict(metadata)
            sidecar["rng_ranks"] = get_world_size()
            sidecar["resume_contract"] = self.resume_contract
            sidecar["files"] = {
                p.relative_to(staging).as_posix(): p.stat().st_size
                for p in sorted(staging.rglob("*"))
                if p.is_file()
            }
            write_metadata_json(staging / CHECKPOINT_META_FILENAME, sidecar)
            final = self.save_checkpointdir / prefix
            if final.exists():
                # The version published before keeps its files and moves to its own
                # name. One that a resume could not use leaves and is removed.
                aside = replaced
                if self._unusable_reason(final) is None:
                    before = read_metadata_json(final / CHECKPOINT_META_FILENAME).get("iter")
                    if before is not None:
                        aside = final.with_name(f"{prefix}.step-{int(before)}")
                shutil.rmtree(aside, ignore_errors=True)
                os.replace(final, aside)
            os.replace(staging, final)
            shutil.rmtree(replaced, ignore_errors=True)
            # DeepSpeed's own pointer to the newest tag (save_latest), kept for its tag-less load
            (self.save_checkpointdir / "latest").write_text(prefix, encoding="utf-8")
            self._purge_stale(prefix)
            self._record_progress(self.save_checkpointdir, step)

        rng = self._on_every_rank("preparing the save", prepare)
        # save_latest=False: the engine's `latest` file must not name the staging tag.
        # FORMAT_KEY goes into the model states file with the rest of the client state.
        self.model.save_checkpoint(
            self.save_checkpointdir,
            client_state={**metadata, FORMAT_KEY: FORMAT_VERSION},
            tag=staging_tag,
            save_latest=False,
        )
        self._on_every_rank(
            "writing its random-number state",
            lambda: rng_state.write_rng_state(staging / rng_state.rng_file(process_rank()), rng),
        )
        self._on_every_rank("publishing the checkpoint", publish)
        self._last_saved_step = step
        barrier()
        return True

    def _purge_stale(self, prefix: str) -> None:
        """Rank 0, after a publication: keep the ``keep_latest_k`` newest usable versions.

        The version just published is the first of them. An older one that fails the
        file checks does not count and is left while it is newer than the oldest one
        kept: a wrong verdict then costs disk space, never a checkpoint.
        """
        if self.keep_latest_k <= 0:
            return
        kept = 1
        for tag in self.versions(self.save_checkpointdir, prefix):
            path = self.save_checkpointdir / tag
            if tag == prefix:
                continue
            if kept >= self.keep_latest_k:
                shutil.rmtree(path, ignore_errors=True)
                logger.info(f"[CheckpointManager] purged stale checkpoint {tag}")
            elif self._unusable_reason(path) is None:
                kept += 1

    def load(self):
        if self.resume_checkpointdir is not None:
            return self._load_deepspeed()
        elif self.pretrained_checkpointdir is not None:
            return self._load_torch()
        else:
            raise ValueError(
                "No checkpoint directory specified for loading. "
                "Please set `resume_checkpointdir` or `pretrained_checkpointdir`."
            )

    def load_for_eval(self, job_type: str):
        """Weight loading for eval-time trainers (TestTrainer / Inferencer).

        Only ``pretrained_checkpointdir`` is valid here: eval loads into the raw
        ``nn.Module`` (no DeepSpeed engine), so a ``resume_checkpointdir`` -- the
        natural reuse of a training config -- would either route to the engine
        loader (AttributeError) or, worse, silently evaluate the random init.
        Fail loud in both wrong configurations.
        """
        if self.pretrained_checkpointdir:
            _, checkpoint_meta = self.load()
            return checkpoint_meta
        if self.resume_checkpointdir:
            raise ValueError(
                f"job_type={job_type} loads weights via pretrained_checkpointdir; "
                "resume_checkpointdir is a DeepSpeed-engine resume dir and cannot "
                "be loaded into the raw nn.Module used at eval/inference time. "
                "Point pretrained_checkpointdir at the checkpoint tag instead."
            )
        raise ValueError(
            f"No checkpoint directory configured for job_type={job_type} -- "
            "refusing to run with randomly initialized weights. Set "
            "checkpoint.checkpoint_manager.pretrained_checkpointdir."
        )

    def _load_deepspeed(self):
        assert self.load_checkpointdir is not None, (
            "No checkpoint directory specified for loading. "
            "Please set `resume_checkpointdir` or `pretrained_checkpointdir`."
        )

        tag, checkpoint_meta, saved_rng, ckpt_zero_stage = self._resume_version()

        if self.use_custom_state_dict_filter is not None and self.backend == "DEEPSPEED":
            if self.ckpt_include_prefixes or self.ckpt_translate_map:
                # They say which weights a pretrained start takes. A resume loads the run's
                # own checkpoint whole: filtered, the layers it leaves out would restart
                # from their initialization under a restored optimizer.
                logger.warning(
                    "[CheckpointManager] ckpt_include_prefixes and ckpt_translate_map belong to a "
                    "pretrained start and are not applied to this resume"
                )
            custom_load_fn = self.make_state_dict_filter_fn()
        else:
            custom_load_fn = None

        # we do not currently support loading ZeRO-0 checkpoints
        # into ZeRO-1/2/3 models
        if (self.zero_stage == 0 and ckpt_zero_stage != 0) or (self.zero_stage != 0 and ckpt_zero_stage == 0):
            raise ValueError(
                f"Cannot load a ZeRO-0 checkpoint into a \
                    ZeRO-{self.zero_stage} model or vice versa. "
            )

        # if we are resuming from a checkpoint that has an identical zero stage
        # and zero configuration, which is specified by setting
        # `load_universal_checkpoint` to False and `resume_checkpointdir` to a valid path
        # we can load the checkpoint directly with the load_checkpoint API
        if self.resume_checkpointdir is not None and not self.load_universal_checkpoint:
            ckpt_path, _ = self._load_checkpoint(tag=tag, custom_load_fn=custom_load_fn)

        # if we are resuming from a checkpoint that has a different zero configuration
        # we first attempt to find an existing universal checkpoint to load.
        # if it does not exist, we convert the ZeRO-1/2/3 checkpoint to a universal
        # checkpoint and then load it. this is the new prefered way to ensure that
        # the state of the model is loaded correctly when restarting a job with a different
        # zero stage or configuration. see: https://arxiv.org/pdf/2406.18820
        else:
            assert self.model.load_universal_checkpoint(), (
                "Model does not support loading universal checkpoints. "
                "Please set `allow_universal_conversion` to True in "
                "DeepSpeed Config."
            )

            universal_checkpointdir = self.load_checkpointdir / f"{tag}_universal"

            # NOTE: disabling reuse of existing universal checkpoints since this may lead to
            #       to that the wrong (old) checkpoint being loaded if we need >1 restarts.
            # if universal_checkpointdir.exists() and any(universal_checkpointdir.iterdir()):
            #     logger.info(
            #         f"Loading universal checkpoint from existing directory \
            #             {self.load_checkpointdir / f'{self.checkpoint_tag}_universal'}"
            #     )
            #     ckpt_path, client_state = self._load_checkpoint(
            #         tag=f"{self.checkpoint_tag}_universal", custom_load_fn=custom_load_fn
            #     )

            # else:

            logger.info(
                f"Converting ZeRO-0 checkpoint to universal format: \
                {universal_checkpointdir}"
                "NOTE: this will create a new checkpoint \
                with the tag `{self.checkpoint_tag}_universal` in the same directory."
            )

            if is_main_process():
                self._convert_zero_checkpoint_to_universal(
                    src=self.load_checkpointdir / tag,
                    dst=self.load_checkpointdir / f"{tag}_universal",
                )

            barrier()

            ckpt_path, _ = self._load_checkpoint(
                tag=f"{tag}_universal", custom_load_fn=custom_load_fn
            )

        # get target dtype if specified
        if self.load_dtype is not None:
            module = getattr(self.model, "module", self.model)
            module.to(TORCH_DTYPES[self.load_dtype].value)

        # the resumed state is the last saved state: the first step boundary of the
        # resumed run must not publish it again
        self._last_saved_step = checkpoint_meta.get("iter")
        self._pending_rng_state = saved_rng
        return ckpt_path, checkpoint_meta

    def _resume_version(self):
        """Collective: what a resume loads -- the version's tag, its sidecar, this rank's
        saved random-number state and its ZeRO stage.

        It is the newest version whose files pass the checks and whose model states file
        reads (reading the stage loads that file, so the check costs nothing more). A
        version that reads but does not fit this run -- a changed resume contract,
        another world size -- is an error, not a reason to take an older one.

        A version without a sidecar, or whose sidecar names no random-number states, is a
        legacy checkpoint when its model states hold no ``FORMAT_KEY``: it resumes with
        the warnings of ``read_metadata_json`` and ``_resume_rng_state``. With the key it
        was saved with both and lost them, and is as unusable as one whose model states
        do not read.
        """
        candidates = self.versions(self.load_checkpointdir, self.checkpoint_tag)
        if not candidates:
            raise ValueError(f"No DeepSpeed checkpoint found in {self.load_checkpointdir / self.checkpoint_tag}")
        while True:
            tag = self._choose_version(candidates)
            path = self.load_checkpointdir / tag

            def check():
                meta = read_metadata_json(path / CHECKPOINT_META_FILENAME, allow_missing=True)
                return meta, self._resume_rng_state(meta, path)

            def read_model_states():
                stage, current_format = self._model_states_info(path)
                # every rank's state named there was read by the file checks
                if current_format and not meta.get("rng_ranks"):
                    raise ValueError(
                        f"{CHECKPOINT_META_FILENAME} "
                        + ("is missing" if meta.get("synthesized_default") else "names no random-number states")
                        + ", and the checkpoint was saved with both"
                    )
                return stage

            meta, saved_rng = self._on_every_rank("checking the checkpoint", check)
            try:
                stage = self._on_every_rank("reading its model states", read_model_states)
            except Exception as e:  # noqa: BLE001 -- raised on every rank; nothing is loaded yet
                _mark_unusable(path, f"a resume could not use this checkpoint: {e}")
                candidates = candidates[candidates.index(tag) + 1:]
                if not candidates:
                    raise RuntimeError(
                        f"Checkpoint {path} cannot be resumed from and {self.load_checkpointdir} "
                        f"holds no earlier version to fall back to.\n{e}"
                    ) from e
                logger.warning(
                    f"[CheckpointManager] {path} cannot be resumed from ({e}); "
                    f"marked it {UNUSABLE_MARKER} and falling back to an earlier version"
                )
                continue
            return tag, meta, saved_rng, stage

    def _load_torch(self, checkpoint: str = "mp_rank_00_model_states.pt"):
        tag_dir = self.load_checkpointdir / self.checkpoint_tag
        pt_path = tag_dir / checkpoint
        sd = torch.load(pt_path, map_location="cpu")

        # ZeRO-3 partitions parameters across ranks: the module state dict in
        # mp_rank_00_model_states.pt holds (mostly empty) placeholders, so a
        # plain torch load would silently produce a partially-initialized model.
        if isinstance(sd, dict):
            ckpt_stage = (
                sd.get("ds_config", {}).get("zero_optimization", {}).get("stage", 0)
                if isinstance(sd.get("ds_config", {}), dict) else 0
            )
            if ckpt_stage == 3:
                raise ValueError(
                    f"Refusing to torch-load a ZeRO-3 checkpoint from {pt_path}: "
                    f"parameters are partitioned and the model-states file does not "
                    f"contain the full weights. Convert it first with "
                    f"deepspeed.utils.zero_to_fp32 (see convert_zero_checkpoint)."
                )

        src = None
        for k in ("module", "state_dict", "model", "model_state_dict"):
            if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
                src = sd[k]
                break
        if src is None:
            raise ValueError("Could not find state_dict in checkpoint.")

        # ensure prefix matches destination
        dst_module = getattr(self.model, "module", self.model)
        dst_module = getattr(dst_module, "_orig_mod", dst_module)
        if self.use_custom_state_dict_filter:
            custom_load_fn = self.make_state_dict_filter_fn(
                include_prefixes=self.ckpt_include_prefixes, translate_map=self.ckpt_translate_map
            )
            custom_load_fn(src, dst_module)
        else:
            src = self._prefix_aware_load_state_dict(src, dst_module)
            src = self._strip_torch_compile_state_dict(src)
            missing, unexpected = dst_module.load_state_dict(src, strict=False)
            if missing:
                logger.info("[CheckpointManager] (torch) missing keys: %s", list(missing))
            if unexpected:
                logger.info("[CheckpointManager] (torch) unexpected keys: %s", list(unexpected))

        # optional dtype cast
        if self.load_dtype is not None:
            dst_module.to(TORCH_DTYPES[self.load_dtype].value)

        meta_path = metadata_path_for_tag(self.load_checkpointdir, self.checkpoint_tag)
        checkpoint_meta = read_metadata_json(meta_path, allow_missing=True)
        return str(pt_path), checkpoint_meta

    def _load_checkpoint(self, tag: str, custom_load_fn=None):
        return self.model.load_checkpoint(
            self.load_checkpointdir,
            tag=tag,
            load_optimizer_states=self.load_optimizer,
            load_lr_scheduler_states=self.load_scheduler,
            load_module_only=self.load_module_only,
            custom_load_fn=custom_load_fn,
        )

    def make_state_dict_filter_fn(
        self,
        include_prefixes: Optional[Iterable[str]] = None,
        translate_map: Optional[Dict[str, str]] = None,
    ):
        """
        Returns custom_load_fn(src_state_dict, dst_module)
        that:
        - translates keys via translate_map,
        - filters to keys starting with any of include_prefixes (if provided),
        - drops any tensor whose shape doesn't match the destination tensor,
        - logs dropped/missing/unexpected keys.

        Strictness: when NO include_prefixes and NO translate_map are
        configured, this is a plain resume — any architecture drift (dropped
        shape mismatches, missing or unexpected keys) must FAIL loudly instead
        of silently leaving layers at init. Only a user-configured translation
        opts into the permissive strict=False load.
        """
        include_prefixes = list(include_prefixes) if include_prefixes else None
        translate_map = dict(translate_map) if translate_map else {}
        strict = not (include_prefixes or translate_map)

        def _translate_key(k: str) -> str:
            # prefix-based rename: old.* -> new.*
            for old, new in translate_map.items():
                if k == old:
                    return new
                if k.startswith(old + "."):
                    return new + k[len(old):]  # keeps the dot + suffix
            return k

        def custom_load_fn(src: Dict[str, torch.Tensor], dst: torch.nn.Module):
            # if dst is compiled, load into the original module
            dst = getattr(dst, "_orig_mod", dst)
            dst_state_dict = dst.state_dict()
            src_state_dict = self._prefix_aware_load_state_dict(src, dst)
            src_state_dict = self._strip_torch_compile_state_dict(src_state_dict)

            # apply key translations
            if translate_map:
                translated = {}
                for k, v in src_state_dict.items():
                    nk = _translate_key(k)
                    if nk in translated:
                        raise ValueError(f"Key translation map results in duplicate key: {nk}")
                    translated[nk] = v
                src_state_dict = translated

            if include_prefixes:

                def _in_prefix_list(k: str) -> bool:
                    return any(k.startswith(pref) for pref in include_prefixes)

                src_state_dict = {k: v for k, v in src_state_dict.items() if _in_prefix_list(k)}

            keep, dropped = {}, []
            for k, v in src_state_dict.items():
                dst_t = dst_state_dict.get(k, None)
                if dst_t is not None and tuple(v.shape) == tuple(dst_t.shape):
                    keep[k] = v
                else:
                    dropped.append((k, tuple(v.shape), tuple(dst_t.shape) if dst_t is not None else None))

            # NOTE: helpful debug logging
            # ray.logger.warning(
            #     "[CheckpointManager] Src state dict keys: {} | Dst state dict keys: {}",
            #     src_state_dict.keys(),
            #     dst_state_dict.keys(),
            # )

            if strict and dropped:
                raise RuntimeError(
                    "[CheckpointManager] strict resume: checkpoint/model architecture "
                    "drift — %d tensors mismatched in shape or missing from the model:\n%s\n"
                    "Configure ckpt_include_prefixes/ckpt_translate_map to opt into a "
                    "permissive load."
                    % (
                        len(dropped),
                        "\n".join([f"  - {k}: ckpt{cs} -> model{ms}" for (k, cs, ms) in dropped]),
                    )
                )

            # strict=True raises on missing/unexpected keys (surfacing them in the
            # error); the permissive path logs them below instead.
            missing, unexpected = dst.load_state_dict(keep, strict=strict)

            if dropped:
                ray.logger.warning(
                    "[CheckpointManager] Dropped %d mismatched tensors (shape or missing):\n%s",
                    len(dropped),
                    "\n".join([f"  - {k}: ckpt{cs} -> model{ms}" for (k, cs, ms) in dropped]),
                )
            if missing:
                ray.logger.info(
                    "[CheckpointManager] Model missing keys after load (left at init): %s", list(missing)
                )
            if unexpected:
                ray.logger.info("[CheckpointManager] Unexpected keys ignored: %s", list(unexpected))

            ray.logger.warning(
                    "[CheckpointManager] Kept %d tensors:\n%s",
                    len(keep),
                    "\n".join([f"  - {k}: {tuple(v.shape)}" for (k, v) in keep.items()]),
            )

        return custom_load_fn
    
    @staticmethod
    def _strip_torch_compile_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        torch.compile may wrap modules and produce keys containing '_orig_mod'.
        Normalize keys so compiled and uncompiled checkpoints can load interchangeably.
        """
        out = OrderedDict()
        for k, v in sd.items():
            nk = k

            # common forms:
            #   "_orig_mod.xxx"
            #   "module._orig_mod.xxx"
            #   "xxx._orig_mod.yyy"
            if nk.startswith("module._orig_mod."):
                nk = "module." + nk[len("module._orig_mod."):]
            if nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod."):]

            # remove any nested occurrences
            while "._orig_mod." in nk:
                nk = nk.replace("._orig_mod.", ".")

            out[nk] = v
        return out

    def _model_states_info(self, ckpt_dir: Union[str, Path]) -> Tuple[int, bool]:
        """From any DeepSpeed checkpoint tag folder: its ZeRO stage (0-3), and whether it
        was saved in the current format (``FORMAT_KEY`` in its client state)."""
        tag_dir = Path(ckpt_dir)
        # see https://github.com/deepspeedai/DeepSpeed/deepspeed/checkpoint/constants.py
        # for naming used in DeepSpeed checkpoint nomenclature
        try:
            f = next(tag_dir.glob("*_model_states.pt"))
        except StopIteration:
            raise ValueError(f"No DeepSpeed checkpoint found in {ckpt_dir}")
        z = torch.load(f, map_location="cpu")
        stage = z["ds_config"]["zero_optimization"]["stage"]
        # the engine keeps the client state beside its own entries; a file that nests it is read too
        current_format = FORMAT_KEY in z or FORMAT_KEY in (z.get("client_state") or {})
        del z  # free memory
        return stage, current_format

    def _prefix_aware_load_state_dict(self, state_dict, model):
        ckpt_has_module = any(k.startswith("module.") for k in state_dict)
        model_expects_mod = any(k.startswith("module.") for k in model.state_dict())
        if ckpt_has_module and not model_expects_mod:
            return self._strip_prefix(state_dict, "module.")
        elif not ckpt_has_module and model_expects_mod:
            return self._add_prefix(state_dict, "module.")
        return state_dict

    @staticmethod
    def _add_prefix(state_dict: Dict[str, torch.Tensor], prefix: str = "module.") -> Dict[str, torch.Tensor]:
        """
        If none of the keys start with `prefix`, add it to every key.
        Otherwise return the dict unchanged.
        """
        return OrderedDict((k if k.startswith(prefix) else f"{prefix}{k}", v) for k, v in state_dict.items())

    @staticmethod
    def _strip_prefix(state_dict: dict, prefix: str = "module.") -> dict:
        """
        If the keys in `state_dict` are all prefixed with `prefix`, remove it.
        Otherwise return the dict unchanged.
        """
        # do all keys start with the prefix?
        if all(key.startswith(prefix) for key in state_dict.keys()):
            new_state = OrderedDict()
            for key, value in state_dict.items():
                new_key = key[len(prefix) :]
                new_state[new_key] = value
            return new_state
        else:
            return state_dict

    def _convert_zero_checkpoint_to_universal(self, src: Path, dst: Path):
        """
        Convert a DeepSpeed Zero Stage 3 checkpoint to a standard checkpoint
        that may be loaded more flexibly.
        """
        if not dst.exists():
            os.makedirs(dst)

        cmd = [
            sys.executable,
            "-m",
            "deepspeed.checkpoint.ds_to_universal",
            "--input_folder",
            str(src),
            "--output_folder",
            str(dst),
            "--inject_missing_state",
        ]

        subprocess.check_call(cmd)

    # useful utility function to convert a deepspeed
    # zero stage 3 checkpoint to a standard checkpoint
    @staticmethod
    def convert_zero_checkpoint(checkpoint_dir: str, tag: str = "best_model"):
        # lazy: keep deepspeed off the module import path (Ray actors import
        # this module transitively and would pay ~9s for the deepspeed import)
        from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

        checkpoint_path = os.path.join(checkpoint_dir, tag)
        output_path = os.path.join(checkpoint_path, f"{tag}_universal")
        convert_zero_checkpoint_to_fp32_state_dict(checkpoint_dir=checkpoint_path, output_dir=output_path)


# --------------------------------------------------------------------------- #
# Torch-native (DCP) checkpointing -- used by TorchNativeTrainer
# --------------------------------------------------------------------------- #

# canonical state keys inside a DCP checkpoint
MODEL = "model"
OPTIMIZER = "optimizer"
LR_SCHEDULER = "lr_scheduler"
TRAIN_STATE = "train_state"


class ModelWrapper(Stateful):
    """Flat FQN-keyed model state for DCP.

    FSDP2-sharded modules natively return sharded ``DTensor``s from
    ``state_dict()``, which DCP saves/loads reshard-safely. Model keys are
    flattened to the top level of the checkpoint (DCP-canonical layout), so
    after ``dcp.load`` the caller must route them back via ``load_state_dict``.
    """

    def __init__(self, model_parts: List[torch.nn.Module]):
        self.model_parts = model_parts

    def state_dict(self) -> Dict[str, Any]:
        return {k: v for m in self.model_parts for k, v in m.state_dict().items()}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        for m in self.model_parts:
            m.load_state_dict(state_dict, strict=False)


class DCPCheckpointManager(_ResumeState):
    """torch.distributed.checkpoint manager for the torch-native trainer.

    Layout: ``<save_checkpointdir>/step-<N>/`` DCP shards, a
    ``checkpoint_meta.json`` sidecar (same schema as the DeepSpeed manager's)
    and one ``rng_rank_<k>.json`` per rank (training/rng_state.py).

    Hook contract (PeriodicCheckpointer/BestCheckpointer TORCHTITAN branches):
    ``save(curr_step, last_step=False)`` -- gated internally on ``save_period``
    -- and ``close()``. Resume goes through ``load()`` (called by
    ``helpers.resume_model_state``), which restores every registered Stateful
    in place and returns ``(loaded_step, checkpoint_meta)``.

    A save is written to ``tmp-step-<N>`` and renamed to ``step-<N>`` when every
    rank has written its part, so a ``step-<N>`` directory is a whole checkpoint.
    A resume takes the newest checkpoint that passes the file checks of
    ``_unusable_reason`` (the same one on every rank) and skips, with a warning,
    one that was cut short or damaged later. A checkpoint that does not fit this
    run -- other keys or shapes, another world size, a changed resume contract --
    is an error, never a reason to fall back.

    The tensors are stored reshard-safely (model state is sharded DTensors,
    ``get_optimizer_state_dict`` flattens optimizer state to FQN keys), which a
    model-only load through ``pretrained_checkpointdir`` can use on any world
    size. A resume cannot: the data order and each rank's random streams belong
    to the world size that wrote the checkpoint.
    """

    def __init__(
        self,
        model_parts: Optional[List[torch.nn.Module]] = None,
        optimizers: Optional[Stateful] = None,
        lr_schedulers: Optional[Stateful] = None,
        states: Optional[Dict[str, Any]] = None,
        save_checkpointdir: Union[str, Path] = None,
        save_period: int = 1,
        keep_latest_k: int = 0,
        resume_checkpointdir: Optional[Union[str, Path]] = None,
        pretrained_checkpointdir: Optional[Union[str, Path]] = None,
        load_optimizer: Optional[bool] = None,
        # eval-time trainers (TestTrainer/Inferencer) instantiate checkpoint
        # managers with a single `model=` kwarg -- accept it as an alias
        model: Optional[torch.nn.Module] = None,
        # objects whose random generators a checkpoint keeps, by name
        # (training/rng_state.py); None -> the model parts
        rng_roots: Optional[Dict[str, Any]] = None,
    ):
        if resume_checkpointdir is not None and pretrained_checkpointdir is not None:
            # A chained fine-tuning run carries both: every link points at the run's
            # own checkpoint dir to resume, and the first link, which finds nothing
            # there, starts from the pretrained weights. Once a checkpoint exists the
            # resume wins (weights, optimizer, schedulers, counters).
            if self._checkpoint_steps(Path(resume_checkpointdir)):
                logger.info(
                    "[DCPCheckpointManager] resuming from %s; the pretrained checkpoint %s "
                    "is ignored", resume_checkpointdir, pretrained_checkpointdir,
                )
                pretrained_checkpointdir = None
            else:
                logger.info(
                    "[DCPCheckpointManager] no checkpoint under %s yet; starting from the "
                    "pretrained checkpoint %s", resume_checkpointdir, pretrained_checkpointdir,
                )
                resume_checkpointdir = None
        if model_parts is None:
            if model is None:
                raise ValueError("DCPCheckpointManager requires model_parts (or model=).")
            model_parts = [model]

        # a plain list: hydra's instantiate can hand over a ListConfig, which the walk
        # for random generators (rng_roots below) does not enter
        model_parts = list(model_parts)
        self.model_parts = model_parts
        self.states: Dict[str, Any] = {MODEL: ModelWrapper(model_parts)}
        if optimizers is not None:
            self.states[OPTIMIZER] = optimizers
        if lr_schedulers is not None:
            self.states[LR_SCHEDULER] = lr_schedulers
        if states:
            overlap = set(states) & set(self.states)
            if overlap:
                raise ValueError(f"Duplicate checkpoint state keys: {sorted(overlap)}")
            self.states.update(states)

        self.save_checkpointdir = Path(save_checkpointdir)
        self.save_period = int(save_period)
        self.keep_latest_k = int(keep_latest_k)
        self.resume_checkpointdir = (
            Path(resume_checkpointdir) if resume_checkpointdir else None
        )
        self.pretrained_checkpointdir = (
            Path(pretrained_checkpointdir) if pretrained_checkpointdir else None
        )
        # default mirrors the DeepSpeed manager: load optimizer state only when resuming
        self.load_optimizer = (
            load_optimizer
            if load_optimizer is not None
            else self.resume_checkpointdir is not None
        )
        self._last_saved_step: Optional[int] = None
        self.rng_roots: Dict[str, Any] = (
            dict(rng_roots) if rng_roots is not None else {"model": self.model_parts}
        )

    # ------------------------------------------------------------- helpers --
    @staticmethod
    def _checkpoint_steps(ckpt_dir: Path) -> List[int]:
        """Completed checkpoint steps in a directory (require DCP .metadata)."""
        steps = []
        for p in ckpt_dir.glob("step-*"):
            if (p / ".metadata").exists():
                try:
                    steps.append(int(p.name.split("-")[1]))
                except (IndexError, ValueError):
                    continue
        return sorted(steps)

    def _checkpoint_id(self, step: int, folder: Optional[Path] = None) -> str:
        return str((folder or self.save_checkpointdir) / f"step-{step}")

    def _flattened_sd(self, include_optimizer: bool = True) -> Dict[str, Any]:
        """Model keys flattened to top level; everything else nested Stateful."""
        sd = {
            k: v
            for k, v in self.states.items()
            if k != MODEL and (include_optimizer or k != OPTIMIZER)
        }
        sd.update(self.states[MODEL].state_dict())
        return sd

    def _load_planner(self, sd: Dict[str, Any], checkpoint_id: str):
        """Compare the keys this load expects with the keys the checkpoint holds.

        Optimizer state exists only for parameters that have received a
        gradient by save time; a fresh optimizer at load time is initialized
        for EVERY parameter first (torch's ``_init_optim_state``), so DCP would
        demand ``optimizer.state.<param>.*`` for parameters the saved run never
        updated and abort. Those entries are not read, and are set to zero here:
        the saved run held no state for them, and zeros (moments and step count)
        are the state Adam and AdamW create at a parameter's first gradient. So
        the first update of such a parameter is the one the saved run would have
        made, and nothing stays of what the fresh optimizer's set-up step, or a
        failed read of a newer checkpoint, wrote there. Every other missing key
        is an error.
        """
        from torch.distributed.checkpoint._nested_dict import flatten_state_dict
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

        plain = {k: (v.state_dict() if isinstance(v, Stateful) else v) for k, v in sd.items()}
        expected, _ = flatten_state_dict(plain)
        held = dcp.FileSystemReader(checkpoint_id).read_metadata().state_dict_metadata
        # a tensor of another shape is another architecture: an error here, with the
        # names, and not a failure halfway through the read
        reshaped = [
            f"{k}: checkpoint {tuple(held[k].size)}, this run {tuple(v.shape)}"
            for k, v in expected.items()
            if isinstance(v, torch.Tensor)
            and getattr(held.get(k), "size", None) is not None
            and tuple(held[k].size) != tuple(v.shape)
        ]
        if reshaped:
            raise RuntimeError(
                f"checkpoint {checkpoint_id} is incompatible with this run: {len(reshaped)} "
                f"tensor(s) have another shape: {reshaped[:20]}{' ...' if len(reshaped) > 20 else ''}"
            )
        missing = sorted(k for k in expected if k not in held)
        if not missing:
            return None
        prefix = f"{OPTIMIZER}.state."
        # lineage keys the trainer emits as None until a validation improves;
        # older checkpoints were written without them
        optional = {f"{TRAIN_STATE}.best_metric_epoch", f"{TRAIN_STATE}.best_metric_iter"}
        other = [k for k in missing if not k.startswith(prefix) and k not in optional]
        if other:
            raise RuntimeError(
                f"checkpoint {checkpoint_id} lacks {len(other)} required key(s): "
                f"{other[:20]}{' ...' if len(other) > 20 else ''}"
            )
        params = sorted({k[len(prefix):].rsplit(".", 1)[0] for k in missing if k.startswith(prefix)})
        # no gradient yet means no state at all: part of a parameter's state is damage
        saved_params = {k[len(prefix):].rsplit(".", 1)[0] for k in held if k.startswith(prefix)}
        partial = [p for p in params if p in saved_params]
        if partial:
            raise RuntimeError(
                f"checkpoint {checkpoint_id} holds only part of the optimizer state of "
                f"{len(partial)} parameter(s): {partial[:20]}{' ...' if len(partial) > 20 else ''}"
            )
        if params:
            for k in missing:
                # the tensors of the state dict are the optimizer's own
                if k.startswith(prefix) and isinstance(expected[k], torch.Tensor):
                    expected[k].zero_()
            logger.warning(
                f"[DCPCheckpointManager] {checkpoint_id} holds no optimizer state for "
                f"{len(params)} parameter(s) that never received a gradient before the save; "
                f"they resume with zero optimizer state: {params}"
            )
        skipped = sorted(set(missing) & optional)
        if skipped:
            logger.info(f"[DCPCheckpointManager] {checkpoint_id} predates lineage key(s) {skipped}; left unset")
        return DefaultLoadPlanner(allow_partial_load=True)

    def _build_metadata(self, curr_step: int) -> Dict[str, Any]:
        trainer = self.states.get(TRAIN_STATE, None)
        if trainer is None:
            return default_metadata(reason="no train_state registered")
        live_cfg = getattr(trainer, "cfg", None)
        return build_metadata(
            model=self.model_parts[0],
            cfg=getattr(trainer, "pristine_cfg", live_cfg or {}),
            epoch=getattr(trainer, "_epoch", None),
            iter_=curr_step,
            best_loss=getattr(trainer, "best_metric", None),
            trainer_state=trainer.state_dict(),
            # the resolved (frozen) vocab lives in the live config, not the pristine copy
            channel_vocab=(
                OmegaConf.select(live_cfg, "datasets.preprocessor.channel_vocab")
                if isinstance(live_cfg, DictConfig) else None
            ),
        )

    def _should_save(self, curr_step: int, force: bool) -> bool:
        if curr_step == self._last_saved_step:
            return False  # after_epoch + after_train at the same step, or the resumed step
        if force:
            return True
        # curr_step > 0: PeriodicCheckpointer.at_step_boundary probes at iter 0 of a fresh run
        return curr_step > 0 and self.save_period > 0 and curr_step % self.save_period == 0

    def _purge_stale(self) -> None:
        """Rank 0: keep the ``keep_latest_k`` newest usable checkpoints up to the step just saved.

        A directory that fails the file checks does not count as one of the k, and is
        left alone while it is newer than the oldest one kept: a wrong verdict then
        costs disk space, never a checkpoint. Everything older is removed.
        """
        if self.keep_latest_k <= 0 or not is_main_process():
            return
        kept = 0
        for step in reversed(self._checkpoint_steps(self.save_checkpointdir)):
            if step > self._last_saved_step:
                continue  # left by an earlier, longer run of this directory; replaced when reached
            path = Path(self._checkpoint_id(step))
            if kept >= self.keep_latest_k:
                shutil.rmtree(path, ignore_errors=True)
                logger.info(f"[DCPCheckpointManager] purged stale checkpoint step-{step}")
            elif step == self._last_saved_step or self._unusable_reason(path) is None:
                kept += 1

    @staticmethod
    def _unusable_reason(path: Path, full_resume: bool = True) -> Optional[str]:
        """Why the checkpoint in ``path`` cannot be loaded, or None. Reads no tensor data.

        Checked: no ``UNUSABLE`` marker; the DCP ``.metadata`` parses; every shard it
        names is there and at least as long as the tensors placed in it; the sidecar
        parses; for a resume, every rank's random-number state reads and validates.
        A checkpoint whose ``.metadata`` holds ``FORMAT_KEY`` must have its sidecar and
        its random-number states; one without the key predates them, and passes without.
        """
        try:
            marker = path / UNUSABLE_MARKER
            if marker.exists():
                return f"marked {UNUSABLE_MARKER}: {marker.read_text(encoding='utf-8').strip()}"
            metadata = dcp.FileSystemReader(str(path)).read_metadata()
            if not metadata.state_dict_metadata:
                return ".metadata lists no state"
            needed: Dict[str, int] = {}
            for info in (metadata.storage_data or {}).values():
                needed[info.relative_path] = max(needed.get(info.relative_path, 0), info.offset + info.length)
            for name, size in sorted(needed.items()):
                shard = path / name
                if not shard.is_file():
                    return f"shard {name} is missing"
                if shard.stat().st_size < size:
                    return f"shard {name} holds {shard.stat().st_size} of {size} bytes"
            current_format = FORMAT_KEY in metadata.state_dict_metadata
            sidecar = path / CHECKPOINT_META_FILENAME
            if not sidecar.is_file():
                return f"{CHECKPOINT_META_FILENAME} is missing" if current_format else None
            meta = read_metadata_json(sidecar)
            if not isinstance(meta, dict):
                return f"{CHECKPOINT_META_FILENAME} is not a JSON object"
            if current_format and not meta.get("rng_ranks"):
                return f"{CHECKPOINT_META_FILENAME} does not say how many ranks saved a random-number state"
            if full_resume:
                for rank in range(int(meta.get("rng_ranks") or 0)):
                    rng_state.read_rng_state(path / rng_state.rng_file(rank))
        except Exception as e:  # noqa: BLE001 -- any failure to read it makes it unusable
            return f"{type(e).__name__}: {e}"
        return None

    def _choose_step(self, ckpt_dir: Path, candidates: List[int], full_resume: bool) -> int:
        """Collective: the newest usable step of ``candidates``, the same on every rank.

        Rank 0 checks them newest first and the ranks take its choice, so no rank can
        load another step than the rest. Raises when none is usable: a directory that
        holds checkpoints never turns into a fresh start.
        """
        chosen, skipped = -1, []
        if is_main_process():
            for step in sorted(candidates, reverse=True):
                reason = self._unusable_reason(Path(self._checkpoint_id(step, folder=ckpt_dir)), full_resume)
                if reason is None:
                    chosen = step
                    break
                skipped.append(f"step-{step}: {reason}")
                logger.warning(f"[DCPCheckpointManager] skipping unusable checkpoint step-{step} in {ckpt_dir}: {reason}")
        flag = torch.tensor([chosen], dtype=torch.int64, device=_collective_device())
        chosen = int(gather_and_reduce(flag, "max").item())
        if chosen < 0:
            raise RuntimeError(
                f"No usable checkpoint among step(s) {sorted(candidates)} in {ckpt_dir}"
                + (": " + "; ".join(skipped) if skipped else " (rank 0 logs the reasons)")
            )
        if skipped:
            logger.warning(f"[DCPCheckpointManager] falling back to step-{chosen} in {ckpt_dir}")
        return chosen

    # ---------------------------------------------------------------- save --
    def save(self, curr_step: int, last_step: bool = False, force: bool = False) -> bool:
        """Collective. Saves when ``curr_step`` hits the period, or on
        ``last_step`` / ``force`` (wall-clock trigger). Never saves the same
        step twice.

        Everything is written to ``tmp-step-<N>`` and that directory is renamed to
        ``step-<N>`` once every rank has written its part: a save that fails or is
        killed publishes nothing and leaves the earlier checkpoints as they were.
        """
        if not self._should_save(curr_step, force=last_step or force):
            return False
        t0 = time.monotonic()
        final = Path(self._checkpoint_id(curr_step))
        staging = final.with_name(STAGING_PREFIX + final.name)

        def prepare():
            rng = rng_state.capture_rng_state(self.rng_roots)  # first: nothing below may draw before it
            if is_main_process():
                self.save_checkpointdir.mkdir(parents=True, exist_ok=True)
                for leftover in self.save_checkpointdir.glob(f"{STAGING_PREFIX}*step-*"):
                    shutil.rmtree(leftover)  # a save that did not finish
            return rng

        def publish():
            if not is_main_process():
                return
            metadata = self._build_metadata(curr_step)
            metadata["rng_ranks"] = get_world_size()
            metadata["resume_contract"] = self.resume_contract
            write_metadata_json(staging / CHECKPOINT_META_FILENAME, metadata)
            if final.exists():
                # An older copy of this step (damaged, or from a run that was resumed
                # before it): it leaves in one rename, so its completion marker is never
                # seen beside half-removed or new files.
                replaced = final.with_name(f"{STAGING_PREFIX}replaced-{final.name}")
                os.replace(final, replaced)
                os.replace(staging, final)
                shutil.rmtree(replaced, ignore_errors=True)
            else:
                os.replace(staging, final)
            self._record_progress(self.save_checkpointdir, curr_step)

        rng = self._on_every_rank("preparing the save", prepare)
        state_dict = self._flattened_sd()
        state_dict[FORMAT_KEY] = FORMAT_VERSION
        try:
            dcp.save(state_dict, checkpoint_id=str(staging))
        except CheckpointException as e:  # a BaseException, raised on every rank
            raise RuntimeError(f"saving checkpoint step-{curr_step} failed: {e}") from e
        self._on_every_rank(
            "writing its random-number state",
            lambda: rng_state.write_rng_state(staging / rng_state.rng_file(process_rank()), rng),
        )
        self._on_every_rank("publishing the checkpoint", publish)
        self._last_saved_step = curr_step
        self._purge_stale()
        barrier()
        # the save duration is what you subtract from the job time limit when
        # choosing PeriodicCheckpointer.time_interval -- make it visible
        logger.info(
            f"[DCPCheckpointManager] saved checkpoint at step {curr_step} "
            f"in {time.monotonic() - t0:.1f}s"
        )
        return True

    # ---------------------------------------------------------------- load --
    def load(self, step: Optional[int] = None):
        """Restore states in place. Returns ``(loaded_step, checkpoint_meta)``.

        - ``resume_checkpointdir`` -> full restore (model/optim/schedulers/
          train_state; optimizer skipped when ``load_optimizer=False``)
        - ``pretrained_checkpointdir`` -> model weights only
        - neither -> ``(None, None)``
        """
        if self.resume_checkpointdir is not None:
            return self._load(
                self.resume_checkpointdir,
                step=step,
                model_only=False,
                include_optimizer=self.load_optimizer,
            )
        if self.pretrained_checkpointdir is not None:
            return self._load(self.pretrained_checkpointdir, step=step, model_only=True)
        return None, None

    def load_for_eval(self, job_type: str):
        """Model-weights-only load for TestTrainer / Inferencer."""
        if self.resume_checkpointdir is not None:
            raise ValueError(
                f"job_type={job_type!r} loads model weights only -- use "
                "`pretrained_checkpointdir`, not `resume_checkpointdir`."
            )
        if self.pretrained_checkpointdir is None:
            raise ValueError("load_for_eval requires `pretrained_checkpointdir`.")
        # return the sidecar dict only, matching CheckpointManager.load_for_eval
        _, checkpoint_meta = self._load(
            self.pretrained_checkpointdir, step=None, model_only=True
        )
        return checkpoint_meta

    def _load(
        self,
        ckpt_dir: Path,
        step: Optional[int],
        model_only: bool,
        include_optimizer: bool = True,
    ):
        steps = self._checkpoint_steps(ckpt_dir)
        if not steps:
            return None, None
        if step is not None and step not in steps:
            raise ValueError(
                f"Requested checkpoint step {step} not found in {ckpt_dir} "
                f"(available: {steps})."
            )
        if step is None and not model_only:
            candidates = steps  # a resume falls back to the newest usable checkpoint
        else:
            # a named step, or the weights for a warm start or an evaluation: that
            # checkpoint or an error, never a silent substitute
            candidates = [steps[-1] if step is None else step]

        while True:
            step = self._choose_step(ckpt_dir, candidates, full_resume=not model_only)
            checkpoint_id = self._checkpoint_id(step, folder=ckpt_dir)
            # everything that can refuse this checkpoint runs before anything is loaded
            meta, saved_rng, sd, planner = self._on_every_rank(
                "checking the checkpoint",
                lambda: self._plan_load(checkpoint_id, model_only, include_optimizer),
            )
            try:
                dcp.load(sd, checkpoint_id=checkpoint_id, planner=planner)
                break
            except CheckpointException as e:  # a BaseException, raised on every rank; args[0] names the DCP phase
                if not (e.args and e.args[0] == "read"):
                    raise RuntimeError(f"checkpoint {checkpoint_id} is incompatible with this run: {e}") from e
                if model_only:
                    raise RuntimeError(f"The tensor data of checkpoint {checkpoint_id} could not be read.\n{e}") from e
                # It passed the file checks but its data does not read. Mark it, and go
                # back to the checkpoint before it. The failed read wrote some tensors of
                # this run in place; the next load overwrites every tensor its checkpoint
                # holds and zeroes the optimizer entries it does not (_load_planner), and
                # any other missing tensor refuses the checkpoint, so nothing of it stays.
                _mark_unusable(checkpoint_id, "its tensor data could not be read")
                candidates = [s for s in candidates if s < step]
                if not candidates:
                    raise RuntimeError(
                        f"The tensor data of checkpoint {checkpoint_id} could not be read and "
                        f"{ckpt_dir} holds no earlier checkpoint to fall back to.\n{e}"
                    ) from e
                logger.warning(
                    f"[DCPCheckpointManager] the tensor data of {checkpoint_id} could not be read; "
                    f"marked it {UNUSABLE_MARKER} and falling back to an earlier checkpoint"
                )
        # DCP cannot route the flattened model keys back through a Stateful --
        # route them manually (torchtitan does the same).
        self.states[MODEL].load_state_dict(sd)
        if not model_only:
            # resumed state IS the last saved state: the first step boundary of
            # the resumed run must not re-save (and re-write) this step dir
            self._last_saved_step = step
            self._pending_rng_state = saved_rng

        logger.info(
            f"[DCPCheckpointManager] loaded checkpoint step-{step} from {ckpt_dir} "
            f"(model_only={model_only})"
        )
        return step, meta

    def _plan_load(self, checkpoint_id: str, model_only: bool, include_optimizer: bool):
        """Rank-local, reads no tensor data: the sidecar, this rank's saved random-number
        state (resume only), the state dict to load into and its planner. Raises when
        this run cannot load the checkpoint."""
        meta = read_metadata_json(Path(checkpoint_id) / CHECKPOINT_META_FILENAME, allow_missing=True)
        if not model_only:
            saved_rng = self._resume_rng_state(meta, checkpoint_id)
            sd = self._flattened_sd(include_optimizer=include_optimizer)
            return meta, saved_rng, sd, self._load_planner(sd, checkpoint_id)
        sd = self.states[MODEL].state_dict()
        # A pretrained (model-only) load tolerates architecture drift: tensors the checkpoint
        # lacks, or holds at another shape, keep their fresh initialization. DCP writes into the
        # destination tensors in place, so such keys must leave the request before dcp.load;
        # the shape-changing case in practice is the sincos position buffer when a model
        # trained at one cube size is fine-tuned at another. Resume loads stay strict.
        held = dcp.FileSystemReader(checkpoint_id).read_metadata().state_dict_metadata
        dropped = []
        for k in list(sd.keys()):
            m = held.get(k)
            ck_shape = tuple(getattr(m, "size", ())) if m is not None else None
            if m is None or (hasattr(sd[k], "shape") and ck_shape != tuple(sd[k].shape)):
                dropped.append((k, tuple(sd[k].shape) if hasattr(sd[k], "shape") else None, ck_shape))
                del sd[k]
        if dropped:
            logger.warning(
                "[DCPCheckpointManager] pretrained load keeps the fresh initialization of %d tensor(s) "
                "(missing from the checkpoint or of another shape):\n%s",
                len(dropped),
                "\n".join(f"  - {k}: model {ms} vs checkpoint {cs}" for k, ms, cs in dropped[:20]),
            )
        return meta, None, sd, None

    def close(self) -> None:
        # slot for async_save draining if/when async checkpointing lands
        pass
