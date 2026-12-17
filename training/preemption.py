"""Cooperative stop of a training run at a step boundary.

A job that nears its run limit has to save and leave so the next job of the chain can
resume (LSF sends SIGUSR2 ``clusters.runlimit_warning_minutes`` ahead of the limit). A
signal handler must not write a distributed checkpoint, and the training ranks are
worker processes that install no handler. So the request is a file,
``<outdir>/STOP_REQUESTED``: the job wrapper's trap creates it, or the driver does after
its handler set a flag (``install_stop_signal_handler``).

Every rank looks for the file at each step boundary and the ranks agree, in one
all_reduce, before any of them acts: all save the same completed step and all leave.
The trainer then writes ``<outdir>/TRAINING_PREEMPTED``, never ``TRAINING_DONE``, and the
driver exits with ``PREEMPTED_EXIT_CODE``, which the chain reads as "resume me".

Under LSF the job wrapper removes both markers once, when the job starts
(cluster/chain_lib.sh); the driver removes them only for a run without a wrapper.
"""

import logging
import signal
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Union

import torch
import torch.distributed as dist
from omegaconf import DictConfig

from cell_observatory_platform.utils.context import (
    gather_and_reduce,
    is_main_process,
    is_torch_dist_initialized,
)

logger = logging.getLogger(__name__)

STOP_REQUEST_MARKER = "STOP_REQUESTED"
PREEMPTED_MARKER = "TRAINING_PREEMPTED"
PREEMPTED_EXIT_CODE = 75  # EX_TEMPFAIL: not done, try again; cluster/chain_lib.sh reads it


class StopRequest:
    """Whether a stop was requested for the run in ``outdir``, agreed across ranks."""

    def __init__(
        self,
        outdir: Union[str, Path],
        poll_interval_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,  # injectable for tests
    ):
        self.marker = Path(outdir) / STOP_REQUEST_MARKER
        self.poll_interval_s = float(poll_interval_s)
        self._clock = clock
        self._next_poll = clock()
        self._seen = False

    def seen(self) -> bool:
        """This rank's view. Looks at the file at most once per ``poll_interval_s``."""
        if not self._seen and self._clock() >= self._next_poll:
            self._next_poll = self._clock() + self.poll_interval_s
            self._seen = self.marker.exists()
        return self._seen

    def agreed(self) -> bool:
        """Collective: True on every rank as soon as any rank has seen the request.

        Every rank must call it at the same point of the step loop. Ranks poll at
        different moments, so without the agreement one could save and leave while the
        others start the next step and wait for it in a collective.
        """
        nccl = is_torch_dist_initialized() and dist.get_backend() == "nccl"
        device = torch.device("cuda", torch.cuda.current_device()) if nccl else torch.device("cpu")
        flag = torch.tensor([float(self.seen())], device=device)
        return bool(gather_and_reduce(flag, "max").item())


def request_stop(outdir: Union[str, Path], reason: str = "") -> Optional[Path]:
    """Create ``<outdir>/STOP_REQUESTED``. Never raises: it runs on the way out of a job."""
    try:
        marker = Path(outdir) / STOP_REQUEST_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        tmp = marker.with_name(marker.name + ".tmp")
        tmp.write_text(f"{reason}\n", encoding="utf-8")
        tmp.replace(marker)
        return marker
    except OSError as e:
        logger.warning(f"could not write {STOP_REQUEST_MARKER} in {outdir}: {e}")
        return None


def clear_stop_request(outdir: Union[str, Path]) -> None:
    """Remove the markers an earlier run in ``outdir`` left. For a run without a job
    wrapper only: the wrapper removes them itself and may already have a new request."""
    for name in (STOP_REQUEST_MARKER, PREEMPTED_MARKER):
        try:
            (Path(outdir) / name).unlink()
        except OSError:
            pass  # not there


def driver_exit_code(outdir: Union[str, Path]) -> int:
    """Exit code of a training driver whose session returned without an error: 0, or
    ``PREEMPTED_EXIT_CODE`` when the run saved and stopped on request, unfinished."""
    from cell_observatory_platform.training.helpers import TRAINING_DONE_MARKER

    outdir = Path(outdir)
    preempted = (outdir / PREEMPTED_MARKER).exists() and not (outdir / TRAINING_DONE_MARKER).exists()
    return PREEMPTED_EXIT_CODE if preempted else 0


def install_stop_signal_handler(outdir: Union[str, Path], signals=(signal.SIGUSR2,)) -> None:
    """Driver, main thread: turn the given signals into a stop request for the run.

    The handler only sets a flag. A daemon thread sees the flag and writes the file,
    which the ranks pick up at their next step boundary.
    """
    received = []

    def handler(signum, frame):  # noqa: ARG001 -- flag only: no I/O, no locks
        received.append(signum)

    def watch():
        while not received:
            time.sleep(0.5)
        request_stop(outdir, reason=f"signal {received[0]} received by the driver")

    for signum in signals:
        signal.signal(signum, handler)
    threading.Thread(target=watch, name="stop-request-watcher", daemon=True).start()


def write_training_preempted(config: DictConfig, iter: int, epoch: int) -> Optional[Path]:
    """Write ``<outdir>/TRAINING_PREEMPTED``: the run saved and stopped on request, unfinished.

    Rank 0 only, never raises. The counterpart of ``helpers.write_training_done``; the two
    markers never describe the same state, and only TRAINING_DONE ends a job chain.
    """
    outdir = config.paths.get("outdir", None) if "paths" in config else None
    if not outdir or not is_main_process():
        return None
    try:
        marker = Path(outdir) / PREEMPTED_MARKER
        tmp = marker.with_name(marker.name + ".tmp")
        tmp.write_text(f'{{"iter": {int(iter)}, "epoch": {int(epoch)}, "time": {time.time()}}}\n', encoding="utf-8")
        tmp.replace(marker)
        logger.info(f"[Trainer] stopped on request at iter {iter}; wrote {marker}")
        return marker
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Trainer] could not write {PREEMPTED_MARKER} in {outdir}: {e}")
        return None
