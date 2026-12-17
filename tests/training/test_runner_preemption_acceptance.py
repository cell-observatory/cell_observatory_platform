"""Real driver stop handling with a synthetic Ray session; no cluster services."""

import os
import signal
import time

import pytest
from omegaconf import OmegaConf

from cell_observatory_platform.training import runner


@pytest.mark.parametrize("completed", [False, True])
def test_driver_waits_for_signal_request_and_returns_saved_stop_status(tmp_path, monkeypatch, completed):
    cfg = OmegaConf.create({"paths": {"outdir": str(tmp_path)},
                            "job_type": "train", "run_type": "single_run"})
    monkeypatch.setenv("LSB_JOBID", "101")
    monkeypatch.setattr(runner, "initialize_session", lambda cfg: None)

    def session(cfg):
        os.kill(os.getpid(), signal.SIGUSR2)
        deadline = time.monotonic() + 3
        while not (tmp_path / "STOP_REQUESTED").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (tmp_path / "STOP_REQUESTED").is_file(), "driver lost the walltime warning"
        # The worker has now completed its safe save. Completion wins when the
        # request arrived at the end of the final epoch.
        (tmp_path / "TRAINING_PREEMPTED").write_text('{"iter": 12, "epoch": 1}\n')
        if completed:
            (tmp_path / "TRAINING_DONE").write_text('{"iter": 12, "epoch": 1}\n')

    monkeypatch.setattr(runner, "run_session", session)
    previous = signal.signal(signal.SIGUSR2, lambda signum, frame: None)
    try:
        # The no-op above makes the original-code negative test fail by
        # assertion instead of terminating pytest. The real driver replaces it.
        with pytest.raises(SystemExit) as result:
            runner.main.__wrapped__(cfg)
        assert result.value.code == (0 if completed else 75)
    finally:
        signal.signal(signal.SIGUSR2, previous)


def test_lsf_driver_keeps_warning_received_before_python_start(tmp_path, monkeypatch):
    cfg = OmegaConf.create({"paths": {"outdir": str(tmp_path)},
                            "job_type": "train", "run_type": "single_run"})
    monkeypatch.setenv("LSB_JOBID", "102")
    marker = tmp_path / "STOP_REQUESTED"
    marker.write_text("warning received by wrapper during startup\n")
    monkeypatch.setattr(runner, "initialize_session", lambda cfg: None)

    def session(cfg):
        assert marker.read_text() == "warning received by wrapper during startup\n"
        (tmp_path / "TRAINING_PREEMPTED").write_text('{"iter": 3, "epoch": 0}\n')
        # Let the driver's daemon finish before restoring its signal handler.
        os.kill(os.getpid(), signal.SIGUSR2)
        time.sleep(0.6)

    monkeypatch.setattr(runner, "run_session", session)
    previous = signal.signal(signal.SIGUSR2, lambda signum, frame: None)
    try:
        with pytest.raises(SystemExit) as result:
            runner.main.__wrapped__(cfg)
        assert result.value.code == 75
    finally:
        signal.signal(signal.SIGUSR2, previous)
