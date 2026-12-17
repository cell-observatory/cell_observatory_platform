"""Persisted chain guards, exercised with synthetic links and a fake follower."""

import os
import subprocess
import time
from pathlib import Path

import pytest

CHAIN_LIB = Path(__file__).resolve().parents[2] / "cluster" / "chain_lib.sh"
SAVED_STOP = 'printf \'{"iter": 100, "epoch": 1}\\n\' > "$2/TRAINING_PREEMPTED"; exit 75'


@pytest.fixture
def chain(tmp_path):
    outdir = tmp_path / "run"
    (outdir / "checkpoints").mkdir(parents=True)
    (outdir / "chain_resubmit.sh").write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s %s\\n" "$PARENT_JOBID" "$CHAIN_REMAINING" >> "$(dirname "$0")/followers"\n'
    )
    return outdir


def _link(outdir, job, body="echo body-ran", **env):
    return subprocess.run(
        ["bash", "-c", 'source "$1"; chain_job_start "$2"; ' + body,
         "chain-test", str(CHAIN_LIB), str(outdir)],
        env={"PATH": os.environ["PATH"], "LSB_JOBID": str(job), "CHAIN_REMAINING": "3",
             "CHAIN_MIN_RUNTIME": "0", **env},
        capture_output=True, text=True, timeout=10,
    )


def _progress(outdir, step):
    (outdir / "checkpoints" / "TRAINING_PROGRESS").write_text(f"{step} 1\n")


def _followers(outdir):
    path = outdir / "followers"
    return path.read_text().splitlines() if path.exists() else []


def test_saved_preemption_bypasses_short_runtime_and_consumes_markers(chain):
    (chain / "STOP_REQUESTED").touch()
    _progress(chain, 100)
    assert _link(chain, 101, SAVED_STOP).returncode == 75
    (chain / "STOP_REQUESTED").touch()
    result = _link(chain, 102, CHAIN_MIN_RUNTIME="1200", CHAIN_REMAINING="2")
    assert result.returncode == 0, result.stderr
    assert "body-ran" in result.stdout
    assert not (chain / "STOP_REQUESTED").exists()
    assert not (chain / "TRAINING_PREEMPTED").exists()
    assert _followers(chain) == ["101 2", "102 1"]


@pytest.mark.parametrize("rc,marker", [(1, "saved"), (75, None), (75, ""), (75, "directory")])
def test_fast_crash_cannot_claim_saved_preemption(chain, rc, marker):
    assert _link(chain, 101, f"exit {rc}").returncode == rc
    if marker == "directory":
        (chain / "TRAINING_PREEMPTED").mkdir()
    elif marker is not None:
        (chain / "TRAINING_PREEMPTED").write_text(marker)
    result = _link(chain, 102, CHAIN_MIN_RUNTIME="1200")
    assert result.returncode == 1
    assert "CHAIN_MIN_RUNTIME=1200" in result.stderr
    assert "body-ran" not in result.stdout
    assert _followers(chain) == ["101 2"]


def test_two_saved_links_without_progress_stop_at_default_bound(chain):
    _progress(chain, 100)
    assert _link(chain, 101, SAVED_STOP).returncode == 75
    assert _link(chain, 102, SAVED_STOP, CHAIN_MIN_RUNTIME="1200").returncode == 75
    result = _link(chain, 103, CHAIN_MIN_RUNTIME="1200")
    assert result.returncode == 1
    assert "2 consecutive links" in result.stderr
    assert "body-ran" not in result.stdout
    assert len(_followers(chain)) == 2


def test_published_optimizer_progress_resets_consecutive_stalls(chain):
    _progress(chain, 100)
    assert _link(chain, 101, SAVED_STOP).returncode == 75
    assert _link(chain, 102, SAVED_STOP).returncode == 75
    _progress(chain, 101)
    assert _link(chain, 103, SAVED_STOP).returncode == 75
    assert (chain / "chain_state").read_text().split()[2:] == ["101", "0"]
    assert _link(chain, 104, SAVED_STOP).returncode == 75
    assert _link(chain, 105).returncode == 1
    assert len(_followers(chain)) == 4


@pytest.mark.parametrize("marker", [None, "invalid", "90 7", "100 999", "999999999999999999999999"])
def test_missing_regressed_or_invalid_progress_never_resets_high_water(chain, marker):
    _progress(chain, 100)
    assert _link(chain, 101, SAVED_STOP).returncode == 75
    progress = chain / "checkpoints" / "TRAINING_PROGRESS"
    progress.unlink()
    if marker is not None:
        progress.write_text(marker)
    # Staging directories and temporary marker files must not count as a save.
    (chain / "checkpoints" / "step_999.partial").mkdir()
    (chain / "checkpoints" / "TRAINING_PROGRESS.tmp").write_text("999 2\n")
    assert _link(chain, 102, SAVED_STOP).returncode == 75
    assert (chain / "chain_state").read_text().split()[2:] == ["100", "1"]
    _progress(chain, 100)
    result = _link(chain, 103)
    assert result.returncode == 1 and "2 consecutive links" in result.stderr


def test_stalled_link_limit_is_configurable(chain):
    assert _link(chain, 101).returncode == 0
    result = _link(chain, 102, CHAIN_MAX_STALLED_LINKS="1")
    assert result.returncode == 1 and "CHAIN_MAX_STALLED_LINKS=1" in result.stderr
    assert len(_followers(chain)) == 1


@pytest.mark.parametrize("name,value", [
    ("CHAIN_MAX_STALLED_LINKS", "0"), ("CHAIN_MAX_STALLED_LINKS", "-1"),
    ("CHAIN_MAX_STALLED_LINKS", "oops"), ("CHAIN_MIN_RUNTIME", "-1"),
    ("CHAIN_REMAINING", "999999999999999999999999"),
])
def test_invalid_limits_fail_before_submission(chain, name, value):
    result = _link(chain, 101, **{name: value})
    assert result.returncode == 1 and "invalid chain limits" in result.stderr
    assert not _followers(chain)


@pytest.mark.parametrize("stale_exit", [False, True])
def test_missing_exit_after_hard_kill_still_consumes_stall_budget(chain, stale_exit):
    # The start state is persisted before the held follower is submitted.
    result = _link(chain, 101, "kill -KILL $$")
    assert result.returncode == -9
    assert (chain / "chain_state").exists()
    assert not (chain / "chain_last_exit").exists()
    if stale_exit:
        (chain / "chain_last_exit").write_text("75 1 99\n")
        (chain / "TRAINING_PREEMPTED").write_text("old save\n")
    result = _link(chain, 102, "kill -KILL $$")
    assert result.returncode == -9, result.stderr
    assert "missing exit record for job 101" in result.stderr
    result = _link(chain, 103)
    assert result.returncode == 1 and "2 consecutive links" in result.stderr
    assert len(_followers(chain)) == 2


def test_unknown_short_link_cannot_use_stale_preemption_marker(chain):
    (chain / "chain_state").write_text(f"101 {int(time.time())} 0 0\n")
    (chain / "chain_last_exit").write_text("75 1 99\n")
    (chain / "TRAINING_PREEMPTED").write_text("old save\n")
    result = _link(chain, 102, CHAIN_MIN_RUNTIME="1200")
    assert result.returncode == 1
    assert "exit" in result.stderr and "unknown" in result.stderr
    assert not _followers(chain)


@pytest.mark.parametrize("name", ["chain_state", "chain_last_exit"])
def test_corrupt_chain_records_fail_closed(chain, name):
    (chain / name).write_text("partial record\n")
    result = _link(chain, 101)
    assert result.returncode == 1 and f"invalid {name}" in result.stderr
    assert not _followers(chain)


@pytest.mark.parametrize("marker", ["TRAINING_DONE", "CHAIN_STOP"])
def test_completion_and_stop_gates_preserve_markers_and_beat_guards(chain, marker):
    (chain / marker).write_text("done\n")
    (chain / "STOP_REQUESTED").write_text("previous stop\n")
    (chain / "TRAINING_PREEMPTED").write_text("previous save\n")
    (chain / "chain_state").write_text("invalid\n")
    result = _link(chain, 101)
    assert result.returncode == 0 and "body-ran" not in result.stdout
    assert (chain / marker).read_text() == "done\n"
    assert (chain / "STOP_REQUESTED").read_text() == "previous stop\n"
    assert (chain / "TRAINING_PREEMPTED").read_text() == "previous save\n"
    assert not _followers(chain)


def test_clean_preemption_does_not_extend_final_link(chain):
    assert _link(chain, 101, SAVED_STOP, CHAIN_REMAINING="0").returncode == 75
    assert not _followers(chain)
    assert (chain / "chain_last_exit").read_text().split()[0] == "75"
