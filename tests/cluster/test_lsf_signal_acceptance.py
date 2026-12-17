"""Run the real LSF wrapper with a synthetic task that requests a safe stop."""

import shutil
import sys

import pytest

from cell_observatory_platform.tests.cluster.test_launchers import (
    _assert_cleaned,
    _launch,
    fake_env,
)


def test_lsf_usr2_waits_for_task_checkpoint_before_cleanup(fake_env):
    fake_apptainer = fake_env["fake_dir"] / "bin" / "apptainer"
    text = fake_apptainer.read_text()
    original = 'FAKE_TASK) exit "$FAKE_TASK_RC" ;;'
    assert original in text
    replacement = r'''
  FAKE_TASK)
    kill -USR2 "$PPID"
    for _ in $(seq 100); do
        [ -f "$FAKE_OUT/STOP_REQUESTED" ] && break
        "$FAKE_REAL_SLEEP" 0.02
    done
    [ -f "$FAKE_OUT/STOP_REQUESTED" ] || exit 98
    # Saving is deliberately slower than the signal trap. Cleanup must wait.
    "$FAKE_REAL_SLEEP" 0.2
    touch "$FAKE_DIR/safe_checkpoint_saved"
    exit 75 ;;
'''
    # A baseline wrapper killed by USR2 leaves descendants holding its output
    # pipes. Bound those synthetic services so the negative test finishes.
    fake_apptainer.write_text(text.replace(original, replacement).replace("seq 1200", "seq 200"))
    result, calls, outdir = _launch(
        fake_env, "ray_lsf_cluster.sh", timeout=30,
        FAKE_OUT=str(fake_env["tmp"] / "out"),
    )
    assert result.returncode == 75, result.stderr[-3000:]
    assert (fake_env["fake_dir"] / "safe_checkpoint_saved").exists()
    assert (outdir / "STOP_REQUESTED").exists()
    assert not (outdir / "TRAINING_DONE").exists()
    assert (outdir / "chain_last_exit").read_text().split()[0] == "75"
    _assert_cleaned(fake_env, calls)


def _replace_task(fake_env, body):
    fake_apptainer = fake_env["fake_dir"] / "bin" / "apptainer"
    text = fake_apptainer.read_text()
    original = 'FAKE_TASK) exit "$FAKE_TASK_RC" ;;'
    assert original in text
    # Bound services even on a baseline failure that kills the wrapper.
    fake_apptainer.write_text(
        text.replace(original, "FAKE_TASK)\n" + body + "\n;;").replace("seq 1200", "seq 200")
    )


@pytest.mark.parametrize("rc", [0, 17, 75, 140])
def test_repeated_usr2_preserves_final_task_status_and_waits_for_save(fake_env, rc):
    _replace_task(fake_env, r'''
        for _ in 1 2 3; do
            kill -USR2 "$PPID"
            "$FAKE_REAL_SLEEP" 0.04
        done
        [ -f "$FAKE_OUT/STOP_REQUESTED" ] || exit 98
        "$FAKE_REAL_SLEEP" 0.2
        echo safe-checkpoint-saved >> "$FAKE_DIR/calls"
        printf '{"iter": 100, "epoch": 1}\n' > "$FAKE_OUT/TRAINING_PREEMPTED"
        exit "$FAKE_TASK_RC"
    ''')
    result, calls, outdir = _launch(
        fake_env, "ray_lsf_cluster.sh", timeout=30, FAKE_TASK_RC=str(rc),
        FAKE_OUT=str(fake_env["tmp"] / "out"),
    )
    assert result.returncode == rc, result.stderr[-3000:]
    assert (outdir / "chain_last_exit").read_text().split()[0] == str(rc)
    lines = calls.splitlines()
    saved = lines.index("safe-checkpoint-saved")
    for host in ("hostA", "hostB"):
        assert saved < lines.index(f"ray node stopped on {host}")
        assert saved < lines.index(f"database stopped on {host}")
    _assert_cleaned(fake_env, calls)


def test_job_wide_warning_keeps_ray_and_database_children_alive(fake_env):
    _replace_task(fake_env, r'''
        # The fake pg_isready succeeds immediately. Wait for both asynchronous
        # fake databases to publish their PIDs before testing signal survival.
        pid_files=("$FAKE_OUT/cleanup_head.pid" "$FAKE_OUT/ray_worker_0/cleanup_0.pid"
                   "$FAKE_DIR/database_hostA.pid" "$FAKE_DIR/database_hostB.pid")
        for _ in $(seq 100); do
            ready=1
            for pf in "${pid_files[@]}"; do [ -s "$pf" ] || ready=0; done
            [ "$ready" = 1 ] && break
            "$FAKE_REAL_SLEEP" 0.02
        done
        for pf in "${pid_files[@]}"; do
            [ -s "$pf" ] && kill -0 "$(cat "$pf")" || {
                echo "Service was not alive before warning: $pf" >&2; exit 96;
            }
        done
        # _launch creates a separate session: signal exactly this synthetic job.
        kill -USR2 0
        "$FAKE_REAL_SLEEP" 0.2
        [ -f "$FAKE_OUT/STOP_REQUESTED" ] || exit 98
        for pf in "${pid_files[@]}"; do
            kill -0 "$(cat "$pf")" || {
                echo "Service died after warning: $pf" >&2; exit 97;
            }
        done
        echo safe-checkpoint-saved >> "$FAKE_DIR/calls"
        exit 75
    ''')
    fake_apptainer = fake_env["fake_dir"] / "bin" / "apptainer"
    fake_apptainer.write_text(fake_apptainer.read_text().replace(
        "postgres)  # runs until pg_ctl stop or instance stop",
        'postgres) echo $$ > "$FAKE_DIR/database_$FAKE_HOST.pid"',
    ))
    result, calls, outdir = _launch(
        fake_env, "ray_lsf_cluster.sh", timeout=30, FAKE_OUT=str(fake_env["tmp"] / "out"),
    )
    assert result.returncode == 75, result.stderr
    assert (outdir / "chain_last_exit").read_text().split()[0] == "75"
    assert "safe-checkpoint-saved" in calls.splitlines()
    assert {"ray node stopped on hostA", "ray node stopped on hostB"} <= set(calls.splitlines())
    _assert_cleaned(fake_env, calls)


def test_driver_can_install_python_handler_after_inheriting_ignored_warning(fake_env):
    driver = fake_env["tmp"] / "driver.py"
    driver.write_text('''
import os
import signal
import time
from pathlib import Path

outdir = Path(os.environ["FAKE_OUT"])
seen = []
signal.signal(signal.SIGUSR2, lambda signum, frame: seen.append(signum))
os.kill(os.getpid(), signal.SIGUSR2)
assert seen == [signal.SIGUSR2]
os.kill(os.getppid(), signal.SIGUSR2)
for _ in range(100):
    if (outdir / "STOP_REQUESTED").exists():
        break
    time.sleep(0.02)
assert (outdir / "STOP_REQUESTED").exists()
(outdir / "python-handler-ran").touch()
raise SystemExit(75)
''')
    _replace_task(fake_env, 'exec "$FAKE_PYTHON" "$FAKE_DRIVER"')
    result, calls, outdir = _launch(
        fake_env, "ray_lsf_cluster.sh", timeout=30, FAKE_OUT=str(fake_env["tmp"] / "out"),
        FAKE_PYTHON=sys.executable, FAKE_DRIVER=str(driver),
    )
    assert result.returncode == 75, result.stderr[-3000:]
    assert (outdir / "python-handler-ran").exists()
    _assert_cleaned(fake_env, calls)


def test_job_wide_warning_during_database_readiness_does_not_fail_startup(fake_env):
    _replace_task(fake_env, r'''
        [ -f "$FAKE_OUT/STOP_REQUESTED" ] || exit 98
        exit 75
    ''')
    fake_apptainer = fake_env["fake_dir"] / "bin" / "apptainer"
    text = fake_apptainer.read_text()
    original = "      *) exit 0 ;;"
    assert text.count(original) == 1
    fake_apptainer.write_text(text.replace(original, r'''
      pg_isready)
        if mkdir "$FAKE_DIR/startup-warning" 2>/dev/null; then
            kill -USR2 0
            "$FAKE_REAL_SLEEP" 0.1
        fi
        exit 0 ;;
      *) exit 0 ;;
'''))
    result, calls, outdir = _launch(
        fake_env, "ray_lsf_cluster.sh", timeout=30, FAKE_OUT=str(fake_env["tmp"] / "out"),
    )
    assert result.returncode == 75, result.stderr[-3000:]
    assert (outdir / "STOP_REQUESTED").exists()
    assert (fake_env["fake_dir"] / "startup-warning").is_dir()
    _assert_cleaned(fake_env, calls)


@pytest.mark.parametrize("during_marker_removal", [False, True])
def test_warning_during_startup_is_preserved_after_stale_markers_are_consumed(fake_env, during_marker_removal):
    outdir = fake_env["tmp"] / "out"
    outdir.mkdir()
    (outdir / "STOP_REQUESTED").write_text("stale\n")
    (outdir / "TRAINING_PREEMPTED").write_text("stale\n")
    if during_marker_removal:
        # Deliver the warning before rm returns, while CHAIN_LINK_READY is false.
        fake_rm = fake_env["fake_dir"] / "bin" / "rm"
        fake_rm.write_text('''#!/usr/bin/env bash
for arg in "$@"; do
    if [ "$arg" = "$FAKE_OUT/STOP_REQUESTED" ]; then kill -USR2 "$PPID"; fi
done
exec "$FAKE_REAL_RM" "$@"
''')
        fake_rm.chmod(0o755)
    else:
        # A warning after the gate but before any Ray processes/trainer start.
        (outdir / "chain_resubmit.sh").write_text('kill -USR2 "$PPID"\n')
    _replace_task(fake_env, r'''
        [ -f "$FAKE_OUT/STOP_REQUESTED" ] || exit 98
        [ ! -e "$FAKE_OUT/TRAINING_PREEMPTED" ] || exit 97
        [ ! -s "$FAKE_OUT/STOP_REQUESTED" ] || exit 96
        exit 75
    ''')
    result, calls, _ = _launch(
        fake_env, "ray_lsf_cluster.sh", timeout=30, FAKE_OUT=str(outdir), CHAIN_REMAINING="1",
        FAKE_REAL_RM=shutil.which("rm"),
    )
    assert result.returncode == 75, result.stderr[-3000:]
    assert (outdir / "STOP_REQUESTED").exists()
    _assert_cleaned(fake_env, calls)
