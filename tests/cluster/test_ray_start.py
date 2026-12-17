"""cluster/ray_start_cluster.sh and ray_start_worker.sh: a job's Ray node leaves other jobs' on the node alone."""

import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

CLUSTER = Path(__file__).resolve().parents[2] / "cluster"


def test_ray_workers_bind_ports_the_os_picks():
    # a fixed worker port range makes two jobs on one node hand out the same ports
    for script in ("ray_start_cluster.sh", "ray_start_worker.sh"):
        starts = [ln for ln in (CLUSTER / script).read_text().splitlines() if ln.startswith('job="ray start')]
        assert starts and all("--min-worker-port=0 --max-worker-port=0" in ln for ln in starts), script


def _process(marker):
    """A process whose command line ends in <marker>, as Ray's carry their temp dir."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker])


def test_stop_ray_started_here_stops_only_this_jobs_processes():
    mine = f"/tmp/ray_job_{uuid.uuid4().hex[:8]}"
    other = mine + "0"  # another job's temp dir, which starts with this one's
    my_procs = [_process(f"--temp-dir={mine}"), _process(f"--session-dir={mine}/session_2026")]
    other_procs = [_process(f"--temp-dir={other}"), _process(f"--session-dir={other}/session_2026")]
    try:
        # `ray start --block` runs in the background of the script that stops it, as in the start scripts
        script = (
            f'source "{CLUSTER}/job_lib.sh"\n'
            f'"{sys.executable}" -c "import time; time.sleep(60)" --temp-dir="$1" & ray_pid=$!\n'
            'stop_ray_started_here "$ray_pid" "$1"\n'
            'kill -0 "$ray_pid" 2>/dev/null && echo "ray start still running"; true\n'
        )
        result = subprocess.run(["bash", "-c", script, "_", mine], capture_output=True, text=True, timeout=60)
        assert result.returncode == 0 and "still running" not in result.stdout, result
        deadline = time.time() + 10
        while time.time() < deadline and any(p.poll() is None for p in my_procs):
            time.sleep(0.1)
        assert all(p.poll() is not None for p in my_procs)
        assert all(p.poll() is None for p in other_procs)
    finally:
        for p in [*my_procs, *other_procs]:
            p.kill()
            p.wait()


@pytest.mark.parametrize("role", ["head", "worker"])
def test_real_ray_start_shell_and_children_survive_usr2_then_cleanup_on_term(tmp_path, role):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ray_tmp = tmp_path / "ray"
    ray_tmp.mkdir()
    scripts = {
        "python3": 'echo cleanup >> "$FAKE_DIR/calls"\n',
        "ray": r'''
for arg in "$@"; do
    case "$arg" in --temp-dir=*) ray_tmp=${arg#--temp-dir=} ;; esac
done
mkdir -p "$ray_tmp/session_2026-01-01_00-00-00_1234"
trap 'echo ray-stopped >> "$FAKE_DIR/calls"; exit 0' TERM
echo $$ > "$FAKE_DIR/ray.pid"
while :; do "$FAKE_REAL_SLEEP" 0.02; done
''',
        "sleep": r'''
if [ "$1" = 60 ]; then
    for _ in $(seq 200); do
        [ -f "$FAKE_DIR/ray.pid" ] && exit 0
        "$FAKE_REAL_SLEEP" 0.01
    done
fi
exec "$FAKE_REAL_SLEEP" 0.01
''',
        "prometheus": "exit 0\n",
        "grafana-server": "exit 0\n",
    }
    for name, body in scripts.items():
        path = bindir / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)
    args = ["-c", "1", "-g", "0", "-t", str(ray_tmp), "-q", "1000000"]
    if role == "head":
        script = "ray_start_cluster.sh"
        args += ["-i", "127.0.0.1", "-p", "12345", "-d", "12346"]
        pidfile = ray_tmp / "cleanup_head.pid"
    else:
        script = "ray_start_worker.sh"
        args += ["-a", "127.0.0.1:12345", "-w", "0"]
        pidfile = ray_tmp / "cleanup_0.pid"
    # The container's absolute Grafana executable cannot be replaced through
    # PATH. Redirect only that service in a copy; keep the launcher and its
    # sourced job_lib unchanged otherwise, and never start host Grafana.
    launch_dir = tmp_path / "cluster"
    launch_dir.mkdir()
    launch_script = launch_dir / script
    launch_script.write_text((CLUSTER / script).read_text().replace(
        "/usr/sbin/grafana-server", str(bindir / "grafana-server"),
    ))
    shutil.copy2(CLUSTER / "job_lib.sh", launch_dir / "job_lib.sh")
    # Avoid pipes that a failed background service could keep open indefinitely.
    with (tmp_path / "output").open("w+") as output:
        proc = subprocess.Popen(
            ["bash", str(launch_script), *args], stdout=output, stderr=output,
            start_new_session=True,
            env={"PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_DIR": str(tmp_path),
                 "FAKE_REAL_SLEEP": shutil.which("sleep"), "SUPABASE_LOCAL_PORT": "12347",
                 "NODE_LOCAL_STORE_ROOT": str(tmp_path / "store")},
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if pidfile.exists() and (tmp_path / "ray.pid").exists():
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.02)
            assert pidfile.exists() and (tmp_path / "ray.pid").exists()
            ray_pid = int((tmp_path / "ray.pid").read_text())
            os.killpg(proc.pid, signal.SIGUSR2)
            time.sleep(0.15)
            assert proc.poll() is None
            os.kill(ray_pid, 0)
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=15) == 143
            calls = (tmp_path / "calls").read_text().splitlines()
            assert "ray-stopped" in calls and calls.count("cleanup") == 2
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
