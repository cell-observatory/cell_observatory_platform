"""cluster/ray_start_cluster.sh and ray_start_worker.sh: a job's Ray node leaves other jobs' on the node alone."""

import subprocess
import sys
import time
import uuid
from pathlib import Path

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
