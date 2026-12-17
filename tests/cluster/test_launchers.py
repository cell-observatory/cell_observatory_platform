"""The ray_*_cluster.sh launchers, run end to end with stand-ins for the scheduler and apptainer.

blaunch and srun run their command on this machine, so the launchers' own staging, cleanup and
exit paths run for real; apptainer pretends to be postgres, the Ray head and workers, and the task.
"""

import os
import shutil
import uuid
import subprocess
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CLUSTER = REPO / "cluster"
JOB_ID = "4242"
IMAGE = "/fake/image.sif"

FAKES = {
    "blaunch": '[ "$1" = -z ] && { export FAKE_HOST=$2; shift 2; }\nexec bash -c "$1"\n',
    "srun": 'while [ "$1" != bash ]; do [ "$1" = -w ] && export FAKE_HOST=$2; shift; done\nexec bash -c "$3"\n',
    "scontrol": "printf 'hostA\\nhostB\\n'\n",
    "getent": 'echo "127.0.0.1 $2"\n',
    "uuidgen": "cat /proc/sys/kernel/random/uuid\n",
    "rsync": 'cp "${@: -2:1}" "${@: -1}"\n',
    "zstd": 'cat "${@: -1}"\n',
    "sleep": 'exec "$FAKE_REAL_SLEEP" 0.01\n',
    "bkill": "",
    "scancel": "",
    "apptainer": r"""
nap() { "$FAKE_REAL_SLEEP" 0.05; }
# Instances with the same name live on different hosts in production.
instance_scope="${FAKE_HOST:-local}"
case "$1 $2" in
  "instance start") "$FAKE_REAL_SLEEP" "${FAKE_DB_START_DELAY:-0}"; rm -f "$FAKE_DIR/stopped_${instance_scope}_${@: -1}"; exit 0 ;;
  "instance stop") touch "$FAKE_DIR/stopped_${instance_scope}_$3"; exit 0 ;;
  "instance list") exit 0 ;;
esac
if [[ "$2" == instance://* ]]; then
    name=${2#instance://}
    case "$3" in
      postgres)  # runs until pg_ctl stop or instance stop
        for _ in $(seq 1200); do [ -f "$FAKE_DIR/stopped_${instance_scope}_$name" ] && exit 0; nap; done; exit 0 ;;
      pg_ctl) echo "database stopped on ${FAKE_HOST:-local}" >> "$FAKE_DIR/calls"; touch "$FAKE_DIR/stopped_${instance_scope}_$name"; exit 0 ;;
      *) exit 0 ;;
    esac
fi
tmpdir_src=""
while [ "$1" != "$FAKE_IMAGE" ]; do
    if [ "$1" = --bind ]; then
        # like apptainer: "mount source ... doesn't exist" is fatal
        [ -e "${2%%:*}" ] || { echo "FATAL: mount source ${2%%:*} doesn't exist" >&2; exit 255; }
        if [[ "$2" == *:/tmp/symlink_* ]]; then
            tmpdir_src=${2%%:*}
            # like apptainer: the mount point lands in the host /tmp, which the container shares
            mkdir -p "${2#*:}" && echo "${2#*:}" >> "$FAKE_DIR/mount_points"
        fi
    fi
    shift
done
shift
serve() {  # a Ray node: record the pid like ray_start_*.sh, run until signalled
    echo $$ > "$tmpdir_src/$1"
    # a buffer actor's shared memory, named like data/datasets/buffers.py does
    shm="/dev/shm/${APPTAINERENV_COD_SHM_PREFIX}${1%.pid}_$$"
    touch "$shm" && echo "$shm" >> "$FAKE_DIR/shm_made"
    touch "$FAKE_DIR/serving_$1"
    # stopping takes a moment, and the cleanup must wait for it before it stops the database
    trap '"$FAKE_REAL_SLEEP" 0.5; echo "ray node stopped on ${FAKE_HOST:-local}" >> "$FAKE_DIR/calls"; exit 143' TERM
    for _ in $(seq 1200); do nap; done
}
case "$1" in
  */ray_start_cluster.sh)
    [ "$FAKE_HEAD" = die ] && exit 1
    touch "$FAKE_DIR/head_up"; serve cleanup_head.pid ;;
  */ray_start_worker.sh)
    while [ "$1" != -w ]; do shift; done; serve "cleanup_$2.pid" ;;
  ray) [ -f "$FAKE_DIR/head_up" ] ;;
  */ray_check_status.sh)  # -a ADDRESS -r NODES: polls until every node serves
    for _ in $(seq 200); do
        [ "$(ls "$FAKE_DIR" | grep -c '^serving_')" -ge "$5" ] && exit 0; nap
    done; exit 1 ;;
  bash) exit 0 ;;
  FAKE_TASK) exit "$FAKE_TASK_RC" ;;
  *) echo "fake apptainer: unexpected command $*" >&2; exit 99 ;;
esac
""",
}


@pytest.fixture
def fake_env(tmp_path):
    fake_dir = tmp_path / "fake"
    bin_dir = fake_dir / "bin"
    bin_dir.mkdir(parents=True)
    for name, body in FAKES.items():
        script = bin_dir / name
        script.write_text(f'#!/usr/bin/env bash\necho "{name} $*" >> "$FAKE_DIR/calls"\n{body}')
        script.chmod(0o755)

    snapshot = tmp_path / "snapshot.tar.zst"  # a plain tar: the fake zstd passes it through
    (tmp_path / "pgdata").mkdir()
    (tmp_path / "pgdata" / "PG_VERSION").write_text("17\n")
    with tarfile.open(snapshot, "w") as tar:
        tar.add(tmp_path / "pgdata", arcname="pgdata")

    hostfile = tmp_path / "hostfile"
    hostfile.write_text("hostA\nhostA\nhostB\n")
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "USER": "tester",
        "FAKE_DIR": str(fake_dir),
        "FAKE_IMAGE": IMAGE,
        "FAKE_REAL_SLEEP": shutil.which("sleep"),
        "FAKE_TASK_RC": "3",
        "SUPABASE_LOCAL_PORT": "55441",  # a stale value from .env: the launchers must pick their own
        "LSB_JOBID": JOB_ID,
        "LSB_DJOB_HOSTFILE": str(hostfile),
        "SLURM_JOB_ID": JOB_ID,
        "SLURM_JOB_NODELIST": "hostA,hostB",
        "SLURM_TMPDIR": str(tmp_path / "scratch"),
        "SCRATCH_ROOT": str(tmp_path / "scratch" / "tester"),
        "NODE_LOCAL_STORE_ROOT": str(tmp_path / "scratch" / "tester" / "node_local_store"),
    }
    # another job's scratch on the same node, which no cleanup may touch
    other = tmp_path / "scratch" / "tester" / "other_job"
    other.mkdir(parents=True)
    (other / "keep").write_text("x")
    # and its shared memory: job 42420, whose names job 4242's prefix must not match
    other_shm = Path(f"/dev/shm/psm_{JOB_ID}0_{uuid.uuid4().hex[:8]}")
    other_shm.touch()
    yield {"tmp": tmp_path, "env": env, "snapshot": snapshot, "fake_dir": fake_dir, "other": other,
           "other_shm": other_shm}
    other_shm.unlink(missing_ok=True)
    made = fake_dir / "shm_made"
    for name in made.read_text().split() if made.exists() else []:
        Path(name).unlink(missing_ok=True)
    mount_points = fake_dir / "mount_points"
    for name in set(mount_points.read_text().split()) if mount_points.exists() else []:
        shutil.rmtree(name, ignore_errors=True)


def _launch(fake_env, launcher, timeout=120, **env):
    outdir = fake_env["tmp"] / "out"
    args = {
        "-b": f"{fake_env['tmp']}:{fake_env['tmp']}",
        "-d": f"{fake_env['tmp']}:{fake_env['tmp']}",
        "-c": "4",
        "-e": IMAGE,
        "-f": str(fake_env["snapshot"]),
        "-r": "/fake/postgres.sif",
        "-g": "1",
        "-m": "8",
        "-n": "2",
        "-o": str(outdir),
        "-p": "queue",
        "-q": "1000000",
        "-s": f"{REPO}:/workspace/cell_observatory_platform",
        "-t": "FAKE_TASK",
        "-j": "job",
        "-x": "None",
        "-y": "1",
        "-z": "4",
    }
    cmd = ["bash", str(CLUSTER / launcher)] + [x for kv in args.items() for x in kv]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, env={**fake_env["env"], **env}, cwd=fake_env["tmp"],
        start_new_session=True,  # job-wide signal tests must never signal pytest's process group
    )
    calls_file = fake_env["fake_dir"] / "calls"
    calls = calls_file.read_text() if calls_file.exists() else ""
    return result, calls, outdir


def _assert_cleaned(fake_env, calls):
    # SCRATCH_ROOT is also where the Slurm launcher puts its scratch: $SLURM_TMPDIR/$USER
    left = sorted(p.name for p in Path(fake_env["env"]["SCRATCH_ROOT"]).iterdir())
    assert left == ["other_job"], left
    assert (fake_env["other"] / "keep").exists()
    assert "mysql" not in calls
    assert "bkill" not in calls and "scancel" not in calls
    # on each node, the database stops (and the scratch goes) only after that node's Ray has stopped
    lines = calls.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("database stopped on "):
            host = line.split()[-1]
            assert f"ray node stopped on {host}" not in lines[i:], f"database on {host} stopped before its Ray node"
    assert fake_env["other_shm"].exists()
    mount_points = set((fake_env["fake_dir"] / "mount_points").read_text().split())
    assert mount_points and not [m for m in mount_points if Path(m).exists()], mount_points


def _assert_shm_removed(fake_env, prefix):
    made = (fake_env["fake_dir"] / "shm_made").read_text().split()
    assert made and all(Path(m).name.startswith(prefix) for m in made), made
    assert not [m for m in made if Path(m).exists()]


@pytest.mark.parametrize("launcher", ["ray_lsf_cluster.sh", "ray_slurm_cluster.sh"])
def test_cluster_job_exits_with_task_rc_and_removes_its_scratch(fake_env, launcher):
    result, calls, outdir = _launch(fake_env, launcher)

    assert result.returncode == 3, result.stderr[-3000:]
    _assert_cleaned(fake_env, calls)
    postgres = [ln for ln in calls.splitlines() if ln.startswith(f"apptainer exec instance://cod_db_{JOB_ID} postgres")]
    assert len(postgres) == 2  # one per node, this job's instance
    assert "port=55441" not in calls
    assert {"ray node stopped on hostA", "ray node stopped on hostB"} <= set(calls.splitlines())
    if "lsf" in launcher:
        assert (outdir / "chain_last_exit").read_text().split()[0] == "3"
    _assert_shm_removed(fake_env, f"psm_{JOB_ID}_")


@pytest.mark.parametrize("launcher", ["ray_lsf_cluster.sh", "ray_slurm_cluster.sh", "ray_local_cluster.sh"])
def test_dead_ray_head_fails_the_job_and_cleans_up(fake_env, launcher):
    # the head dies while the database is still starting: the cleanup must still stop it
    result, calls, _ = _launch(fake_env, launcher, timeout=60, FAKE_HEAD="die", FAKE_DB_START_DELAY="0.3")

    assert result.returncode == 1, result.stderr[-3000:]
    assert "exited before the head came up" in result.stderr
    assert "apptainer instance stop cod_db_" in calls
    _assert_cleaned(fake_env, calls)


def test_local_run_exits_with_task_rc_and_removes_its_scratch(fake_env):
    result, calls, _ = _launch(fake_env, "ray_local_cluster.sh")

    assert result.returncode == 3, result.stderr[-3000:]
    _assert_cleaned(fake_env, calls)
    assert "instance://cod_db_" in calls
    assert "port=55441" not in calls
    assert "ray node stopped on local" in calls.splitlines()
    _assert_shm_removed(fake_env, "psm_")
