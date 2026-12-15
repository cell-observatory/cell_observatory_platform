#!/usr/bin/env bash

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=GRAPH
export RAY_DEDUP_LOGS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Containers inherit this environment: keep packages in ~/.local from shadowing the
# image's (a stale user-site ops3d broke training).
export PYTHONNOUSERSITE=1
# Build JIT kernels (DeepSpeed ops, CuPy) in the container's /scratch, this job's node-local
# training scratch, instead of one home cache shared by every node and GPU type.
export APPTAINERENV_TORCH_EXTENSIONS_DIR=/scratch/torch_extensions
export APPTAINERENV_CUPY_CACHE_DIR=/scratch/cupy_kernel_cache

: "${SUPABASE_LOCAL_PORT:?SUPABASE_LOCAL_PORT must be set in the environment}"
: "${NODE_LOCAL_STORE_ROOT:?NODE_LOCAL_STORE_ROOT must be set in the environment}"
SCRATCH_ROOT="${SCRATCH_ROOT:-$(dirname "$NODE_LOCAL_STORE_ROOT")}"
# Ray workers and the task open the node-local store inside the container, as on LSF and Slurm
mkdir -p "$NODE_LOCAL_STORE_ROOT"

# parse args from `args_parser.sh` getopts
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "$DIR/args_parser.sh"
mkdir -p "$outdir"  # also when launched directly, not only through manager.py

tmpdir=/tmp/symlink_$(uuidgen | cut -d "-" -f5)
echo "Create symlink: $outdir -> $tmpdir"

training_scratch="${SCRATCH_ROOT}/training"
pgdb_root="${SCRATCH_ROOT}/pgdb"
pgdata_dir="${pgdb_root}/pgdata"
pgrun_dir="${pgdb_root}/run"
snapshot_tar="${pgdb_root}/snapshot.tar.zst"
mkdir -p "$training_scratch" "$pgrun_dir"

############################## SETUP PORTS
# for debugging
set -x

#bias to selection of higher range ports
function getfreeport()
{
    CHECK="do while"
    while [[ ! -z $CHECK ]]; do
        port=$(( ( RANDOM % 40000 )  + 20000 ))
        CHECK=$(netstat -a | grep $port)
    done
    echo $port
}

port=$(getfreeport)
echo "Head node will use port: $port"
export port

dashboard_port=$(getfreeport)
echo "Dashboard will use port: $dashboard_port"
export dashboard_port

############################## FIND NODES/HOSTS

head_node=$(hostname)
head_node_ip=$(hostname --ip-address)
cluster_address="$head_node_ip:$port"

export head_node
export head_node_ip
export cluster_address

: "${SUPABASE_LOCAL_PORT:?SUPABASE_LOCAL_PORT must be set in the environment}"

wait_for_local_db_from_training_image() {
    local host=$1
    local port=$2
    local uri=$3
    local attempts=${4:-30}

    for ((attempt=1; attempt<=attempts; attempt++)); do
        if apptainer exec --userns --nv \
            --bind $storage_server \
            --bind $workspace \
            --bind $bind \
            --bind $outdir:$tmpdir \
            --bind $training_scratch:/scratch \
            $env bash -lc "pg_isready -h \"$host\" -p \"$port\" -d postgres >/dev/null 2>&1 && psql \"$uri\" --command='SELECT 1;'" >/dev/null 2>&1; then
            return 0
        fi
        echo "Waiting for local database from training image at ${host}:${port} (attempt ${attempt}/${attempts})"
        sleep 2
    done

    echo "Training image could not reach local database at ${host}:${port}" >&2
    apptainer exec --userns --nv \
        --bind $storage_server \
        --bind $workspace \
        --bind $bind \
        --bind $outdir:$tmpdir \
        --bind $training_scratch:/scratch \
        $env bash -lc "pg_isready -h \"$host\" -p \"$port\" -d postgres || true; psql \"$uri\" --command='SELECT 1;' || true" || true
    exit 1
}

############################## START HEAD NODE

echo "Copying local database to head $head_node"
rsync -avz --stats "$database_sandbox" "$snapshot_tar"
# Extract once per snapshot: the stamp records which tarball (path + mtime + size) populated
# $pgdata_dir, so back-to-back local runs on the same node skip the extract.
snapshot_stamp="${pgdb_root}/.extracted_from"
snapshot_id="$(stat -c '%n %Y %s' "$snapshot_tar")"
if [ -f "${pgdata_dir}/PG_VERSION" ] && [ -f "$snapshot_stamp" ] && [ "$(cat "$snapshot_stamp")" = "$snapshot_id" ]; then
  echo "Reusing extracted snapshot at ${pgdata_dir} (stamp matches)"
else
  rm -rf "$pgdata_dir" "$snapshot_stamp"
  zstd -d -c "$snapshot_tar" | tar -xf - -C "$pgdb_root" pgdata
  if [ ! -f "${pgdata_dir}/PG_VERSION" ]; then
    echo "No pgdata/ in $database_sandbox: expected a cod_*_snapshot.tar.zst" >&2
    exit 1
  fi
  echo "$snapshot_id" > "$snapshot_stamp"
fi
# Stale lock files (postmaster.pid in the data dir, the unix-socket lock) from an unclean stop of
# the previous run on this node make postgres refuse to start ("lock file ... already exists");
# nothing runs in this fresh instance yet.
rm -f "${pgdata_dir}/postmaster.pid" "${pgrun_dir}"/.s.PGSQL.*

# The snapshot's pg_hba.conf trusts loopback only, and the DB runs on this node.
SUPABASE_LOCAL_HOST=127.0.0.1
SUPABASE_LOCAL_URI="postgresql://postgres:postgres@${SUPABASE_LOCAL_HOST}:${SUPABASE_LOCAL_PORT}/postgres"
export SUPABASE_LOCAL_HOST
export SUPABASE_LOCAL_URI

echo "Starting local database from ray_local_cluster.sh"
apptainer instance stop mysql >/dev/null 2>&1 || true

env -u APPTAINER_BIND \
    -u APPTAINER_BINDPATH \
    -u SINGULARITY_BIND \
    -u SINGULARITY_BINDPATH \
    apptainer instance start --no-mount proc \
      --bind "$pgdata_dir":/var/lib/postgresql/data \
      --bind "$pgrun_dir":/var/run/postgresql \
      "$postgres_image" mysql

apptainer exec instance://mysql postgres \
    -D /var/lib/postgresql/data \
    -c "listen_addresses=127.0.0.1" \
    -c "port=${SUPABASE_LOCAL_PORT}" &
db_pid=$!
wait_for_local_db_from_training_image "$SUPABASE_LOCAL_HOST" "$SUPABASE_LOCAL_PORT" "$SUPABASE_LOCAL_URI"
echo "Training image can reach local database at ${SUPABASE_LOCAL_HOST}:${SUPABASE_LOCAL_PORT}"

apptainer exec --userns --nv \
    --bind $storage_server \
    --bind $workspace \
    --bind $bind \
    --bind /dev/shm:/dev/shm \
    --bind $training_scratch:/scratch \
    --bind $NODE_LOCAL_STORE_ROOT:$NODE_LOCAL_STORE_ROOT \
    --bind $outdir:$tmpdir \
    $env /workspace/cell_observatory_platform/cluster/ray_start_cluster.sh \
    -i $head_node_ip -p $port -d $dashboard_port -c $head_cpus -g $gpus -t $tmpdir -q $object_store_memory &
sleep 60

check_headnode="apptainer exec --nv \
    --bind $storage_server --bind $workspace \
    --bind $bind \
    --bind $outdir:$tmpdir \
    --bind $training_scratch:/scratch \
    $env ray status --address $head_node_ip:$port"
while ! $check_headnode; do
    echo "Waiting for head node..."
    sleep 3
done

rpids=$(pgrep -u $USER ray)
echo "Ray head node PID:"
echo $rpids

############################## CLEANUP

cleanup() {
    ec=$?
    echo "Running job cleanup (exit code: $ec)"
    head_pid=$(cat "$outdir/cleanup_head.pid" 2>/dev/null || true)
    if [[ -n "$head_pid" ]]; then
        kill -TERM "$head_pid" 2>/dev/null || true
        for _ in {1..120}; do
            kill -0 "$head_pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$head_pid" 2>/dev/null || true
    fi
    apptainer instance stop mysql >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 143' SIGTERM SIGINT

############################## CHECK STATUS

echo apptainer exec --userns --nv \
    --bind $storage_server \
    --bind $workspace \
    --bind $bind \
    --bind $outdir:$tmpdir \
    --bind $training_scratch:/scratch \
    $env /workspace/cell_observatory_platform/cluster/ray_check_status.sh \
    -a $cluster_address -r 1

############################## PRE-TRAINING DB HEALTH CHECK

echo "=== Active Apptainer instances ==="
apptainer instance list
echo "=== DB reachability check before training ==="
if apptainer exec --userns --nv \
    --bind $storage_server --bind $workspace --bind $bind \
    --bind $outdir:$tmpdir --bind $training_scratch:/scratch \
    $env bash -lc "pg_isready -h \"$SUPABASE_LOCAL_HOST\" -p \"$SUPABASE_LOCAL_PORT\" -d postgres"; then
    echo "DB is reachable at ${SUPABASE_LOCAL_HOST}:${SUPABASE_LOCAL_PORT}"
else
    echo "WARNING: DB is NOT reachable at ${SUPABASE_LOCAL_HOST}:${SUPABASE_LOCAL_PORT}" >&2
    apptainer instance list
fi

############################## RUN WORKLOAD

echo "Running user tasks"
echo $tasks
apptainer exec --userns --nv \
    --bind $storage_server \
    --bind $workspace \
    --bind $bind \
    --bind $outdir:$tmpdir \
    --bind $training_scratch:/scratch \
    --bind $NODE_LOCAL_STORE_ROOT:$NODE_LOCAL_STORE_ROOT \
    $env $tasks