#!/usr/bin/env bash

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=GRAPH
export RAY_DEDUP_LOGS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Containers inherit this environment: keep packages in ~/.local from shadowing the
# image's (a stale user-site ops3d broke training).
export PYTHONNOUSERSITE=1
# Build JIT kernels (DeepSpeed ops, CuPy, Triton) in the container's /scratch, this job's
# node-local training scratch, instead of one home cache shared by every node and GPU type.
export APPTAINERENV_TORCH_EXTENSIONS_DIR=/scratch/torch_extensions
export APPTAINERENV_CUPY_CACHE_DIR=/scratch/cupy_kernel_cache
export APPTAINERENV_TRITON_CACHE_DIR=/scratch/triton_cache

: "${NODE_LOCAL_STORE_ROOT:?NODE_LOCAL_STORE_ROOT must be set in the environment}"
SCRATCH_ROOT="${SCRATCH_ROOT:-$(dirname "$NODE_LOCAL_STORE_ROOT")}"

# parse args from `args_parser.sh` getopts
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "$DIR/args_parser.sh"
source "$DIR/job_lib.sh"
mkdir -p "$outdir"  # also when launched directly, not only through manager.py

run_id=$(uuidgen | cut -d "-" -f5)
tmpdir=/tmp/symlink_${run_id}
echo "Create symlink: $outdir -> $tmpdir"

# This run's own scratch (training scratch, DB copy, node-local store), so runs on one node
# don't share files; the cleanup removes it when the run ends.
run_scratch="${SCRATCH_ROOT}/ray_local_${run_id}"
NODE_LOCAL_STORE_ROOT="${run_scratch}/node_local_store"
export NODE_LOCAL_STORE_ROOT
training_scratch="${run_scratch}/training"
pgdb_root="${run_scratch}/pgdb"
pgdata_dir="${pgdb_root}/pgdata"
pgrun_dir="${pgdb_root}/run"
snapshot_tar="${pgdb_root}/snapshot.tar.zst"
db_instance="cod_db_${run_id}"
# Name this job's shared memory buffers psm_<job id>_* (data/datasets/buffers.py), so that
# cleanup.py and clean_shm.sh remove only these and not the user's other jobs' on the node.
export APPTAINERENV_COD_SHM_PREFIX="psm_${run_id}_"

############################## SETUP PORTS
# for debugging
set -x

port=$(getfreeport)
echo "Head node will use port: $port"
export port

dashboard_port=$(getfreeport "$port")
echo "Dashboard will use port: $dashboard_port"
export dashboard_port

# This run's local postgres port: a free one, so runs on one node don't share a database
SUPABASE_LOCAL_PORT=$(getfreeport "$port" "$dashboard_port" "$((dashboard_port + 1))")
echo "Local database will use port: $SUPABASE_LOCAL_PORT"
export SUPABASE_LOCAL_PORT

############################## FIND NODES/HOSTS

head_node=$(hostname)
head_node_ip=$(hostname --ip-address)
cluster_address="$head_node_ip:$port"

export head_node
export head_node_ip
export cluster_address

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
    apptainer exec instance://"$db_instance" pg_ctl -D /var/lib/postgresql/data -m fast stop -w -t 30 \
        >/dev/null 2>&1 || true
    apptainer instance stop "$db_instance" >/dev/null 2>&1 || true
    bash "$DIR/clean_shm.sh" "$run_id" || true
    rm -rf "${run_scratch:?}"
    rmdir "$tmpdir" 2>/dev/null || true  # the empty mount point apptainer made for $outdir
}
# Set before anything starts, so a failed start also stops the database and removes the scratch.
# A pid file left in $outdir by an earlier run must not be signalled.
rm -f "$outdir/cleanup_head.pid"
trap cleanup EXIT
trap 'exit 143' SIGTERM SIGINT

############################## START HEAD NODE

mkdir -p "$training_scratch" "$pgrun_dir" "$NODE_LOCAL_STORE_ROOT"
echo "Copying local database to head $head_node"
rsync -avz --stats "$database_sandbox" "$snapshot_tar"
zstd -d -c "$snapshot_tar" | tar -xf - -C "$pgdb_root" pgdata
if [ ! -f "${pgdata_dir}/PG_VERSION" ]; then
  echo "No pgdata/ in $database_sandbox: expected a cod_*_snapshot.tar.zst" >&2
  exit 1
fi

# The snapshot's pg_hba.conf trusts loopback only, and the DB runs on this node.
SUPABASE_LOCAL_HOST=127.0.0.1
SUPABASE_LOCAL_URI="postgresql://postgres:postgres@${SUPABASE_LOCAL_HOST}:${SUPABASE_LOCAL_PORT}/postgres"
export SUPABASE_LOCAL_HOST
export SUPABASE_LOCAL_URI

echo "Starting local database from ray_local_cluster.sh"
env -u APPTAINER_BIND \
    -u APPTAINER_BINDPATH \
    -u SINGULARITY_BIND \
    -u SINGULARITY_BINDPATH \
    apptainer instance start --no-mount proc \
      --bind "$pgdata_dir":/var/lib/postgresql/data \
      --bind "$pgrun_dir":/var/run/postgresql \
      "$postgres_image" "$db_instance"

apptainer exec instance://"$db_instance" postgres \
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
head_bg_pid=$!
sleep 60

check_headnode="apptainer exec --nv \
    --bind $storage_server --bind $workspace \
    --bind $bind \
    --bind $outdir:$tmpdir \
    --bind $training_scratch:/scratch \
    $env ray status --address $head_node_ip:$port"
wait_for_head 600 "$head_bg_pid" $check_headnode || exit 1

rpids=$(pgrep -u $USER ray)
echo "Ray head node PID:"
echo $rpids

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