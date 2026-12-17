#!/usr/bin/env bash
# Ignore the warning through exec into Ray; TERM/INT still run normal cleanup.
trap '' USR2
set -euo pipefail

# NCCL settings optimized for Ethernet without InfiniBand
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_BUFFSIZE=8388608
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG_SUBSYS=GRAPH
export RAY_DEDUP_LOGS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while getopts ":a:c:g:t:q:w:" option;do
    case "${option}" in
    a)  a=${OPTARG}
        cluster_address=$a
        echo cluster_address=$cluster_address
    ;;
    c)  c=${OPTARG}
        cpus=$c
        echo cpus=$cpus
    ;;
    g)  g=${OPTARG}
        gpus=$g
        echo gpus=$gpus
    ;;
    t)  t=${OPTARG}
        tmpdir=$t
        echo tmpdir=$tmpdir
    ;;
    q)  q=${OPTARG}
        object_store_memory=$(printf "%.0f" "$q")
        echo object_store_memory=$object_store_memory
    ;;
    w)  w=${OPTARG}
        worker_id=$w
        echo worker_id=$worker_id
    ;;
    *)  echo "Did not supply the correct arguments"
    ;;
    esac
done

source "$(dirname "${BASH_SOURCE[0]}")/job_lib.sh"

_cleaned=0
cleanup() {
    (( _cleaned )) && return
    _cleaned=1
    echo "Running worker node cleanup..."
    stop_ray_started_here "${ray_pid:-}" "$tmpdir"
    echo "Successfully stopped ray worker"
    python3 /workspace/cell_observatory_platform/utils/cleanup.py 
    echo "Successfully ran cleanup.py"
}
trap 'cleanup' EXIT
trap 'cleanup; exit 143' TERM INT

: "${SUPABASE_LOCAL_PORT:?SUPABASE_LOCAL_PORT must be set in the environment}"
: "${NODE_LOCAL_STORE_ROOT:?NODE_LOCAL_STORE_ROOT must be set in the environment}"

mkdir -p "$NODE_LOCAL_STORE_ROOT"

############################## START RAY

# remove any leftover shared memory segments / scratch state from a prior
# job on this node before bringing up the ray worker. 
python3 /workspace/cell_observatory_platform/utils/cleanup.py

echo "Starting ray worker @ $(hostname) with CPUs[$cpus] & GPUs [$gpus] => $cluster_address"
# Workers bind ports the OS picks: with a fixed range, two jobs on a node hand out the same
# ports, and a worker whose port the other job took first fails to start.
job="ray start --block --address=$cluster_address --min-worker-port=0 --max-worker-port=0 --num-cpus=$cpus --num-gpus=$gpus --temp-dir=$tmpdir --object-store-memory=$object_store_memory"
$job &
ray_pid=$!

if [[ -n "${worker_id:-}" ]]; then
  echo "$$" > "$tmpdir/cleanup_${worker_id}.pid"
fi

echo "[WORKER NODE]: PID for cleanup is $$"

wait "$ray_pid"
