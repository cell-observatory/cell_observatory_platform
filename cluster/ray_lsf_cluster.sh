#!/usr/bin/env bash

# Latch warnings even before args/gates finish. chain_job_start consumes the
# predecessor's markers, then publishes any warning already received here.
CHAIN_WARNING_COUNT=0
CHAIN_LINK_READY=0
request_training_stop() {
    CHAIN_WARNING_COUNT=$((CHAIN_WARNING_COUNT + 1))
    if [ "$CHAIN_LINK_READY" = 1 ]; then
        : > "$outdir/STOP_REQUESTED"
    fi
}
trap request_training_stop USR2

# A trapped USR2 interrupts Bash's wait without reaping the child. Retry that
# wait, even if the child finishes during the trap, to collect its actual status.
# In particular, 128+USR2 is not the driver's exit code or permission to clean up.
wait_for_job_step() {
    local pid=$1 rc warnings
    while :; do
        warnings=$CHAIN_WARNING_COUNT
        if wait "$pid"; then return 0; else rc=$?; fi
        if (( rc > 128 && CHAIN_WARNING_COUNT != warnings )); then
            continue
        fi
        return "$rc"
    done
}

# NCCL settings optimized for Ethernet without InfiniBand
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_BUFFSIZE=8388608
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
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
export USER_POSTEXEC=/workspace/cell_observatory_platform/cluster/clean_shm.sh

# parse args from `args_parser.sh` getopts
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
source "$DIR/args_parser.sh"
source "$DIR/job_lib.sh"
mkdir -p "$outdir"  # also when launched directly, not only through manager.py

############################## JOB CHAINING (clusters.chain_jobs > 1)
# Exits immediately if the run is already complete; otherwise submits the
# follower job (held until this one ends) and records this job's exit.
source "$DIR/chain_lib.sh"
chain_job_start "$outdir"

tmpdir=/tmp/symlink_$(uuidgen | cut -d "-" -f5)
echo "Create symlink: $outdir -> $tmpdir"

# Node-local scratch: default to /scratch/$USER (Janelia convention); a SCRATCH_ROOT
# exported by the submit wrapper wins. Everything this job writes there goes under its own
# job_scratch (/scratch/$USER/$LSB_JOBID), so jobs on one node don't share files, and
# do_cleanup removes it on every node.
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER}"
job_scratch="${SCRATCH_ROOT}/${LSB_JOBID:?LSB_JOBID unset: run this under LSF}"
NODE_LOCAL_STORE_ROOT="${job_scratch}/node_local_store"
mkdir -p "$NODE_LOCAL_STORE_ROOT"
export SCRATCH_ROOT NODE_LOCAL_STORE_ROOT
# Name this job's shared memory buffers psm_<job id>_* (data/datasets/buffers.py), so that
# cleanup.py and clean_shm.sh remove only these and not the user's other jobs' on the node.
export APPTAINERENV_COD_SHM_PREFIX="psm_${LSB_JOBID}_"
echo "Using job scratch: $job_scratch"
echo "Using NODE_LOCAL_STORE_ROOT: $NODE_LOCAL_STORE_ROOT"

# Segregate ephemeral /scratch (wiped by cleanup.py) from the postgres sandbox
# (which must persist for the lifetime of the job):
#   training_scratch -> bound to /scratch in ray containers; safe to nuke
#   pgdata_dir       -> the snapshot's postgres data dir, served by the
#                       postgres_image SIF (apptainer instance $db_instance); NOT
#                       bound to /scratch, so cleanup.py can't reach it
training_scratch="${job_scratch}/training"
pgdb_root="${job_scratch}/pgdb"
pgdata_dir="${pgdb_root}/pgdata"
pgrun_dir="${pgdb_root}/run"
snapshot_tar="${pgdb_root}/snapshot.tar.zst"
# Exists on a node from staging until its postgres instance has started: the cleanup waits
# for it, or it would stop a database that is still starting, which then keeps running.
db_starting="${pgdb_root}/db_starting"
db_instance="cod_db_${LSB_JOBID}"

############################## SETUP PORTS

# for debugging
set -x

port=$(getfreeport)
echo "Head node will use port: $port"
export port

dashboard_port=$(getfreeport "$port")
echo "Dashboard will use port: $dashboard_port"
export dashboard_port

# This job's local postgres port, the same on every node: a free one on the head node, so
# jobs on one node don't share a database. Ray actors and the task read it from the environment.
SUPABASE_LOCAL_PORT=$(getfreeport "$port" "$dashboard_port" "$((dashboard_port + 1))")
echo "Local database will use port: $SUPABASE_LOCAL_PORT"
export SUPABASE_LOCAL_PORT

# Get allocated hosts from LSF
hosts=()
for host in $(cat $LSB_DJOB_HOSTFILE | uniq); do
    echo "Adding host: $host"
    hosts+=($host)
done
echo "The host list is: ${hosts[@]}"
workers=("${hosts[@]:1}")

head_node=${hosts[0]}
head_node_ip=$(getent hosts $head_node | awk '{ print $1 }')
cluster_address="$head_node_ip:$port"

export head_node
export head_node_ip
export cluster_address
export RAY_GRAFANA_HOST="${head_node_ip}:3000"
export RAY_PROMETHEUS_HOST="${head_node_ip}:9090"

############################## PER-NODE HELPERS
#
# Every helper that touches a remote node does so via
#     launch_on_node "$host" "..."
# By centralising these here we guarantee the head and every worker get the
# same recipe (DB staging, postgres start, ray bring-up, cleanup), so any
# cluster-specific workaround only needs to be applied once.

# Protect the local blaunch client AND the remote shell/Apptainer children from
# LSF's job-wide warning. Ignoring USR2 survives exec; a caught no-op trap would
# reset to the default (termination) in children. TERM/INT are left unchanged.
launch_on_node() (
    local host=$1 command=$2
    trap '' USR2
    exec blaunch -z "$host" "trap '' USR2; $command"
)

# stage_local_db_on_node <host>
#   Sync the DB snapshot (cod_*_snapshot.tar.zst) to <host>'s scratch root and
#   unpack its pgdata/ to $pgdata_dir. Also pre-creates $training_scratch and
#   $NODE_LOCAL_STORE_ROOT so subsequent --bind mounts don't fail. Synchronous.
stage_local_db_on_node() {
    local host=$1

    echo "Copying local database to $host"
    launch_on_node "$host" "
        mkdir -p $pgdb_root $pgrun_dir $training_scratch $NODE_LOCAL_STORE_ROOT
        touch $db_starting
        rsync -avz --stats $database_sandbox $snapshot_tar
    "

    echo "Unpacking local database on $host"
    launch_on_node "$host" "
        rm -rf $pgdata_dir
        zstd -dc $snapshot_tar | tar -xf - -C $pgdb_root pgdata
        test -f $pgdata_dir/PG_VERSION || { echo 'No pgdata/ in $database_sandbox: expected a cod_*_snapshot.tar.zst' >&2; exit 1; }
    "
}

# start_local_db_on_node <host> <out_pid_var>
#   Start the postgres apptainer instance on <host> and run postgres in the
#   foreground inside the same blaunch step. Backgrounded; <out_pid_var>
#   receives the blaunch bg pid.
start_local_db_on_node() {
    local host=$1
    local -n out_pid=$2

    echo "Starting local database on $host"
    launch_on_node "$host" "
        apptainer instance stop $db_instance >/dev/null 2>&1 || true
        # Defensive scrub: if a previous job died before pg_ctl stop could
        # run, postmaster.pid will be left in pgdata and the next
        # postgres start will FATAL. Only safe to delete iff no postgres
        # process is still alive on this node holding our port. Postgres
        # is launched with '-c port=<N>', so match on that exact token.
        if ! pgrep -f \"postgres .* port=$SUPABASE_LOCAL_PORT\" >/dev/null 2>&1; then
            rm -f $pgdata_dir/postmaster.pid $pgrun_dir/.s.PGSQL.*
        fi
        env -u APPTAINER_BIND -u APPTAINER_BINDPATH \
            -u SINGULARITY_BIND -u SINGULARITY_BINDPATH \
            apptainer instance start --no-mount proc \
                --bind $pgdata_dir:/var/lib/postgresql/data \
                --bind $pgrun_dir:/var/run/postgresql \
                $postgres_image $db_instance
        rm -f $db_starting
        apptainer exec instance://$db_instance postgres \
            -D /var/lib/postgresql/data \
            -c 'listen_addresses=127.0.0.1' \
            -c 'port=$SUPABASE_LOCAL_PORT'
    " &
    out_pid=$!
}

# stop_db_and_remove_scratch_on_node <host> <out_pid_array>
#   Gracefully shut down postgres inside the running $db_instance instance,
#   stop the apptainer instance itself, then delete this job's scratch on
#   <host> (Janelia: clean /scratch/$USER before the job ends). Without the
#   pg_ctl step, `apptainer instance stop` only signals the instance's main
#   process (the sandbox runscript); the exec'd postgres is reaped by
#   namespace teardown, possibly still writing to pgdata.
stop_db_and_remove_scratch_on_node() {
    local host=$1
    local -n out_pids=$2

    launch_on_node "$host" "
        for _ in \$(seq 60); do [ -e $db_starting ] || break; sleep 1; done  # see db_starting
        apptainer exec instance://$db_instance pg_ctl -D /var/lib/postgresql/data -m fast stop -w -t 30 \
            >/dev/null 2>&1 || true
        apptainer instance stop $db_instance >/dev/null 2>&1 || true
        bash $DIR/clean_shm.sh $LSB_JOBID || true
        rm -rf $job_scratch
        rmdir $tmpdir 2>/dev/null || true  # the empty mount point apptainer made for \$outdir
    " >/dev/null 2>&1 &
    out_pids+=($!)
}

# wait_for_local_db_on_node <host> <host_ip>
#   Block until pg_isready (run inside the $db_instance apptainer instance on
#   <host>) reports the DB is accepting TCP connections, or fail after ~120s.
wait_for_local_db_on_node() {
    local host=$1
    local host_ip=$2

    echo "Waiting for local database on $host to be ready"
    launch_on_node "$host" "
        for ((attempt=1; attempt<=60; attempt++)); do
            if apptainer exec instance://$db_instance pg_isready -h 127.0.0.1 -p $SUPABASE_LOCAL_PORT -U postgres -d postgres >/dev/null 2>&1; then
                echo \"Local DB on $host ready (attempt \$attempt)\"
                exit 0
            fi
            echo \"Waiting for local DB on $host (attempt \$attempt/60)\"
            sleep 2
        done
        echo \"Local DB on $host failed readiness check\" >&2
        exit 1
    "
}

# start_ray_head_on_node <host> <out_pid_var>
start_ray_head_on_node() {
    local host=$1
    local -n out_pid=$2

    launch_on_node "$host" "
        apptainer exec --userns --nv \
            --bind $storage_server \
            --bind $workspace \
            --bind $bind \
            --bind $outdir:$tmpdir \
            --bind $training_scratch:/scratch \
            --bind $NODE_LOCAL_STORE_ROOT:$NODE_LOCAL_STORE_ROOT \
            $env /workspace/cell_observatory_platform/cluster/ray_start_cluster.sh \
            -i $head_node_ip -p $port -d $dashboard_port -c $head_cpus -g $head_gpus -t $tmpdir -q $object_store_memory
    " &
    out_pid=$!
}

# start_ray_worker_on_node <host> <worker_id> <out_pid_var>
start_ray_worker_on_node() {
    local host=$1
    local worker_id=$2
    local -n out_pid=$3

    echo "Starting worker on: $host"
    mkdir -p $outdir/ray_worker_$worker_id
    launch_on_node "$host" "
        apptainer exec --userns --nv \
            --bind $storage_server \
            --bind $workspace \
            --bind $bind \
            --bind $outdir/ray_worker_$worker_id:$tmpdir \
            --bind $training_scratch:/scratch \
            --bind $NODE_LOCAL_STORE_ROOT:$NODE_LOCAL_STORE_ROOT \
            $env /workspace/cell_observatory_platform/cluster/ray_start_worker.sh \
            -a $cluster_address -c $cpus -g $gpus -t $tmpdir -q $object_store_memory -w $worker_id
    " &
    out_pid=$!
}

# wait_for_ray_cluster <required_nodes>
wait_for_ray_cluster() {
    local required=$1

    launch_on_node "$head_node" "
        apptainer exec --userns --nv \
            --bind $storage_server \
            --bind $workspace \
            --bind $bind \
            --bind $outdir:$tmpdir \
            --bind $training_scratch:/scratch \
            $env /workspace/cell_observatory_platform/cluster/ray_check_status.sh \
            -a $cluster_address -r $required
    "
}

# run_user_task
run_user_task() {
    # This function runs in the background. Protect its exec chain (including a
    # shell in $tasks); the Python driver installs its own USR2 handler, which
    # overrides SIG_IGN. The parent wrapper retains request_training_stop.
    trap '' USR2
    echo "Running user tasks"
    echo "$tasks"
    exec apptainer exec --userns --nv \
        --bind $storage_server \
        --bind $workspace \
        --bind $bind \
        --bind $outdir:$tmpdir \
        --bind $training_scratch:/scratch \
        --bind $NODE_LOCAL_STORE_ROOT:$NODE_LOCAL_STORE_ROOT \
        $env $tasks
}

# cleanup_node <host> <tmpdir_bindsrc> <pidfile_basename> <out_pid_array>
#   Single responsibility: deliver SIGTERM to the head/worker pid written
#   into the bind-mounted tmpdir and wait for that process's own EXIT trap
#   (defined in ray_start_cluster.sh / ray_start_worker.sh) to stop its ray node
#   and run the per-node scratch/shm scrub. After the grace window, SIGKILL.
#
#   We deliberately do NOT spawn a fresh `apptainer exec` here to re-run
#   `ray stop`, `cleanup.py`, or `clean_shm.sh`:
#     - `ray stop` from a separate container has no view of the original
#       ray runtime sockets, so it would be a no-op.
#     - cleanup.py already runs in the trapped cleanup inside the
#       worker/head container, and clean_shm.sh in
#       stop_db_and_remove_scratch_on_node (and as LSF's `-Ep` post-exec).
#
#   Postgres / apptainer instance shutdown is owned by stop_db_and_remove_scratch_on_node.
cleanup_node() {
    local host=$1
    local tmpdir_bindsrc=$2
    local pidfile=$3
    local -n out_pids=$4

    launch_on_node "$host" "
        pf=\"$tmpdir_bindsrc/$pidfile\"
        GRACE_SECONDS=60
        if [ -f \"\$pf\" ]; then
            pid=\$(cat \"\$pf\")
            kill -TERM \"\$pid\" 2>/dev/null || true
            for ((i=0;i<GRACE_SECONDS;i++)); do
                kill -0 \"\$pid\" 2>/dev/null || break
                sleep 1
            done
            kill -KILL \"\$pid\" 2>/dev/null || true
        fi
    " >/dev/null 2>&1 &
    out_pids+=($!)
}

# do_cleanup
#   Two-phase fan-out:
#     1. Signal head + every worker (in parallel) and wait for their trapped
#        cleanups to drain.
#     2. Gracefully stop postgres + apptainer instance on every node, and
#        delete the job's scratch there.
#   Then wait for the backgrounded blaunches (postgres, ray head/workers) to
#   end, so the job ends with the task's exit code. One still running after
#   the grace period would keep the allocation in RUN until the run limit:
#   then bkill the job instead.
#   Idempotent via _ORCH_CLEANED guard so re-entry from a second TERM (or
#   the LSF runlimit) does not double-fan-out and race the first round of
#   blaunches into "Failed while waiting for tasks to finish".
_ORCH_CLEANED=0
do_cleanup() {
    (( _ORCH_CLEANED )) && return
    _ORCH_CLEANED=1

    local node_pids=()
    cleanup_node "$head_node" "$outdir" "cleanup_head.pid" node_pids
    local i=0
    for host in "${workers[@]}"; do
        cleanup_node "$host" "$outdir/ray_worker_$i" "cleanup_${i}.pid" node_pids
        i=$((i+1))
    done
    for pid in "${node_pids[@]}"; do wait_for_job_step "$pid" || true; done

    node_pids=()
    stop_db_and_remove_scratch_on_node "$head_node" node_pids
    for host in "${workers[@]}"; do
        stop_db_and_remove_scratch_on_node "$host" node_pids
    done
    for pid in "${node_pids[@]}"; do wait_for_job_step "$pid" || true; done

    echo "Cleanup complete"

    local deadline=$((SECONDS + 120))
    while [ -n "$(jobs -pr)" ] && (( SECONDS < deadline )); do sleep 2; done
    if [ -n "$(jobs -pr)" ]; then
        echo "Steps still running after cleanup: $(jobs -pr | tr '\n' ' '); ending the job with bkill" >&2
        # the kill ends this shell before the EXIT trap could record the chain link
        chain_record_exit "${JOB_RC:-1}" "$outdir"
        bkill "$LSB_JOBID"
    fi
}

# Set before anything starts, so a failed start also stops the databases and removes the
# scratch on every node. The EXIT trap replaces chain_job_start's, so it records the link too.
# Pid files left in $outdir by an earlier job (a chain link) must not be signalled.
rm -f "$outdir"/cleanup_head.pid "$outdir"/ray_worker_*/cleanup_*.pid
trap 'rc=$?; do_cleanup; chain_record_exit "${JOB_RC:-$rc}" "$outdir"' EXIT
trap 'JOB_RC=130; exit 130' INT   # SIGINT
trap 'JOB_RC=143; exit 143' TERM  # SIGTERM / TERM_RUNLIMIT

############################## START HEAD NODE

stage_local_db_on_node "$head_node"
start_local_db_on_node "$head_node" db_head_bg_pid

# Every node runs its own postgres on 127.0.0.1 (the snapshot's pg_hba.conf
# trusts loopback only), so every actor connects to the copy on its own node.
export SUPABASE_LOCAL_HOST=127.0.0.1

start_ray_head_on_node "$head_node" head_bg_pid

sleep 60

# Fail fast if the postgres blaunch already died (e.g. apptainer instance
# start couldn't satisfy a system bind path).
if ! kill -0 "$db_head_bg_pid" 2>/dev/null; then
    wait_for_job_step "$db_head_bg_pid"
    db_rc=$?
    echo "Local DB step on $head_node exited early with code $db_rc; aborting" >&2
    do_cleanup
    exit "$db_rc"
fi

# Initial ray-up loop: cheap `ray status` from the orchestrator shell until
# the head responds, before spinning up workers.
check_headnode() (
    trap '' USR2
    exec apptainer exec --nv \
        --bind $storage_server \
        --bind $workspace \
        --bind $bind \
        --bind $outdir:$tmpdir \
        $env ray status --address $head_node_ip:$port
)
if ! wait_for_head 600 "$head_bg_pid" check_headnode; then
    do_cleanup
    exit 1
fi

############################## ADD WORKER NODES

worker_pids=()
db_worker_pids=()
worker_ips=()
i=0
for host in "${workers[@]}"; do
    worker_ip=$(getent hosts "$host" | awk '{ print $1 }')
    worker_ips+=("$worker_ip")

    stage_local_db_on_node "$host"

    start_local_db_on_node "$host" worker_db_pid
    db_worker_pids+=("$worker_db_pid")

    start_ray_worker_on_node "$host" "$i" worker_pid
    worker_pids+=("$worker_pid")

    i=$((i+1))
done

############################## RUN WORKLOAD

# Multi-node ray cluster status gate.
wait_for_ray_cluster "$nodes"
rc=$?
if [ $rc -ne 0 ]; then
    echo "Cluster failed to start correctly, exiting"
    do_cleanup
    exit $rc
fi

# DB readiness gate, fanned out across head + every worker in parallel.
# Each ray actor queries the postgres on its OWN node, so all must be up.
db_check_pids=()
db_check_hosts=("$head_node" "${workers[@]}")
db_check_ips=("$head_node_ip" "${worker_ips[@]}")

for idx in "${!db_check_hosts[@]}"; do
    host=${db_check_hosts[$idx]}
    host_ip=${db_check_ips[$idx]}
    ( trap '' USR2; wait_for_local_db_on_node "$host" "$host_ip" ) &
    db_check_pids+=("$!:$host")
done

db_failed=0
for entry in "${db_check_pids[@]}"; do
    pid=${entry%%:*}
    host=${entry#*:}
    if ! wait_for_job_step "$pid"; then
        echo "Local DB readiness check failed on $host" >&2
        db_failed=1
    fi
done
if [ "$db_failed" -ne 0 ]; then
    echo "One or more local DBs failed readiness check, exiting" >&2
    do_cleanup
    exit 1
fi

run_user_task &
task_pid=$!
wait_for_job_step "$task_pid"
JOB_RC=$?   # the training task's exit status: propagated as the job's, recorded for the chain

############################## CLEANUP

echo "User tasks completed (rc=$JOB_RC), starting cleanup"
do_cleanup
exit "$JOB_RC"
