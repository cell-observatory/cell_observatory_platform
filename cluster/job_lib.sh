#!/usr/bin/env bash
# Helpers shared by the ray_*_cluster.sh launchers and the Ray start scripts. Source it;
# it only defines functions.

# port_in_use <port>
#   True when a TCP socket on this host uses <port>. Uses ss, else netstat (helix has no
#   netstat), else a connect to this host's loopback and primary address.
port_in_use() {
    local port=$1 addr
    if command -v ss >/dev/null 2>&1; then
        [ -n "$(ss -Htan "sport = :$port" 2>/dev/null)" ]
        return
    fi
    if command -v netstat >/dev/null 2>&1; then
        netstat -tan 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${port}\$"
        return
    fi
    for addr in 127.0.0.1 $(hostname -I 2>/dev/null | awk '{print $1}'); do
        (exec 3<>"/dev/tcp/$addr/$port") 2>/dev/null && return 0
    done
    return 1
}

# getfreeport [<port> ...]
#   A random port in 20000-59999 that no socket uses and that is not one of the given
#   ports (picked earlier for this job but not bound yet).
getfreeport() {
    local port taken
    while :; do
        port=$(( (RANDOM % 40000) + 20000 ))
        port_in_use "$port" && continue
        for taken in "$@"; do
            [ "$port" = "$taken" ] && continue 2
        done
        echo "$port"
        return
    done
}

# wait_for_head <timeout_seconds> <head_pid> <check command...>
#   Run <check command> every 3 s until it succeeds. Fail when <head_pid> (the background
#   process that starts the head) has exited, or after <timeout_seconds>.
wait_for_head() {
    local timeout=$1 head_pid=$2
    shift 2
    local start=$SECONDS
    until "$@"; do
        if ! kill -0 "$head_pid" 2>/dev/null; then
            echo "Ray head process (pid $head_pid) exited before the head came up" >&2
            return 1
        fi
        if (( SECONDS - start >= timeout )); then
            echo "Ray head did not come up within ${timeout}s" >&2
            return 1
        fi
        echo "Waiting for head node..."
        sleep 3
    done
}

# stop_ray_started_here <ray_start_pid> <ray_temp_dir>
#   Stop the Ray node this job started, and only it: `ray stop` kills every Ray process
#   the user owns on the node, other jobs' included. SIGTERM to `ray start --block` stops
#   its node; anything left is found by this job's temp dir in its command line.
stop_ray_started_here() {
    local ray_pid=$1 temp_dir=$2
    if [ -n "$ray_pid" ] && kill -0 "$ray_pid" 2>/dev/null; then
        kill -TERM "$ray_pid" 2>/dev/null || true
        for _ in $(seq 30); do
            kill -0 "$ray_pid" 2>/dev/null || break
            sleep 1
        done
    fi
    pkill -TERM -f -- "${temp_dir}/session_" 2>/dev/null || true
    pkill -TERM -f -- "--temp-dir=${temp_dir}( |\$)" 2>/dev/null || true
}
