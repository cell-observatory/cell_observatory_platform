#!/bin/bash
# Remove this job's shared memory on this node: the buffers it named psm_<job id>_*
# (COD_SHM_PREFIX, set by the cluster launchers). The user's other jobs on the node keep theirs.
# usage: clean_shm.sh [<job id>]  (default: $LSB_JOBID or $SLURM_JOB_ID)
job_id=${1:-${LSB_JOBID:-${SLURM_JOB_ID:-}}}
if [ -z "$job_id" ]; then
    echo "clean_shm.sh: no job id given and not under LSF or Slurm; nothing removed"
    exit 0
fi
echo "Removing job ${job_id}'s shared memory on $(hostname)"
find /dev/shm -maxdepth 1 -user "$(id -u)" -name "psm_${job_id}_*" -print -delete || true
