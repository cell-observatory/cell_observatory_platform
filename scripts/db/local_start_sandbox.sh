#!/usr/bin/env bash
set -euo pipefail

# Derive the repo root from this script's own location so the same script
# works both from a host shell (local testing on a GPU node) and from inside
# the apptainer image (where the repo is bind-mounted to
# /workspace/cell_observatory_platform). The previous hardcoded container
# path made host-side execution impossible, which forced local runs through
# the SLURM-only `ray_local_cluster.sh` apptainer wrap.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

if [[ -f .env ]]; then
  source .env
fi

# DATABASE_SNAPSHOT: a cod_*_snapshot.tar.zst (pgdata/ inside);
# POSTGRES_IMAGE: a SIF built from scripts/db/postgres.def.
shared=/groups/betzig/betziglab/CellObservatoryData
DATABASE_SNAPSHOT="${DATABASE_SNAPSHOT:-${shared}/cod/db_snapshots/cod_20261105_0529453b9cf1_janelia_snapshot.tar.zst}"
POSTGRES_IMAGE="${POSTGRES_IMAGE:-${shared}/apptainer_images/postgres17_noble.sif}"
: "${SUPABASE_LOCAL_PORT:?SUPABASE_LOCAL_PORT must be set}"
: "${NODE_LOCAL_STORE_ROOT:?NODE_LOCAL_STORE_ROOT must be set}"

scratch_root="${SCRATCH_ROOT:-$(dirname "$NODE_LOCAL_STORE_ROOT")}"
pgdb_root="${scratch_root}/pgdb"
pgdata_dir="${pgdb_root}/pgdata"
pgrun_dir="${pgdb_root}/run"
snapshot_tar="${pgdb_root}/snapshot.tar.zst"
instance_name="${SANDBOX_INSTANCE_NAME:-sandbox_pg}"
wait_seconds="${SANDBOX_WAIT_SECONDS:-60}"

# The snapshot's pg_hba.conf trusts loopback only.
SUPABASE_LOCAL_HOST=127.0.0.1
SUPABASE_LOCAL_URI="postgresql://postgres:postgres@${SUPABASE_LOCAL_HOST}:${SUPABASE_LOCAL_PORT}/postgres"
export SUPABASE_LOCAL_HOST
export SUPABASE_LOCAL_URI

command -v apptainer >/dev/null 2>&1 || { echo "apptainer not found"; exit 1; }
command -v rsync >/dev/null 2>&1 || { echo "rsync not found"; exit 1; }
command -v tar >/dev/null 2>&1 || { echo "tar not found"; exit 1; }

mkdir -p "$pgrun_dir" "$NODE_LOCAL_STORE_ROOT"

echo "Stopping old instance if present: $instance_name"
apptainer instance stop "$instance_name" >/dev/null 2>&1 || true

echo "Copying snapshot to $snapshot_tar"
rsync -av --no-group --progress "$DATABASE_SNAPSHOT" "$snapshot_tar"

echo "Extracting pgdata under $pgdb_root"
rm -rf "$pgdata_dir"
zstd -d -c "$snapshot_tar" | tar -xf - -C "$pgdb_root" pgdata

if [[ ! -f "$pgdata_dir/PG_VERSION" ]]; then
  echo "No pgdata/ in $DATABASE_SNAPSHOT: expected a cod_*_snapshot.tar.zst"
  exit 1
fi
rm -f "$pgrun_dir"/.s.PGSQL.*

echo "Starting Postgres Apptainer instance: $instance_name"
env -u APPTAINER_BIND \
    -u APPTAINER_BINDPATH \
    -u SINGULARITY_BIND \
    -u SINGULARITY_BINDPATH \
    apptainer instance start \
      --no-mount proc \
      --bind "$pgdata_dir":/var/lib/postgresql/data \
      --bind "$pgrun_dir":/var/run/postgresql \
      "$POSTGRES_IMAGE" \
      "$instance_name"

echo "Launching Postgres inside instance: $instance_name"
apptainer exec instance://"$instance_name" postgres \
    -D /var/lib/postgresql/data \
    -c "listen_addresses=127.0.0.1" \
    -c "port=${SUPABASE_LOCAL_PORT}" &

echo "Waiting for Postgres on $SUPABASE_LOCAL_URI"
ready=0
for ((i=0; i<wait_seconds; i+=2)); do
  if apptainer exec instance://"$instance_name" pg_isready -h 127.0.0.1 -p "$SUPABASE_LOCAL_PORT" -U postgres -d postgres >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done

if [[ "$ready" -ne 1 ]]; then
  echo "Postgres did not become ready in ${wait_seconds}s"
  echo "Instance status:"
  apptainer instance list || true
  exit 1
fi

echo "Database is up"
apptainer exec instance://"$instance_name" psql "$SUPABASE_LOCAL_URI" --command="SELECT 1;"