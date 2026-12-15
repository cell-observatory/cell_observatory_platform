#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../.."

if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  source .env
fi

: "${NODE_LOCAL_STORE_ROOT:?NODE_LOCAL_STORE_ROOT must be set}"

scratch_root="${SCRATCH_ROOT:-$(dirname "$NODE_LOCAL_STORE_ROOT")}"
pgdb_root="${scratch_root}/pgdb"
instance_name="${SANDBOX_INSTANCE_NAME:-sandbox_pg}"

command -v apptainer >/dev/null 2>&1 || { echo "apptainer not found"; exit 1; }

echo "Stopping instance if present: $instance_name"
apptainer exec instance://"$instance_name" pg_ctl -D /var/lib/postgresql/data -m fast stop -w -t 30 >/dev/null 2>&1 || true
apptainer instance stop "$instance_name" >/dev/null 2>&1 || true

echo "Removing extracted snapshot and its copy: $pgdb_root"
rm -rf "$pgdb_root"