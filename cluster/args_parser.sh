#!/bin/bash

echo "=== argv passed ==="
i=1; for a in "$@"; do printf '%2d: [%s]\n' "$i" "$a"; i=$((i+1)); done
echo "========================================="

while getopts ":a:b:c:d:e:f:g:m:n:o:p:q:r:s:t:j:x:y:z:" option; do
    case "${option}" in
    b)  bind=${OPTARG} ;;
    c)  cpus=${OPTARG} ;;
    d)  storage_server=${OPTARG} ;;
    e)  env=${OPTARG} ;;
    f)  database_sandbox=${OPTARG} ;;  # a cod_*_snapshot.tar.zst (pgdata/ inside)
    r)  postgres_image=${OPTARG} ;;    # SIF built from scripts/db/postgres.def
    g)  gpus=${OPTARG} ;;
    m)  mem=${OPTARG} ;;
    n)  nodes=${OPTARG} ;;
    o)  outdir=${OPTARG} ;;
    p)  partition=${OPTARG} ;;
    q)  object_store_memory=${OPTARG} ;;
    s)  workspace=${OPTARG} ;;
    t)  tasks=${OPTARG} ;;
    j)  jobname=${OPTARG} ;;
    x)  exclusive=${OPTARG} ;;
    y)  head_gpus=${OPTARG} ;;
    z)  head_cpus=${OPTARG} ;;
    *) echo "Did not supply the correct arguments"; exit 1 ;;
    esac
done
