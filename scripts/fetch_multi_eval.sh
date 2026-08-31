#!/bin/bash
# Pull mass-multi-eval results from the cluster to the local experiments dir.
#
# Fetches results.csv, eval_config.json/yaml, per-task PNG plots, and metadata
# (but NOT GIFs/videos by default — pass --with-videos to include them).
#
# Usage:
#   scripts/fetch_multi_eval.sh [--with-videos] [--host jz]
#
# Expects an SSH host alias (default: "jz") that resolves to Jean-Zay.
set -euo pipefail

HOST="jz"
WITH_VIDEOS=0
REMOTE_ROOT="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/mass-multi-eval"
LOCAL_ROOT="$(cd "$(dirname "$0")/.." && pwd)/experiments/mass-multi-eval"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-videos) WITH_VIDEOS=1; shift ;;
        --host)        HOST="$2"; shift 2 ;;
        --remote-root) REMOTE_ROOT="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "${LOCAL_ROOT}"

echo "Fetching from ${HOST}:${REMOTE_ROOT}/ -> ${LOCAL_ROOT}/"

RSYNC_OPTS=(-avz --progress --partial --prune-empty-dirs)

# Always fetch CSVs, configs, slurm logs, and metadata
INCLUDE_FILES=(
    '--include=*/'
    '--include=results.csv'
    '--include=eval_config.*'
    '--include=*.json'
    '--include=*.yaml'
    '--include=*.yml'
    '--include=*.out'
    '--include=*.err'
    '--include=*.log'
    '--include=*.png'
    '--include=*.svg'
    '--include=*.pdf'
)
EXCLUDE_FILES=(
    '--exclude=*.gif'
    '--exclude=*.mp4'
    '--exclude=*'
)

if [[ $WITH_VIDEOS -eq 1 ]]; then
    INCLUDE_FILES+=('--include=*.gif' '--include=*.mp4')
fi

rsync "${RSYNC_OPTS[@]}" \
    "${INCLUDE_FILES[@]}" \
    "${EXCLUDE_FILES[@]}" \
    "${HOST}:${REMOTE_ROOT}/" \
    "${LOCAL_ROOT}/"

echo "Done. Local root: ${LOCAL_ROOT}"
ls "${LOCAL_ROOT}/results" 2>/dev/null || true
