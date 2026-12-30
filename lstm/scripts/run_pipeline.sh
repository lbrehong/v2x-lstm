#!/usr/bin/env bash
#
# Thin shell wrapper around `python -m run_pipeline`.
#
# Preserves backward compatibility with legacy shell invocations (including
# quoted `--rats "5g pc5 dsrc"` strings) while inheriting all flags, defaults,
# path resolution, and isolated `output/run_...` directories from
# `run_pipeline.py`.
#
# Usage examples:
#   ./scripts/run_pipeline.sh --raw_data /path/to/raw_logs \
#                             --data /path/to/trimmed_logs \
#                             --model lstm --seed 42
#   ./scripts/run_pipeline.sh --data /path/to/trimmed_logs \
#                             --model lstm --num_vehicles 20 --seed 42
#   ./scripts/run_pipeline.sh --help
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON:-python}"

# Translate legacy quoted `--rats "5g pc5 dsrc"` into nargs="+" tokens while
# passing unquoted `--rats 5g pc5 dsrc` and all other flags through unchanged.
ARGS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--rats" && $# -ge 2 ]]; then
        ARGS+=("--rats")
        read -r -a _rat_tokens <<< "$2"
        ARGS+=("${_rat_tokens[@]}")
        shift 2
    else
        ARGS+=("$1")
        shift
    fi
done

export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
exec "$PYTHON_BIN" -m run_pipeline "${ARGS[@]}"
