#!/usr/bin/env bash
set -eu
runner="$(dirname "$0")/../source/experiments/vck5000_sparse_dense/run.py"
exec python3 "$runner" "$@"
