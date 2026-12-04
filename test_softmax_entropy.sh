#!/bin/sh
set -eu
repo_root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DAIE_CPU_ROOT="$repo_root" DAIE_CPU_RESULTS_DIR="$repo_root/results" \
    exec "$repo_root/artifact/source/test_softmax_entropy.sh" "$@"
