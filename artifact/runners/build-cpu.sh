#!/usr/bin/env bash
set -eu
if [[ $# != 2 ]]; then
    echo "Usage: $0 arm|avx512 fp32|bf16" >&2
    exit 2
fi
source_dir="$(cd "$(dirname "$0")/../source" && pwd)"
DAIE_BUILD_ONLY=1 exec bash "$source_dir/test_cpu.sh" "$1" "$2"
