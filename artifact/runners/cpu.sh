#!/usr/bin/env bash
set -eu
if [[ $# -lt 4 ]]; then
  echo "Usage: $0 arm|avx512 fp32|bf16 primitives|applications NEW_OUTPUT_DIR [primitive options...]" >&2
  exit 2
fi
target=$1
precision=$2
suite=$3
output=$4
shift 4
source_dir="$(cd "$(dirname "$0")/../source" && pwd)"
case "$suite" in
  primitives) ;;
  applications) [[ $# -eq 0 ]] || exit 2 ;;
  *) exit 2 ;;
esac
mkdir -- "$output"
output="$(cd "$output" && pwd)"
cd "$source_dir"
case "$suite" in
  primitives)
    exec bash test_cpu.sh "$target" "$precision" "$@" --csv "$output/accuracy.csv" --error-by-area "$output/error_by_area.csv" --throughput "$output/throughput.csv" ;;
  applications)
    exec bash test_softmax_entropy.sh "$target" "$precision" both --csv "$output/applications.csv" ;;
esac
