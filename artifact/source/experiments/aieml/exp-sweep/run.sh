#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

sizes=(16 32 64 128 256 512 1024 2048)
if (( $# )); then sizes=("$@"); fi
for n in "${sizes[@]}"; do
  echo "Measuring $n elements"
  mkdir -p "n$n"
  cp kernel.cc graph.py host.cc run_one.sh measure.sh summarize.py "n$n/"
  ELEMENTS="$n" bash "n$n/run_one.sh" > "n$n/run.log" 2>&1
  tail -n 4 "n$n/run.log"
done
if [[ ${BUILD_ONLY:-0} != 1 ]]; then python3 plot.py "${sizes[@]}"; fi
