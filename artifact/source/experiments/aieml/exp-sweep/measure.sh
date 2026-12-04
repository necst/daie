#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for op in 2; do
  for impl in 0 1 2 3; do
    if [[ "$op,$impl" == "1,2" ]]; then continue; fi
    for rep in {0..9}; do
      ./host "$op" "$impl" "$rep" > "numeric_${op}_${impl}_${rep}.csv" 2> "hardware_${op}_${impl}_${rep}.log"
    done
  done
done
python3 summarize.py
