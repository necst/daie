#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 arm|avx512 log|exp|inv fresh|archived NEW_OUTPUT_DIR" >&2
    exit 2
fi
host=$1 family=$2 mode=$3 out=$4
root="$(cd "$(dirname "$0")/.." && pwd)"
data="$root/evidence/results"
case "$host" in
    arm) prefix="$data/arm_seven_function_exhaustive_" ;;
    avx512) prefix="$data/x86-stellar-20260728-142643/" ;;
    *) exit 2 ;;
esac
case "$family" in
    log) functions=(log2 log log10) ;;
    exp) functions=(exp2 exp exp10) ;;
    inv) functions=(inv) ;;
    *) exit 2 ;;
esac
case "$mode" in
    fresh|archived) ;;
    *) exit 2 ;;
esac
mkdir -- "$out"
if [[ "$mode" == fresh ]]; then
    "$root/runners/build-cpu.sh" "$host" fp32
    prefix="$out/"
    for fn in "${functions[@]}"; do
        "$root/source/bin/accuracy_test_${host}_fp32" --function "$fn" \
            --csv "${prefix}accuracy.csv" --throughput "${prefix}throughput.csv" \
            --error-by-area "${prefix}error_by_area.csv"
    done
fi
python3 "$root/runners/compare-cpu.py" "$root/reference/cpu-tables.csv" "$host" "$prefix" "${functions[@]}" | tee "$out/comparison.csv"
