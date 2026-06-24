#!/bin/sh
if [ -z "${BENCH_BASH_REEXEC:-}" ]; then
    BENCH_BASH_REEXEC=1
    export BENCH_BASH_REEXEC
    exec /bin/bash "$0" "$@"
fi
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPU_DIR="${ROOT_DIR}/NEON_fp32"
BUILD_DIR="${ROOT_DIR}/bin"
mkdir -p "${BUILD_DIR}"

CC="${CC:-clang}"
CFLAGS=(-O3 -Wall -Wextra -march=native -ffp-contract=fast)
LDFLAGS=(-lm)

OUT_BIN="${BUILD_DIR}/bench_log2_bitreduce"

echo "=== Building log2 bit-reduce micro-benchmark ==="
"${CC}" "${CFLAGS[@]}" \
    -I"${CPU_DIR}" \
    "${ROOT_DIR}/bench_log2_bitreduce.c" \
    "${CPU_DIR}/DAIE.c" \
    "${CPU_DIR}/DAIE_log2_bitreduce.c" \
    -o "${OUT_BIN}" \
    "${LDFLAGS[@]}"
echo "Built ${OUT_BIN}"
echo ""

echo "=== Running ==="
"${OUT_BIN}"
