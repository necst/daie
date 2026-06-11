#!/bin/sh
if [ -z "${RUN_COMPARE_ALL_BASH_REEXEC:-}" ]; then
    if [ -n "${LD_LIBRARY_PATH:-}" ]; then
        old_ifs=$IFS
        IFS=:
        cleaned_ld_path=
        conda_lib="${CONDA_PREFIX:+${CONDA_PREFIX}/lib}"
        base_conda_lib="${HOME}/miniconda3/lib"
        for path_entry in $LD_LIBRARY_PATH; do
            case "${path_entry}" in
                ""|"${conda_lib}"|"${base_conda_lib}")
                    continue
                    ;;
            esac
            if [ -z "${cleaned_ld_path}" ]; then
                cleaned_ld_path="${path_entry}"
            else
                cleaned_ld_path="${cleaned_ld_path}:${path_entry}"
            fi
        done
        IFS=$old_ifs
        LD_LIBRARY_PATH="${cleaned_ld_path}"
        export LD_LIBRARY_PATH
    fi

    RUN_COMPARE_ALL_BASH_REEXEC=1
    export RUN_COMPARE_ALL_BASH_REEXEC
    exec /bin/bash "$0" "$@"
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/bin"
mkdir -p "${BUILD_DIR}"

CFLAGS=(
    -O3
    -march=native
    -Wall
    -Wextra
)

print_usage() {
    cat <<EOF
Usage: $0 [inv|exp2|log2] [safe|unsafe|both] [start_bits] [end_bits_exclusive] [progress_interval]
       $0 --smoke
       $0 --bench-all [samples] [bench_iters]
       $0 --build-only

Default:
  Build the NEON/libc comparison harness and run small smoke ranges for inv, log2, and exp2.

Examples:
  $0
  $0 --bench-all
  $0 --bench-all 1048576 1048576
  $0 log2 both 0x3f800000 0x3f801000 1000000
  $0 inv unsafe 0x00000000 0x01000000
EOF
}

RUN_SMOKE=1
RUN_SINGLE=0
BUILD_ONLY=0
BENCH_ALL=0
BENCH_ARGS=()
ACCURACY_ARGS=()

if [[ $# -gt 0 ]]; then
    case "$1" in
        -h|--help)
            print_usage
            exit 0
            ;;
        --smoke|--bench-only|--with-exhaustive-smoke)
            RUN_SMOKE=1
            shift
            ;;
        --build-only)
            RUN_SMOKE=0
            BUILD_ONLY=1
            shift
            ;;
        --bench-all)
            RUN_SMOKE=0
            BENCH_ALL=1
            shift
            BENCH_ARGS=("$@")
            ;;
        --exhaustive|--exhaustive-only)
            RUN_SMOKE=0
            RUN_SINGLE=1
            shift
            ACCURACY_ARGS=("$@")
            ;;
        *)
            RUN_SMOKE=0
            RUN_SINGLE=1
            ACCURACY_ARGS=("$@")
            ;;
    esac
fi

OUT_BIN="${BUILD_DIR}/accuracy_test"
ENTROPY_BIN="${BUILD_DIR}/entropy_test"
SOFTMAX_BIN="${BUILD_DIR}/softmax_test"
BENCH_BIN="${BUILD_DIR}/test_all_functions_neon"

echo "=== Building accuracy NEON harness ==="
gcc "${CFLAGS[@]}" \
    -I"${SCRIPT_DIR}" \
    "${ROOT_DIR}/accuracy_test.c" \
    "${SCRIPT_DIR}/DAIE.c" \
    -o "${OUT_BIN}" \
    -lm

echo "Built ${OUT_BIN}"

echo ""
echo "=== Building entropy NEON harness ==="
gcc "${CFLAGS[@]}" \
    -I"${SCRIPT_DIR}" \
    "${ROOT_DIR}/entropy_test.c" \
    "${SCRIPT_DIR}/DAIE.c" \
    -o "${ENTROPY_BIN}" \
    -lm
echo "Built ${ENTROPY_BIN}"

echo ""
echo "=== Building softmax NEON harness ==="
gcc "${CFLAGS[@]}" \
    -I"${SCRIPT_DIR}" \
    "${ROOT_DIR}/softmax_test.c" \
    "${SCRIPT_DIR}/DAIE.c" \
    -o "${SOFTMAX_BIN}" \
    -lm
echo "Built ${SOFTMAX_BIN}"

if [[ "${BENCH_ALL}" -eq 1 ]]; then
    echo ""
    echo "=== Building all-function NEON latency/accuracy harness ==="
    gcc "${CFLAGS[@]}" \
        "${SCRIPT_DIR}/test_all_functions_neon.c" \
        "${SCRIPT_DIR}/DAIE.c" \
        -o "${BENCH_BIN}" \
        -lm
    echo "Built ${BENCH_BIN}"
    echo ""
    echo "=== Running all-function NEON latency/accuracy harness ==="
    "${BENCH_BIN}" "${BENCH_ARGS[@]}"
    exit 0
fi

if [[ "${BUILD_ONLY}" -eq 1 ]]; then
    exit 0
fi

if [[ "${RUN_SINGLE}" -eq 1 ]]; then
    if [[ ${#ACCURACY_ARGS[@]} -eq 0 ]]; then
        echo "Missing accuracy-test arguments." >&2
        print_usage >&2
        exit 2
    fi
    log_name="${BUILD_DIR}/accuracy_test_${ACCURACY_ARGS[0]}.out"
    echo ""
    echo "=== Running accuracy test: ${ACCURACY_ARGS[*]} ==="
    "${OUT_BIN}" "${ACCURACY_ARGS[@]}" | tee "${log_name}"
fi

if [[ "${RUN_SMOKE}" -eq 1 ]]; then
    echo ""
    echo "=== Running accuracy smoke ranges ==="
    "${OUT_BIN}" inv both 0x3f800000 0x3f800100 0 | tee "${BUILD_DIR}/accuracy_test_inv_smoke.out"
    "${OUT_BIN}" log2 both 0x3f800000 0x3f800100 0 | tee "${BUILD_DIR}/accuracy_test_log2_smoke.out"
    "${OUT_BIN}" exp2 both 0x3f800000 0x3f800100 0 | tee "${BUILD_DIR}/accuracy_test_exp2_smoke.out"

    echo ""
    echo "=== Running entropy smoke ==="
    "${ENTROPY_BIN}" both --size 1024 --trials 200 --seed 0xC0FFEE | tee "${BUILD_DIR}/entropy_test_smoke.out"

    echo ""
    echo "=== Running softmax smoke ==="
    "${SOFTMAX_BIN}" both --size 1024 --trials 100 --seed 0xC0FFEE | tee "${BUILD_DIR}/softmax_test_smoke.out"
fi

echo ""
echo "Completed requested NEON fp32 accuracy comparisons."
