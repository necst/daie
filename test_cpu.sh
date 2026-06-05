#!/bin/sh
if [ -z "${TEST_CPU_BASH_REEXEC:-}" ]; then
    TEST_CPU_BASH_REEXEC=1
    export TEST_CPU_BASH_REEXEC
    exec /bin/bash "$0" "$@"
fi

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/bin"
mkdir -p "${BUILD_DIR}"

print_usage() {
    cat <<EOF
Usage: $0 <arm|avx512> [inv|exp2|log2|all] [safe|unsafe|both] [test options]

Default test arguments: all both
Common test options:
  --range START END     Test half-open FP32 bit-pattern range [START, END).
  --progress N          Print progress every N scalar values.

Examples:
  $0 arm all both --range 0x3f800000 0x3f801000
  $0 avx512 log2 unsafe --range 0x00000000 0x01000000 --progress 1000000
EOF
}

if [[ $# -lt 1 ]]; then
    print_usage >&2
    exit 2
fi

target="$1"
shift

CC="${CC:-gcc}"
CFLAGS=(
    -O3
    -Wall
    -Wextra
)
LDFLAGS=(
    -lm
)

case "${target}" in
    arm)
        CPU_DIR="${ROOT_DIR}/NEON_fp32"
        OUT_BIN="${BUILD_DIR}/accuracy_test_arm"
        ;;
    avx512)
        CPU_DIR="${ROOT_DIR}/AVX512_fp32"
        OUT_BIN="${BUILD_DIR}/accuracy_test_avx512"
        CFLAGS+=(
            -march=native
            -mavx512f
            -mfma
        )

        SLEEF_PREFIX=""
        if [[ -n "${SLEEF_ROOT:-}" && -f "${SLEEF_ROOT}/include/sleef.h" ]]; then
            SLEEF_PREFIX="${SLEEF_ROOT}"
        elif [[ -n "${SLEEF_ROOT:-}" && -f "${SLEEF_ROOT}/build/include/sleef.h" ]]; then
            SLEEF_PREFIX="${SLEEF_ROOT}/build"
        elif [[ -n "${CONDA_PREFIX:-}" && -f "${CONDA_PREFIX}/include/sleef.h" ]]; then
            SLEEF_PREFIX="${CONDA_PREFIX}"
        elif [[ -f "${HOME}/miniconda3/include/sleef.h" ]]; then
            SLEEF_PREFIX="${HOME}/miniconda3"
        elif [[ -f "${HOME}/sleef/include/sleef.h" ]]; then
            SLEEF_PREFIX="${HOME}/sleef"
        elif [[ -f "${HOME}/sleef/build/include/sleef.h" ]]; then
            SLEEF_PREFIX="${HOME}/sleef/build"
        fi

        if [[ -z "${SLEEF_PREFIX}" ]]; then
            echo "SLEEF not found. Set SLEEF_ROOT or install SLEEF in CONDA_PREFIX." >&2
            exit 1
        fi

        CFLAGS+=(
            -DDAIE_ENABLE_SLEEF
            "-I${SLEEF_PREFIX}/include"
        )
        LDFLAGS=(
            "-L${SLEEF_PREFIX}/lib"
            -lsleef
            -lm
        )
        export LD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        export DYLD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
        ;;
    -h|--help)
        print_usage
        exit 0
        ;;
    *)
        echo "Unknown target '${target}'. Expected arm or avx512." >&2
        print_usage >&2
        exit 2
        ;;
esac

if [[ ! -d "${CPU_DIR}" ]]; then
    echo "CPU implementation directory not found: ${CPU_DIR}" >&2
    exit 1
fi

TEST_ARGS=("$@")
if [[ ${#TEST_ARGS[@]} -eq 0 ]]; then
    TEST_ARGS=(all both)
fi

echo "=== Building ${target} accuracy test ==="
"${CC}" "${CFLAGS[@]}" \
    -I"${CPU_DIR}" \
    "${ROOT_DIR}/accuracy_test.c" \
    "${CPU_DIR}/DAIE.c" \
    -o "${OUT_BIN}" \
    "${LDFLAGS[@]}"

echo "Built ${OUT_BIN}"
echo ""
echo "=== Running ${target} accuracy test: ${TEST_ARGS[*]} ==="
"${OUT_BIN}" "${TEST_ARGS[@]}"
