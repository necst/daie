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
Usage: $0 <arm|avx512> [fp32|bf16] [accuracy|entropy] [test options]

Default: fp32 accuracy all both

Accuracy arguments:
  [inv|exp2|log2|all] [safe|unsafe|both]
  --range START END     Test half-open bit-pattern range [START, END).
  --progress N          Print progress every N scalar values.

Entropy arguments:
  [safe|unsafe|both]
  --size N              Histogram length.
  --trials N            Number of random histograms.
  --max-count N         Per-bin upper bound.
  --seed S              32-bit RNG seed.

Examples:
  $0 arm fp32 accuracy all both --range 0x3f800000 0x3f801000
  $0 arm bf16 accuracy log2 unsafe --range 0x3f80 0x4000
  $0 arm bf16 entropy unsafe --size 1024 --trials 1000
  $0 avx512 fp32 accuracy log2 unsafe --range 0x00000000 0x01000000 --progress 1000000
EOF
}

if [[ $# -lt 1 ]]; then
    print_usage >&2
    exit 2
fi

target="$1"
shift

precision="fp32"
if [[ $# -gt 0 ]]; then
    case "$1" in
        fp32|bf16)
            precision="$1"
            shift
            ;;
    esac
fi

mode="accuracy"
if [[ $# -gt 0 ]]; then
    case "$1" in
        accuracy|entropy)
            mode="$1"
            shift
            ;;
    esac
fi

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
        case "${precision}" in
            fp32)
                CPU_DIR="${ROOT_DIR}/NEON_fp32"
                ;;
            bf16)
                CPU_DIR="${ROOT_DIR}/NEON_bf16"
                CFLAGS+=(
                    -march=armv8.6-a+bf16
                    -DDAIE_PRECISION_BF16
                )
                ;;
            *)
                echo "Unknown precision '${precision}'. Expected fp32 or bf16." >&2
                print_usage >&2
                exit 2
                ;;
        esac
        ;;
    avx512)
        case "${precision}" in
            fp32)
                CPU_DIR="${ROOT_DIR}/AVX512_fp32"
                ;;
            bf16)
                CPU_DIR="${ROOT_DIR}/AVX512_bf16"
                CFLAGS+=(
                    -mavx512bf16
                    -DDAIE_PRECISION_BF16
                )
                ;;
            *)
                echo "Unknown precision '${precision}'. Expected fp32 or bf16." >&2
                print_usage >&2
                exit 2
                ;;
        esac
        CFLAGS+=(
            -march=native
            -mavx512f
            -mfma
        )

        if [[ "${precision}" == "fp32" ]]; then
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
        fi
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
    if [[ "${mode}" == "accuracy" ]]; then
        if [[ "${precision}" == "bf16" ]]; then
            TEST_ARGS=(all unsafe)
        else
            TEST_ARGS=(all both)
        fi
    else
        if [[ "${precision}" == "bf16" ]]; then
            TEST_ARGS=(unsafe)
        else
            TEST_ARGS=(both)
        fi
    fi
fi

case "${mode}" in
    accuracy)
        TEST_SOURCE="${ROOT_DIR}/accuracy_test.c"
        OUT_BIN="${BUILD_DIR}/accuracy_test_${target}_${precision}"
        ;;
    entropy)
        TEST_SOURCE="${ROOT_DIR}/entropy_test.c"
        OUT_BIN="${BUILD_DIR}/entropy_test_${target}_${precision}"
        ;;
    *)
        echo "Unknown test mode '${mode}'. Expected accuracy or entropy." >&2
        print_usage >&2
        exit 2
        ;;
esac

if [[ ! -f "${CPU_DIR}/DAIE.c" || ! -f "${CPU_DIR}/DAIE.h" ]]; then
    if [[ "${target}" == "avx512" && "${precision}" == "bf16" ]]; then
        echo "AVX512 BF16 placeholder exists, but ${CPU_DIR}/DAIE.c and ${CPU_DIR}/DAIE.h are not implemented yet." >&2
    else
        echo "CPU implementation files not found in ${CPU_DIR}" >&2
    fi
    exit 1
fi

echo "=== Building ${target} ${precision} ${mode} test ==="
"${CC}" "${CFLAGS[@]}" \
    -I"${CPU_DIR}" \
    "${TEST_SOURCE}" \
    "${CPU_DIR}/DAIE.c" \
    -o "${OUT_BIN}" \
    "${LDFLAGS[@]}"

echo "Built ${OUT_BIN}"
echo ""
echo "=== Running ${target} ${precision} ${mode} test: ${TEST_ARGS[*]} ==="
"${OUT_BIN}" "${TEST_ARGS[@]}"
