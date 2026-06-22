#!/bin/sh
if [ -z "${TEST_SOFTMAX_ENTROPY_BASH_REEXEC:-}" ]; then
    TEST_SOFTMAX_ENTROPY_BASH_REEXEC=1
    export TEST_SOFTMAX_ENTROPY_BASH_REEXEC
    exec /bin/bash "$0" "$@"
fi

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/bin"
mkdir -p "${BUILD_DIR}"

print_usage() {
    cat <<EOF
Usage: $0 <arm|avx512> [fp32|bf16] <vector_size> [safe|unsafe|both] [softmax|entropy|both] [extra options]

Builds the softmax and entropy harnesses for the requested backend, then
runs each one at the given vector size. The third argument selects which
log2/exp variant (DAIE safe, DAIE unsafe, or both) to compare against the
SLEEF / libm baseline; default is "both".

Defaults:
  precision = fp32
  variant   = both
  workload  = both    (run softmax and entropy)
  trials    = 200 (softmax), 1000 (entropy)   -- override with --trials N

Extra options are forwarded verbatim to each harness, e.g.:
  --trials N       Number of random trials.
  --seed S         32-bit RNG seed.
  --lo X / --hi X  (softmax only) input range bounds.
  --max-count N    (entropy only) per-bin upper bound.

Examples:
  $0 arm 1024
  $0 arm bf16 1024 unsafe
  $0 avx512 4096 unsafe
  $0 arm 2048 both softmax --trials 500 --lo -16 --hi 16
  $0 avx512 8192 both entropy --trials 2000 --seed 0xC0FFEE
EOF
}

if [[ $# -lt 2 ]]; then
    print_usage >&2
    exit 2
fi

case "$1" in
    -h|--help)
        print_usage
        exit 0
        ;;
esac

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

if [[ $# -lt 1 ]]; then
    print_usage >&2
    exit 2
fi

vector_size="$1"
shift

variant="both"
if [[ $# -gt 0 && "$1" != --* ]]; then
    case "$1" in
        safe|unsafe|both|fast|checked)
            variant="$1"
            shift
            ;;
    esac
fi

workload="both"
if [[ $# -gt 0 && "$1" != --* ]]; then
    case "$1" in
        softmax|entropy|both)
            workload="$1"
            shift
            ;;
    esac
fi

if ! [[ "${vector_size}" =~ ^[0-9]+$ ]] || [[ "${vector_size}" -le 0 ]]; then
    echo "vector_size must be a positive integer, got '${vector_size}'" >&2
    exit 2
fi

EXTRA_ARGS=("$@")

CC="${CC:-gcc}"
CFLAGS=(
    -O3
    -Wall
    -Wextra
)
LDFLAGS=(
    -lm
)

resolve_sleef_prefix() {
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
    elif [[ -f "/opt/homebrew/include/sleef.h" ]]; then
        SLEEF_PREFIX="/opt/homebrew"
    elif [[ -f "/usr/local/include/sleef.h" ]]; then
        SLEEF_PREFIX="/usr/local"
    fi
}

case "${target}" in
    arm)
        case "${precision}" in
            fp32)
                CPU_DIR="${ROOT_DIR}/NEON_fp32"
                CFLAGS+=(-march=native)

                resolve_sleef_prefix
                if [[ -z "${SLEEF_PREFIX}" ]]; then
                    echo "SLEEF not found. Set SLEEF_ROOT, install SLEEF in CONDA_PREFIX, or 'brew install sleef'." >&2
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
        SOFTMAX_BIN="${BUILD_DIR}/softmax_test_arm_${precision}"
        ENTROPY_BIN="${BUILD_DIR}/entropy_test_arm_${precision}"
        if [[ "${precision}" == "fp32" ]]; then
            SOFTMAX_BIN="${BUILD_DIR}/softmax_test_arm"
            ENTROPY_BIN="${BUILD_DIR}/entropy_test_arm"
        fi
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
        SOFTMAX_BIN="${BUILD_DIR}/softmax_test_avx512_${precision}"
        ENTROPY_BIN="${BUILD_DIR}/entropy_test_avx512_${precision}"
        if [[ "${precision}" == "fp32" ]]; then
            SOFTMAX_BIN="${BUILD_DIR}/softmax_test_avx512"
            ENTROPY_BIN="${BUILD_DIR}/entropy_test_avx512"
        fi
        CFLAGS+=(
            -march=native
            -mavx512f
            -mfma
        )

        if [[ "${precision}" == "fp32" ]]; then
            resolve_sleef_prefix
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
if [[ ! -f "${CPU_DIR}/DAIE.c" || ! -f "${CPU_DIR}/DAIE.h" ]]; then
    if [[ "${target}" == "avx512" && "${precision}" == "bf16" ]]; then
        echo "AVX512 BF16 placeholder exists, but ${CPU_DIR}/DAIE.c and ${CPU_DIR}/DAIE.h are not implemented yet." >&2
    else
        echo "CPU implementation files not found in ${CPU_DIR}" >&2
    fi
    exit 1
fi

build_harness() {
    local src="$1"
    local out="$2"
    echo "=== Building $(basename "${out}") (${target}) ==="
    "${CC}" "${CFLAGS[@]}" \
        -I"${CPU_DIR}" \
        "${src}" \
        "${CPU_DIR}/DAIE.c" \
        -o "${out}" \
        "${LDFLAGS[@]}"
    echo "Built ${out}"
    echo ""
}

run_harness() {
    local label="$1"
    local bin="$2"
    local log="${bin}_size${vector_size}_${variant}.out"
    echo "=== Running ${label}: precision=${precision} variant=${variant} size=${vector_size} ==="
    "${bin}" "${variant}" --size "${vector_size}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} | tee "${log}"
    echo ""
}

run_softmax=0
run_entropy=0
case "${workload}" in
    softmax) run_softmax=1 ;;
    entropy) run_entropy=1 ;;
    both)    run_softmax=1; run_entropy=1 ;;
esac

if [[ "${run_softmax}" -eq 1 ]]; then
    build_harness "${ROOT_DIR}/softmax_test.c" "${SOFTMAX_BIN}"
fi
if [[ "${run_entropy}" -eq 1 ]]; then
    build_harness "${ROOT_DIR}/entropy_test.c" "${ENTROPY_BIN}"
fi

if [[ "${run_softmax}" -eq 1 ]]; then
    run_harness "softmax (${target}, exp variant=${variant})" "${SOFTMAX_BIN}"
fi
if [[ "${run_entropy}" -eq 1 ]]; then
    run_harness "entropy (${target}, log2 variant=${variant})" "${ENTROPY_BIN}"
fi

echo "Completed ${workload} test(s) on ${target} precision=${precision} at vector_size=${vector_size}."
