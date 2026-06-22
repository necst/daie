#!/bin/sh
if [ -z "${TEST_CPU_BASH_REEXEC:-}" ]; then
    TEST_CPU_BASH_REEXEC=1
    export TEST_CPU_BASH_REEXEC
    exec /bin/bash "$0" "$@"
fi

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/bin"
RESULTS_DIR="${ROOT_DIR}/results"
mkdir -p "${BUILD_DIR}" "${RESULTS_DIR}"

print_usage() {
    cat <<EOF
Usage: $0 <arm|avx512> [fp32|bf16] [--machine NAME] [--csv PATH] [--throughput PATH]

Always sweeps the full input bit-pattern range for inv / exp2 / log2 on the
selected backend, evaluating every DAIE candidate (safe + unsafe) and every
SLEEF variant (u35 + u10) available against scalar libm as the universal
reference. Emits two CSVs (defaults below) in append mode so multi-machine
results accumulate.

Defaults:
  --csv         ${RESULTS_DIR}/accuracy.csv
  --throughput  ${RESULTS_DIR}/throughput.csv
  --machine     gethostname() short name (or \$DAIE_MACHINE)
EOF
}

if [[ $# -lt 1 ]]; then
    print_usage >&2
    exit 2
fi

case "$1" in
    -h|--help) print_usage; exit 0 ;;
esac

target="$1"; shift
precision="fp32"
if [[ $# -gt 0 ]] && [[ "$1" == "fp32" || "$1" == "bf16" ]]; then
    precision="$1"; shift
fi

EXTRA_ARGS=()
ACC_CSV="${RESULTS_DIR}/accuracy.csv"
TPUT_CSV="${RESULTS_DIR}/throughput.csv"
MACHINE_ARG=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --csv)        ACC_CSV="$2"; shift 2 ;;
        --throughput) TPUT_CSV="$2"; shift 2 ;;
        --machine)    MACHINE_ARG=(--machine "$2"); shift 2 ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

CC="${CC:-gcc}"
CFLAGS=(-O3 -Wall -Wextra)
LDFLAGS=(-lm)

case "${target}" in
    arm)
        case "${precision}" in
            fp32)
                CPU_DIR="${ROOT_DIR}/NEON_fp32"
                CFLAGS+=(-march=native)
                ;;
            bf16)
                CPU_DIR="${ROOT_DIR}/NEON_bf16"
                CFLAGS+=(-march=armv8.6-a+bf16 -DDAIE_PRECISION_BF16)
                ;;
            *) echo "bad precision" >&2; exit 2 ;;
        esac
        ;;
    avx512)
        case "${precision}" in
            fp32)
                CPU_DIR="${ROOT_DIR}/AVX512_fp32"
                ;;
            bf16)
                CPU_DIR="${ROOT_DIR}/AVX512_bf16"
                CFLAGS+=(-mavx512bf16 -DDAIE_PRECISION_BF16)
                ;;
            *) echo "bad precision" >&2; exit 2 ;;
        esac
        CFLAGS+=(-march=native -mavx512f -mfma)
        ;;
    *) echo "Unknown target '${target}'." >&2; exit 2 ;;
esac

# SLEEF detection (fp32 paths only).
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
    elif [[ -f "/opt/homebrew/include/sleef.h" ]]; then
        SLEEF_PREFIX="/opt/homebrew"
    elif [[ -f "/usr/local/include/sleef.h" ]]; then
        SLEEF_PREFIX="/usr/local"
    fi
    if [[ -n "${SLEEF_PREFIX}" ]]; then
        CFLAGS+=(-DDAIE_ENABLE_SLEEF "-I${SLEEF_PREFIX}/include")
        LDFLAGS=("-L${SLEEF_PREFIX}/lib" -lsleef -lm)
        export LD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        export DYLD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
    else
        echo "warning: SLEEF not found; SLEEF u35/u10 candidates will be skipped." >&2
    fi
fi

if [[ ! -d "${CPU_DIR}" || ! -f "${CPU_DIR}/DAIE.c" || ! -f "${CPU_DIR}/DAIE.h" ]]; then
    echo "CPU implementation files not found in ${CPU_DIR}" >&2
    exit 1
fi

OUT_BIN="${BUILD_DIR}/accuracy_test_${target}_${precision}"
echo "=== Building ${target} ${precision} accuracy_test ==="
"${CC}" "${CFLAGS[@]}" \
    -I"${CPU_DIR}" \
    "${ROOT_DIR}/accuracy_test.c" \
    "${CPU_DIR}/DAIE.c" \
    -o "${OUT_BIN}" \
    "${LDFLAGS[@]}"
echo "Built ${OUT_BIN}"
echo ""

echo "=== Running ${target} ${precision} accuracy + throughput sweep ==="
"${OUT_BIN}" \
    --csv "${ACC_CSV}" \
    --throughput "${TPUT_CSV}" \
    ${MACHINE_ARG[@]+"${MACHINE_ARG[@]}"} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo ""
echo "Done. Appended rows to:"
echo "  ${ACC_CSV}"
echo "  ${TPUT_CSV}"
