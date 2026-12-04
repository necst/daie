#!/bin/sh
if [ -z "${TEST_CPU_BASH_REEXEC:-}" ]; then
    TEST_CPU_BASH_REEXEC=1
    export TEST_CPU_BASH_REEXEC
    exec /bin/bash "$0" "$@"
fi

set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${DAIE_CPU_ROOT:-${SOURCE_DIR}}"
BUILD_DIR="${ROOT_DIR}/bin"
RESULTS_DIR="${DAIE_CPU_RESULTS_DIR:-${BUILD_DIR}/results}"
mkdir -p "${BUILD_DIR}" "${RESULTS_DIR}"

print_usage() {
    cat <<EOF
Usage: $0 <arm|avx512> [fp32|bf16] [--machine NAME] [--csv PATH]
       [--error-by-area PATH] [--throughput PATH]
       [--function log2|log|log10|exp2|exp|exp10|inv]
       [--sample-count N] [--abs-max X]

Tests log2 / log / log10 / exp2 / exp / exp10 / inv on the selected backend,
evaluating every DAIE candidate and available SLEEF, Highway, and Accelerate
comparison against scalar libm. The default is an exhaustive bit-pattern
sweep; --sample-count selects an evenly spaced full-bitspace sample.

Defaults:
  --csv         ${RESULTS_DIR}/accuracy.csv
  --error-by-area ${RESULTS_DIR}/error_by_input_area.csv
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
AREA_CSV="${RESULTS_DIR}/error_by_input_area.csv"
TPUT_CSV="${RESULTS_DIR}/throughput.csv"
MACHINE_ARG=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --csv)        ACC_CSV="$2"; shift 2 ;;
        --error-by-area) AREA_CSV="$2"; shift 2 ;;
        --throughput) TPUT_CSV="$2"; shift 2 ;;
        --machine)    MACHINE_ARG=(--machine "$2"); shift 2 ;;
        *)            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

CC="${CC:-gcc}"
CXX="${CXX:-g++}"
CFLAGS=(-O3 -Wall -Wextra)
CXXFLAGS=(-O3 -Wall -Wextra -std=c++17)
LDFLAGS=(-lm)

case "${target}" in
    arm)
        case "${precision}" in
            fp32)
                CPU_DIR="${ROOT_DIR}/NEON_fp32"
                CFLAGS+=(-march=native)
                CXXFLAGS+=(-march=native)
                ;;
            bf16)
                CPU_DIR="${ROOT_DIR}/NEON_bf16"
                CFLAGS+=(-march=armv8.6-a+bf16 -DDAIE_PRECISION_BF16)
                CXXFLAGS+=(-march=armv8.6-a+bf16 -DDAIE_PRECISION_BF16)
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
                CXXFLAGS+=(-mavx512bf16 -DDAIE_PRECISION_BF16)
                ;;
            *) echo "bad precision" >&2; exit 2 ;;
        esac
        CFLAGS+=(-march=native -mavx512f -mfma)
        CXXFLAGS+=(-march=native -mavx512f -mfma)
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
        LDFLAGS=("-L${SLEEF_PREFIX}/lib" -lsleef "${LDFLAGS[@]}")
        export LD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        export DYLD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
    else
        echo "warning: SLEEF not found; SLEEF u35/u10 candidates will be skipped." >&2
    fi
fi

# Highway detection (fp32 paths only). Highway's math contrib is header-only,
# so we only need an include path; the wrapper TU links statically.
HIGHWAY_INC=""
if [[ "${precision}" == "fp32" ]]; then
    if [[ -n "${HIGHWAY_ROOT:-}" && -f "${HIGHWAY_ROOT}/hwy/highway.h" ]]; then
        HIGHWAY_INC="${HIGHWAY_ROOT}"
    elif [[ -n "${HIGHWAY_ROOT:-}" && -f "${HIGHWAY_ROOT}/include/hwy/highway.h" ]]; then
        HIGHWAY_INC="${HIGHWAY_ROOT}/include"
    elif [[ -f "${HOME}/Projects/highway/hwy/highway.h" ]]; then
        HIGHWAY_INC="${HOME}/Projects/highway"
    elif [[ -f "${HOME}/highway/hwy/highway.h" ]]; then
        HIGHWAY_INC="${HOME}/highway"
    elif [[ -n "${CONDA_PREFIX:-}" && -f "${CONDA_PREFIX}/include/hwy/highway.h" ]]; then
        HIGHWAY_INC="${CONDA_PREFIX}/include"
    elif [[ -f "/opt/homebrew/include/hwy/highway.h" ]]; then
        HIGHWAY_INC="/opt/homebrew/include"
    elif [[ -f "/usr/local/include/hwy/highway.h" ]]; then
        HIGHWAY_INC="/usr/local/include"
    elif [[ -f "/usr/include/hwy/highway.h" ]]; then
        HIGHWAY_INC="/usr/include"
    fi
    if [[ -n "${HIGHWAY_INC}" ]]; then
        CFLAGS+=(-DDAIE_ENABLE_HIGHWAY "-I${HIGHWAY_INC}" "-I${SOURCE_DIR}")
        CXXFLAGS+=(-DDAIE_ENABLE_HIGHWAY "-I${HIGHWAY_INC}" "-I${SOURCE_DIR}")
    else
        echo "warning: Highway not found (set HIGHWAY_ROOT); Highway candidates will be skipped." >&2
    fi
fi

# Accelerate is part of macOS, so there is no separate installation step.
if [[ "${target}" == "arm" && "${precision}" == "fp32" && "$(uname -s)" == "Darwin" ]]; then
    CFLAGS+=(-DDAIE_ENABLE_ACCELERATE)
    LDFLAGS+=(-framework Accelerate)
fi

if [[ ! -d "${CPU_DIR}" || ! -f "${CPU_DIR}/DAIE.c" || ! -f "${CPU_DIR}/DAIE.h" ]]; then
    echo "CPU implementation files not found in ${CPU_DIR}" >&2
    exit 1
fi

OUT_BIN="${BUILD_DIR}/accuracy_test_${target}_${precision}"
HWY_OBJ=""
if [[ -n "${HIGHWAY_INC}" ]]; then
    HWY_OBJ="${BUILD_DIR}/highway_wrap_${target}_${precision}.o"
    echo "=== Building Highway wrapper (${target} ${precision}) ==="
    "${CXX}" "${CXXFLAGS[@]}" \
        -I"${CPU_DIR}" \
        -c "${SOURCE_DIR}/highway_wrap.cc" \
        -o "${HWY_OBJ}"
    echo "Built ${HWY_OBJ}"
fi

echo "=== Building ${target} ${precision} accuracy_test ==="
ACC_OBJ="${BUILD_DIR}/accuracy_test_${target}_${precision}.o"
DAIE_OBJ="${BUILD_DIR}/DAIE_${target}_${precision}.o"
"${CC}" "${CFLAGS[@]}" -I"${CPU_DIR}" -c "${SOURCE_DIR}/accuracy_test.c" -o "${ACC_OBJ}"
"${CC}" "${CFLAGS[@]}" -I"${CPU_DIR}" -c "${CPU_DIR}/DAIE.c"            -o "${DAIE_OBJ}"

LINK_OBJECTS=("${ACC_OBJ}" "${DAIE_OBJ}")
LINKER="${CC}"
if [[ -n "${HWY_OBJ}" ]]; then
    # Highway pulls in the C++ runtime, so let CXX drive the final link.
    LINK_OBJECTS+=("${HWY_OBJ}")
    LINKER="${CXX}"
fi
"${LINKER}" "${LINK_OBJECTS[@]}" -o "${OUT_BIN}" "${LDFLAGS[@]}"
echo "Built ${OUT_BIN}"
if [[ "${DAIE_BUILD_ONLY:-0}" == 1 ]]; then
    exit 0
fi
echo ""

echo "=== Running ${target} ${precision} accuracy + throughput sweep ==="
"${OUT_BIN}" \
    --csv "${ACC_CSV}" \
    --error-by-area "${AREA_CSV}" \
    --throughput "${TPUT_CSV}" \
    ${MACHINE_ARG[@]+"${MACHINE_ARG[@]}"} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo ""
echo "Done. Appended rows to:"
echo "  ${ACC_CSV}"
echo "  ${AREA_CSV}"
echo "  ${TPUT_CSV}"
