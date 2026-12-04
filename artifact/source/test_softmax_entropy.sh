#!/bin/sh
if [ -z "${TEST_SOFTMAX_ENTROPY_BASH_REEXEC:-}" ]; then
    TEST_SOFTMAX_ENTROPY_BASH_REEXEC=1
    export TEST_SOFTMAX_ENTROPY_BASH_REEXEC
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
Usage: $0 <arm|avx512> [fp32|bf16] [softmax|entropy|both] [--csv PATH]
           [--machine NAME] [--size N] [--trials N] [--seed S]
           [--lo X] [--hi X] [--max-count N]

Runs the softmax and/or entropy harness across all DAIE candidates plus SLEEF
and Highway variants when available. Output rows accumulate (append) to:
  --csv  default: ${RESULTS_DIR}/softmax_entropy.csv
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
workload="both"
if [[ $# -gt 0 ]] && [[ "$1" == "softmax" || "$1" == "entropy" || "$1" == "both" ]]; then
    workload="$1"; shift
fi

CSV="${RESULTS_DIR}/softmax_entropy.csv"
MACHINE_ARG=()
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --csv)     CSV="$2"; shift 2 ;;
        --machine) MACHINE_ARG=(--machine "$2"); shift 2 ;;
        *)         EXTRA_ARGS+=("$1"); shift ;;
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

if [[ "${precision}" == "fp32" ]]; then
    SLEEF_PREFIX=""
    for cand in "${SLEEF_ROOT:-}" "${SLEEF_ROOT:-}/build" "${CONDA_PREFIX:-}" \
                "${HOME}/miniconda3" "${HOME}/sleef" "${HOME}/sleef/build" \
                /opt/homebrew /usr/local; do
        if [[ -n "${cand}" && -f "${cand}/include/sleef.h" ]]; then
            SLEEF_PREFIX="${cand}"; break
        fi
    done
    if [[ -n "${SLEEF_PREFIX}" ]]; then
        CFLAGS+=(-DDAIE_ENABLE_SLEEF "-I${SLEEF_PREFIX}/include")
        LDFLAGS=("-L${SLEEF_PREFIX}/lib" -lsleef -lm)
        export LD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        export DYLD_LIBRARY_PATH="${SLEEF_PREFIX}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
    else
        echo "warning: SLEEF not found; SLEEF u35/u10 candidates will be skipped." >&2
    fi
fi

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

if [[ ! -d "${CPU_DIR}" || ! -f "${CPU_DIR}/DAIE.c" || ! -f "${CPU_DIR}/DAIE.h" ]]; then
    echo "CPU implementation files not found in ${CPU_DIR}" >&2
    exit 1
fi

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

build_and_run() {
    local src="$1"
    local out="$2"
    echo "=== Building ${out##*/} ==="
    if [[ -n "${HWY_OBJ}" ]]; then
        local app_obj="${out}.o"
        local daie_obj="${out}_DAIE.o"
        "${CC}" "${CFLAGS[@]}" -I"${CPU_DIR}" -c "${SOURCE_DIR}/${src}" -o "${app_obj}"
        "${CC}" "${CFLAGS[@]}" -I"${CPU_DIR}" -c "${CPU_DIR}/DAIE.c" -o "${daie_obj}"
        "${CXX}" "${app_obj}" "${daie_obj}" "${HWY_OBJ}" -o "${out}" "${LDFLAGS[@]}"
    else
        "${CC}" "${CFLAGS[@]}" \
            -I"${CPU_DIR}" \
            "${SOURCE_DIR}/${src}" \
            "${CPU_DIR}/DAIE.c" \
            -o "${out}" \
            "${LDFLAGS[@]}"
    fi
    echo "Built ${out}"
    echo ""
    "${out}" --csv "${CSV}" \
        ${MACHINE_ARG[@]+"${MACHINE_ARG[@]}"} \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    echo ""
}

if [[ "${workload}" == "softmax" || "${workload}" == "both" ]]; then
    build_and_run softmax_test.c "${BUILD_DIR}/softmax_test_${target}_${precision}"
fi
if [[ "${workload}" == "entropy" || "${workload}" == "both" ]]; then
    build_and_run entropy_test.c "${BUILD_DIR}/entropy_test_${target}_${precision}"
fi

echo "Done. Appended rows to: ${CSV}"
