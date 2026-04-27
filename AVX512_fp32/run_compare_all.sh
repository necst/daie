#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/bin"
mkdir -p "${BUILD_DIR}"

COMMON_CFLAGS=(
    -O3
    -march=native
    -mavx512f
    -mfma
    -ffast-math
    -Wall
    -Wextra
)

SLEEF_CFLAGS=()
SLEEF_LDFLAGS=()
SLEEF_PREFIX=""
if [[ -n "${SLEEF_ROOT:-}" ]] && [[ -f "${SLEEF_ROOT}/include/sleef.h" ]]; then
    SLEEF_PREFIX="${SLEEF_ROOT}"
elif [[ -n "${SLEEF_ROOT:-}" ]] && [[ -f "${SLEEF_ROOT}/build/include/sleef.h" ]]; then
    SLEEF_PREFIX="${SLEEF_ROOT}/build"
elif [[ -f "${HOME}/sleef/include/sleef.h" ]]; then
    SLEEF_PREFIX="${HOME}/sleef"
elif [[ -f "${HOME}/sleef/build/include/sleef.h" ]]; then
    SLEEF_PREFIX="${HOME}/sleef/build"
elif [[ -n "${CONDA_PREFIX:-}" ]] && [[ -f "${CONDA_PREFIX}/include/sleef.h" ]]; then
    SLEEF_PREFIX="${CONDA_PREFIX}"
fi

if [[ -n "${SLEEF_PREFIX}" ]]; then
    SLEEF_CFLAGS+=("-DDAIE_ENABLE_SLEEF" "-I${SLEEF_PREFIX}/include")
    SLEEF_LDFLAGS+=("-L${SLEEF_PREFIX}/lib" "-lsleef")
    echo "SLEEF enabled via prefix=${SLEEF_PREFIX}"
else
    echo "SLEEF not enabled; using non-SLEEF defaults where needed"
fi

build_and_run() {
    local test_name="$1"
    local src_file="$2"
    local extra_define="${3:-}"
    local out_suffix="${4:-}"
    local out_bin="${BUILD_DIR}/${test_name}_cmp"
    local out_log="${BUILD_DIR}/${test_name}${out_suffix}.out"
    local extra_cflags=()
    if [[ -n "${extra_define}" ]]; then
        extra_cflags+=("${extra_define}")
    fi

    echo ""
    echo "=== Building ${test_name}${out_suffix} ==="
    gcc "${COMMON_CFLAGS[@]}" \
        "${SCRIPT_DIR}/${src_file}" \
        "${SCRIPT_DIR}/DAIE.c" \
        "${extra_cflags[@]}" \
        "${SLEEF_CFLAGS[@]}" \
        -o "${out_bin}" \
        "${SLEEF_LDFLAGS[@]}" \
        -lm

    echo "=== Running ${test_name}${out_suffix} ==="
    "${out_bin}" | tee "${out_log}"

    if [[ "${test_name}" == "log2" && -f "log2_debug.csv" ]]; then
        cp "log2_debug.csv" "${BUILD_DIR}/log2_debug${out_suffix}.csv"
    fi
    if [[ "${test_name}" == "exp2" && -f "exp2_debug.csv" ]]; then
        cp "exp2_debug.csv" "${BUILD_DIR}/exp2_debug${out_suffix}.csv"
    fi
    if [[ "${test_name}" == "inv" && -f "inv_debug.csv" ]]; then
        cp "inv_debug.csv" "${BUILD_DIR}/inv_debug.csv"
    fi
}

build_and_run "inv" "inv_vector.c" "" ""

build_and_run "log2" "log_vector.c" "" ""
build_and_run "exp2" "exp_vector.c" "" ""

echo ""
echo "Completed all AVX-512 fp32 custom-vs-default comparisons."
