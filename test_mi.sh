#!/usr/bin/env bash
set -euo pipefail

ROWS="${1:-512}"
COLS="${2:-512}"

echo "Testing MI with rows=${ROWS}, cols=${COLS}"

echo "Building sequential..."
gcc -O3 -Wall -Wextra -fopenmp similarity_sequential.c common.c -lm -o mi_seq

echo "Running sequential..."
./mi_seq "${ROWS}" "${COLS}"

echo "Building AVX512 polynomial variants..."
for POLY_GRADE in {6..15}; do
    echo "Running AVX512 POLY_GRADE=${POLY_GRADE}"
    gcc -O3 -march=native -mavx512f -mfma -ffast-math -Wall -Wextra -fopenmp \
        similarity_avx512.c common.c \
        -D POLY_GRADE="${POLY_GRADE}" \
        -lm -o "mi_avx512_g${POLY_GRADE}"
    "./mi_avx512_g${POLY_GRADE}" "${ROWS}" "${COLS}"
done

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    echo "Building SLEEF variant..."
    gcc -O3 -march=native -mavx512f -mfma -ffast-math -Wall -Wextra -fopenmp \
        similarity_avx512_sleef.c common.c \
        -I"${CONDA_PREFIX}/include" -L"${CONDA_PREFIX}/lib" -lsleef -lm \
        -o mi_sleef

    echo "Running SLEEF variant..."
    ./mi_sleef "${ROWS}" "${COLS}"
else
    echo "Skipping SLEEF: CONDA_PREFIX is not set."
fi
