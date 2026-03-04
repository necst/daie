#!/usr/bin/env bash
set -euo pipefail

TIMING_CSV="inv_vector_timing.csv"
echo "impl,poly_grade,avg_ulp,max_ulp,avg_simd_ns,avg_scalar_ns,total_simd_ns,total_scalar_ns,speedup" > "${TIMING_CSV}"

POLY_GRADE=9

for IMPL in poly rcp14 div; do
    echo "Running impl=${IMPL} POLY_GRADE=${POLY_GRADE}"
    EXTRA_FLAGS=""
    if [[ "${IMPL}" == "rcp14" ]]; then
        EXTRA_FLAGS="-D INV_IMPL_RCP14"
    elif [[ "${IMPL}" == "div" ]]; then
        EXTRA_FLAGS="-D INV_IMPL_DIV"
    fi

    gcc -O3 -march=native -mavx512f -mfma -ffast-math -Wall -Wextra avx512_fp32/inv_vector.c avx512_fp32/DAIE.c \
        -D POLY_GRADE="${POLY_GRADE}" \
        ${EXTRA_FLAGS} \
        -o inv_bench \
        -lm

    out=$(./inv_bench)
    printf "%s\n" "${out}"

    avg_ulp=$(printf "%s\n" "${out}" | sed -n 's/^Average ULP diff:[[:space:]]*\([0-9.]\+\)$/\1/p')
    max_ulp=$(printf "%s\n" "${out}" | sed -n 's/^Max ULP diff:[[:space:]]*\([0-9]\+\)$/\1/p')
    avg_simd_ns=$(printf "%s\n" "${out}" | sed -n 's/^Avg SIMD per batch:[[:space:]]*\([0-9.]\+\) ns$/\1/p')
    avg_scalar_ns=$(printf "%s\n" "${out}" | sed -n 's/^Avg Scalar per batch:[[:space:]]*\([0-9.]\+\) ns$/\1/p')
    total_simd_ns=$(printf "%s\n" "${out}" | sed -n 's/^Total SIMD time:[[:space:]]*\([0-9]\+\) ns$/\1/p')
    total_scalar_ns=$(printf "%s\n" "${out}" | sed -n 's/^Total Scalar time:[[:space:]]*\([0-9]\+\) ns$/\1/p')
    speedup=$(printf "%s\n" "${out}" | sed -n 's/^Average overall speedup (scalar\/simd):[[:space:]]*\([0-9.]\+\)x$/\1/p')

    echo "${IMPL},${POLY_GRADE},${avg_ulp},${max_ulp},${avg_simd_ns},${avg_scalar_ns},${total_simd_ns},${total_scalar_ns},${speedup}" >> "${TIMING_CSV}"
done

python3 - << 'PY'
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("inv_vector_timing.csv")
df = df.sort_values("avg_simd_ns")

plt.figure(figsize=(8, 5))
plt.bar(df["impl"], df["avg_simd_ns"], label="SIMD avg time")
plt.ylabel("Time per batch (ns)")
plt.xlabel("Implementation")
plt.title("inv_vector AVX-512 inverse comparison")
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("inv_vector_time.png", dpi=180)
print("Saved plot: inv_vector_time.png")
print("Saved timing CSV: inv_vector_timing.csv")
print(df[["impl", "avg_ulp", "max_ulp", "avg_simd_ns", "speedup"]].to_string(index=False))
PY
