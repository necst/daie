# AVX-512 FP32

The x86 AVX-512 fp32 implementation (`DAIE_VECTOR_SIZE 16`, `__m512` lanes).
Built and exercised by `test/test_cpu.sh avx512 fp32` and
`test/test_softmax_entropy.sh avx512 fp32`; the `stellar`-machine numbers in
[`results/tables_small.tex`](../../results/tables_small.tex) come from this
implementation.

## Public API (`DAIE.h`)

- Rounding: `daie_floor`, `daie_ceil`, `daie_round`
- Reciprocal / division: `daie_inv`, `daie_inv_unsafe`, `daie_div`,
  `daie_div_unsafe`
- Logarithms: `daie_log2`, `daie_log2_unsafe`, `daie_ln`, `daie_log10`
- Exponentials/powers: `daie_exp2`, `daie_exp2_unsafe`, `daie_exp2_finite_core`,
  `daie_exp`, `daie_exp_unsafe`, `daie_exp10`, `daie_pow`
- Activations: `daie_sigmoid_unsafe`, `daie_softplus_unsafe`,
  `daie_elu_unsafe`, `sdaie_elu_unsafe`

`safe` variants handle special-value inputs (NaN/Inf/subnormal/zero)
explicitly; `_unsafe` variants skip that handling for higher throughput and
are only valid on well-behaved finite inputs.

Polynomial degree is configurable at compile time via `DAIE_INV_POLY_GRADE`
(default 10), `DAIE_LOG2_POLY_GRADE` (default 8), and `DAIE_EXP2_POLY_GRADE`
(default 6) — the same coefficients as [`../NEON_fp32`](../NEON_fp32), fit in
[`Polynomials/`](../../Polynomials/) (see the `Polynomials/*.ipynb` references
in `DAIE.c`).

## Building

Not built standalone — use the harness in `test/`:

```sh
./test/test_cpu.sh avx512 fp32 ...
./test/test_softmax_entropy.sh avx512 fp32 ...
```

Requires `-mavx512f -mfma` (set automatically by the test scripts). See the
root [`README.md`](../../README.md) for full usage.
