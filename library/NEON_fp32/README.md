# NEON FP32

The primary Arm NEON fp32 implementation (`DAIE_VECTOR_SIZE 4`, `float32x4_t`
lanes). This is the most exercised backend in the repo: it's what
`test/test_cpu.sh arm fp32` and `test/test_softmax_entropy.sh arm fp32` build
against, and most of the accuracy/throughput data under `results/` (including
the exhaustive Apple Accelerate comparison) comes from this implementation.

`DAIE.h` also doubles as a compatibility header for x86: when built without
`__aarch64__`/`__ARM_NEON` defined it falls back to `immintrin.h` and `__m512`
directly, so the same public API can be exercised from a shared harness on
either architecture. On the NEON path it additionally shims a handful of
`_mm512_*` intrinsic names onto NEON equivalents so code targeting the
AVX-512-flavored API builds unmodified.

## Public API (`DAIE.h`)

- Rounding: `daie_floor`, `daie_ceil`, `daie_round`
- Reciprocal / division: `daie_inv`, `daie_inv_unsafe`, `daie_div`,
  `daie_div_unsafe`
- Logarithms: `daie_log2`, `daie_log2_unsafe`, `daie_log2_sleef_root_deg4`
  (alternate log2 form used for comparison, see
  [`Polynomials/README.md`](../../Polynomials/README.md)), `daie_ln`,
  `daie_log10`
- Exponentials/powers: `daie_exp2`, `daie_exp2_unsafe`, `daie_exp2_finite_core`,
  `daie_exp`, `daie_exp_unsafe`, `daie_exp10`, `daie_pow`
- Activations: `daie_sigmoid_unsafe`, `daie_softplus_unsafe`,
  `daie_elu_unsafe`, `sdaie_elu_unsafe`

`safe` variants handle special-value inputs (NaN/Inf/subnormal/zero)
explicitly; `_unsafe` variants skip that handling for higher throughput and
are only valid on well-behaved finite inputs.

Polynomial degree is configurable at compile time via `DAIE_INV_POLY_GRADE`
(default 10), `DAIE_LOG2_POLY_GRADE` (default 8), and `DAIE_EXP2_POLY_GRADE`
(default 6). Coefficients are the per-grade winners fit in
[`Polynomials/`](../../Polynomials/) (see the `Polynomials/*.ipynb` references
in `DAIE.c`).

## Building

Not built standalone — use the harness in `test/`:

```sh
./test/test_cpu.sh arm fp32 ...
./test/test_softmax_entropy.sh arm fp32 ...
```

See the root [`README.md`](../../README.md) for full usage.
