# ARM seven-function exhaustive accuracy

Date: 2026-07-28

Platform: Apple M5 (`arm64`, four-lane NEON), macOS 26.5.1, Apple clang
21.0.0. Source commit: `cd9e535` (`Cody waite`).

The run exhaustively tested all 4,294,967,296 fp32 bit patterns for `log2`,
`log`, `log10`, `exp2`, `exp`, `exp10`, and `inv`:

```sh
./test_cpu.sh arm fp32 \
  --machine m5-seven-function-exhaustive \
  --csv results/arm_seven_function_exhaustive_accuracy.csv \
  --error-by-area results/arm_seven_function_exhaustive_error_by_input_area.csv \
  --throughput results/arm_seven_function_exhaustive_throughput.csv
```

## Primary accuracy results

Mean and maximum ULP only include finite result/reference pairs with the same
sign. `Class mismatches` is therefore shown separately.

| Function | Implementation | Mean ULP | Max ULP | Class mismatches |
|---|---|---:|---:|---:|
| log2 | DAIE safe | 0.007912 | 4 | 0 |
| log2 | SLEEF u10 | 0.000273 | 1 | 0 |
| log2 | Highway `Log2` | 0.306704 | 2 | 2,155,872,257 |
| log | DAIE safe | 0.252923 | 3 | 0 |
| log | SLEEF u10 | 0.000386 | 1 | 0 |
| log | Highway `Log` | 0.006210 | 1 | 2,155,872,257 |
| log10 | DAIE safe | 0.574046 | 4 | 0 |
| log10 | SLEEF u10 | 0.000323 | 1 | 0 |
| log10 | Highway `Log10` | 0.342390 | 2 | 2,155,872,257 |
| exp2 | DAIE safe | 0.005218 | 1 | 0 |
| exp2 | SLEEF u10/u35 | 0.005354 | 1 | 0 |
| exp2 | Highway `Exp2` | 0.008087 | 1 | 159,258,565 |
| exp | DAIE safe, Cody-Waite | 0.005954 | 1 | 1 |
| exp | SLEEF u10 | 0.007957 | 1 | 0 |
| exp | Highway `Exp` | 0.007969 | 1 | 162,062,006 |
| exp10 | DAIE safe, Cody-Waite | 0.005720 | 1 | 2 |
| exp10 | SLEEF u10 | 0.003152 | 1 | 0 |
| exp10 | Highway `Exp2(x*log2(10))` | 0.308310 | 76 | 158,728,287 |
| inv | DAIE safe | 0.306865 | 1 | 0 |
| inv | Highway `Div(1/x)` | 0.000000 | 0 | 0 |

SLEEF has no reciprocal primitive. Highway has no native `Exp10` primitive, so
the harness labels its base-10 exponential as a composition rather than as
`hwy::Exp10`.

## Cody-Waite result

The updated safe `daie_exp` falls from the previous exhaustive 64 maximum ULP
and 0.265237 mean ULP to 1 maximum ULP and 0.005954 mean ULP. Safe
`daie_exp10` also reaches 1 maximum ULP and 0.005720 mean ULP.

The unsafe natural exponential remains on the old finite-core scaling path and
still measures 64 maximum ULP; this does not apply to the safe Cody-Waite
implementation.

## Files

- `arm_seven_function_exhaustive_accuracy.csv`: one row per candidate.
- `arm_seven_function_exhaustive_error_by_input_area.csv`: 512 input-area rows
  per candidate.
- `arm_seven_function_exhaustive_throughput.csv`: one row per candidate and
  scalar reference.

The scalar reference is the platform fp32 operation (`log2f`, `logf`,
`log10f`, `exp2f`, `expf`, `powf(10, x)`, or `1.0f/x`), not an MPFR oracle.
