# Error Handling Report: BF16 `inv`, `log2`, and `exp2`

This report summarizes the observed error behavior across the benchmarked
implementations:

- `default`: the benchmark's default AIE/lib or local implementation path.
- `daie_unsafe`: DAIE approximation kernels without full special-case handling.
- `daie`: DAIE kernels with explicit special-case handling.

The latest `output.txt` run is the `normal` input-domain benchmark. It excludes
BF16 inputs with exponent field `0` and all-ones exponent field, so all inputs
are finite normal BF16 values. A separate `normal-nosubout` run was also used to
isolate the effect of subnormal expected outputs.

## Reference Baseline

The CPU reference is built in `test_math3.c`:

- `inv`: `1.0f / x`
- `log2`: `std::log2f(x)`, except `default log2`, where the benchmark reference
  is identity because the default kernel path returns the input.
- `exp2`: `std::exp2(x)`

Finite CPU results are rounded to BF16 round-to-nearest-even before comparison.
This is generally the right baseline for IEEE-like BF16 behavior. It is not an
FTZ baseline. If an implementation deliberately flushes subnormal outputs to
zero, the current baseline will report those as errors.

Relevant source:

- `/home/gbrunetta/I-Voted/ivoted/test_math3.c:418` defines `cpu_ref`.
- `/home/gbrunetta/I-Voted/ivoted/test_math3.c:503` rounds finite references to BF16.
- `/home/gbrunetta/I-Voted/ivoted/test_math3.c:407` computes BF16 ULP distance.

## Benchmark Modes Used

### `normal`

The `normal` run keeps only finite normal BF16 inputs:

- excludes input exponent field `0`: zeros and subnormals
- excludes input exponent field all-ones: infinities and NaNs
- keeps inputs whose outputs may be subnormal, zero, infinite, or NaN

This is useful for measuring behavior on normal inputs, but it does not remove
output-boundary effects.

### `normal-nosubout`

The `normal-nosubout` run starts from normal inputs and then filters per op:

- removes inputs whose BF16-rounded CPU reference output is subnormal
- keeps inputs whose reference output is the minimum normal BF16 value
- keeps finite overflow/invalid cases unless the reference itself becomes
  special

This mode shows whether high max errors were driven by expected subnormal
outputs.

## Summary Tables

### `normal` Input Run

| Implementation | Function | Avg ULP | Median ULP | Max ULP | Errors | Notable behavior |
|---|---:|---:|---:|---:|---:|---|
| `default` | `inv` | 76.7901 | 1 | 32685 | 760 | Large finite inputs produce NaNs or wrong-signed infinities. |
| `daie_unsafe` | `inv` | 1.75806 | 1 | 128 | 512 | Boundary reciprocal outputs flush to zero. |
| `daie` | `inv` | 1.75806 | 1 | 128 | 512 | Same normal-input behavior as unsafe for finite inputs. |
| `default` | `log2` | 0 | 0 | 0 | 0 | Default path is identity and baseline is identity. |
| `daie_unsafe` | `log2` | 0.534234 | 1 | 3 | 32512 | Negative normal inputs are invalid and produce expected specials. |
| `daie` | `log2` | 0.534234 | 1 | 3 | 0 | Safe wrapper handles negative inputs as NaN. |
| `default` | `exp2` | 5146.63 | 2 | 32672 | 30916 | Local default implementation wraps exponent bits near underflow. |
| `daie_unsafe` | `exp2` | 0.0794977 | 0 | 91 | 5 | Errors are subnormal-output flush-to-zero cases. |
| `daie` | `exp2` | 0.0794977 | 0 | 91 | 5 | Same finite behavior as unsafe for normal inputs. |

### `normal-nosubout` Run

| Implementation | Function | Avg ULP | Median ULP | Max ULP | Errors | Notable behavior |
|---|---:|---:|---:|---:|---:|---|
| `default` | `inv` | 1.24294 | 1 | 248 | 250 | Subnormal-output errors removed, but default still mishandles boundary normals. |
| `daie_unsafe` | `inv` | 1.24612 | 1 | 128 | 2 | Remaining max is minimum-normal output, not subnormal. |
| `daie` | `inv` | 1.24612 | 1 | 128 | 2 | Same finite behavior as unsafe. |
| `default` | `log2` | 0 | 0 | 0 | 0 | Identity-vs-identity benchmark path. |
| `daie_unsafe` | `log2` | 0.534234 | 1 | 3 | 32512 | Unsafe path does not handle invalid negative inputs. |
| `daie` | `log2` | 0.534234 | 1 | 3 | 0 | Safe wrapper handles invalid negative inputs. |
| `default` | `exp2` | 5143.64 | 2 | 32640 | 30907 | Still broken for very negative inputs that should underflow to zero. |
| `daie_unsafe` | `exp2` | 0.074202 | 0 | 1 | 0 | Subnormal-output filter removes previous max; remaining error is small. |
| `daie` | `exp2` | 0.074202 | 0 | 1 | 0 | Same finite behavior as unsafe. |

## Function-by-Function Analysis

## `inv`

### Expected Behavior

For finite nonzero inputs, `inv(x)` should produce `1 / x`, rounded to BF16.
Large finite normal inputs can produce tiny normal or subnormal BF16 outputs.

### `default inv`

Implementation path:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:125` calls `aie::inv(x)`.

Observed normal-input max:

| input raw | input | expected raw | expected | output raw | output | ULP |
|---:|---:|---:|---:|---:|---:|---:|
| 32565 | `2.4059e+38` | 45 | `4.1326e-39` | 65408 | `-inf` | 32685 |

Interpretation:

`default inv` is not exception/subnormal correct for large finite normal inputs.
The reference result is a tiny positive finite value, but the AIE default result
is a wrong-signed infinity. The run also reports 254 unexpected NaNs in the
`normal` test. This is not a CPU-baseline issue; the default AIE intrinsic path
is producing invalid BF16 results near reciprocal underflow.

After excluding subnormal expected outputs, the default max drops from 32685 to
248 ULP, but it still has 250 errors. That means default inverse has issues even
near the minimum-normal boundary.

### `daie_unsafe inv` and `daie inv`

Implementation paths:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:89` calls `inv_aie2_bf16_unsafe`.
- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:107` calls `inv_aie2_bf16`.
- `DAIE.c:226` implements the unsafe core.
- `DAIE.c:318` implements the safe wrapper.

Observed normal-input max:

| input raw | input | expected raw | expected | output raw | output | ULP |
|---:|---:|---:|---:|---:|---:|---:|
| 32384 | `8.50706e+37` | 128 | `1.17549e-38` | 0 | `0` | 128 |

The expected raw value `128` is `0x0080`, the minimum positive normal BF16. It
is not subnormal. Therefore, `normal-nosubout` intentionally keeps it, and the
128-ULP max remains.

Interpretation:

DAIE inverse still flushes the minimum-normal reciprocal boundary to zero. This
is a boundary handling issue, not a general approximation issue. Only two rows
remain above threshold in `normal-nosubout`: the positive and negative
minimum-normal reciprocal outputs.

Safe vs unsafe:

For normal finite inputs, safe and unsafe behave the same. The safe wrapper adds
handling for NaN, zero, and infinity, but the normal-input benchmark does not
exercise those input classes.

## `log2`

### Expected Behavior

For positive normal inputs, `log2(x)` should produce a finite result. For
negative normal inputs, the mathematical result is NaN.

### `default log2`

Implementation path:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:127` returns `x`.
- `/home/gbrunetta/I-Voted/ivoted/test_math3.c:428` makes the default CPU
  reference return `x` as well.

Observed behavior:

`default log2` has zero error because the benchmark intentionally compares
identity output against identity reference. It is not measuring a real default
`log2` implementation.

### `daie_unsafe log2`

Implementation path:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:91` calls
  `log2_aie2_bf16_unsafe`.
- `DAIE.c:379` implements the unsafe core.

Observed normal-input behavior:

- 32512 finite samples
- 32512 special samples
- max finite ULP: 3
- errors: 32512

Interpretation:

The normal input set includes both positive and negative finite normal BF16
values. For all negative normal inputs, the CPU reference is NaN. The unsafe
log2 core is not designed to handle invalid negative inputs, so those are
reported as errors. Positive-domain approximation quality is good: max finite
error is 3 ULP.

### `daie log2`

Implementation path:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:109` calls
  `log2_aie2_bf16`.
- `DAIE.c:474` implements the safe wrapper.

Observed normal-input behavior:

- 32512 finite samples
- 32512 special samples
- max finite ULP: 3
- errors: 0

Interpretation:

The safe wrapper correctly handles negative normal inputs as NaN and preserves
the same positive-domain approximation behavior as the unsafe core.

## `exp2`

### Expected Behavior

For finite normal inputs:

- very negative inputs underflow to subnormal BF16 or zero
- moderate inputs produce finite normal outputs
- very positive inputs overflow to infinity

### `default exp2`

Implementation path:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:48` implements local
  `exp_default`.
- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:129` dispatches default
  `OP_EXP2` to `exp_default`.

Observed normal-input max:

| input raw | input | expected raw | expected | output raw | output | ULP |
|---:|---:|---:|---:|---:|---:|---:|
| 49920 | `-128` | 32 | `2.93874e-39` | 65408 | `-inf` | 32672 |

Interpretation:

The default benchmark `exp2` path is not a robust default library function. It
constructs exponent bits from `n_i + 127` without clamping. At `x = -128`, that
quantity becomes negative and wraps into invalid BF16 exponent/sign bits. The
result is `-inf` when the reference is a tiny positive finite value.

Even after excluding subnormal expected outputs, default `exp2` still has a max
of 32640 ULP. The max row becomes a very negative input whose reference is zero
but output is infinity. This confirms the implementation lacks underflow
clamping.

### `daie_unsafe exp2` and `daie exp2`

Implementation paths:

- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:93` calls
  `exp2_aie2_bf16_unsafe`.
- `/home/gbrunetta/I-Voted/ivoted/math3_kernel.cc:111` calls
  `exp2_aie2_bf16`.
- `DAIE.c:534` implements the unsafe core.
- `DAIE.c:646` implements the safe wrapper.

Observed normal-input max:

| input raw | input | expected raw | expected | output raw | output | ULP |
|---:|---:|---:|---:|---:|---:|---:|
| 49917 | `-126.5` | 91 | `8.35703e-39` | 0 | `0` | 91 |

Observed `normal-nosubout` max:

| input | expected | output | ULP |
|---:|---:|---:|---:|
| `0.00564575` | `1.00781` | `1` | 1 |

Interpretation:

The normal-input max is entirely explained by subnormal expected outputs. Once
inputs that produce BF16-subnormal references are removed, DAIE `exp2` has zero
errors under the benchmark threshold and max error is 1 ULP.

Safe vs unsafe:

For normal finite inputs, safe and unsafe behave the same. The safe wrapper adds
explicit NaN, `+inf`, `-inf`, underflow, and overflow handling. The normal-input
test does not include non-finite inputs, but it can still include finite inputs
whose outputs underflow or overflow.

## Cross-Version Conclusions

1. The CPU baseline is not the primary source of the large max errors. It is an
   IEEE-style BF16 reference: compute in `float`, round finite output to BF16.

2. `default log2` is not a real correctness test. The kernel and CPU baseline
   both return identity for default log2.

3. `default inv` has serious boundary/exception behavior problems for large
   finite normal inputs. It produces NaN or wrong-signed infinity where the
   reference is tiny finite.

4. `default exp2` has a local implementation bug: exponent bit construction is
   not clamped. It can wrap underflowing cases into negative infinity or other
   invalid outputs.

5. `daie log2` safe wrapper handles invalid negative inputs correctly. The
   unsafe core should be benchmarked only on positive-domain inputs if the goal
   is approximation quality.

6. `daie exp2` is accurate on non-subnormal-output cases. Its previous max error
   was caused by comparing FTZ-like zero output against a subnormal BF16
   reference.

7. `daie inv` still has a minimum-normal boundary issue. Excluding subnormal
   outputs is not enough because the remaining max occurs at `0x0080`, the
   minimum normal BF16 value.

## Recommended Benchmark Policy

Use different benchmark modes for different questions:

| Question | Recommended filter |
|---|---|
| Approximation quality on ordinary finite values | normal inputs, valid domain, finite normal expected outputs |
| IEEE-like correctness | full domain with CPU BF16 reference |
| FTZ hardware contract | CPU reference should also flush subnormal expected outputs to zero |
| Exception behavior | dedicated exceptions test with zeros, infinities, NaNs, subnormals, and finite extremes |

For the current kernels, a useful strict approximation benchmark would filter:

- normal finite inputs
- valid function domain (`x > 0` for `log2`)
- finite expected outputs
- non-subnormal expected outputs
- optionally exclude minimum-normal expected outputs if the implementation is
  known to flush the boundary to zero

## Open Issue

The main remaining DAIE issue is inverse at the minimum-normal output boundary:

| Function | Input | Expected | Output | ULP |
|---|---:|---:|---:|---:|
| `inv` | `8.50706e+37` | `1.17549e-38` | `0` | 128 |
| `inv` | `-8.50706e+37` | `-1.17549e-38` | `-0` | 128 |

If minimum-normal output should be preserved, `inv_aie2_bf16` needs a targeted
boundary fix. If FTZ behavior is acceptable, the benchmark should explicitly
document and filter or remap this case.
