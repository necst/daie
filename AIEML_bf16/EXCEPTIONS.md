# BF16 Exception Logic

This file describes exception handling in [`DAIE.c`](/home/gbrun/DAIE/AIEML_bf16/DAIE.c) with the smallest useful model:

- `inv`, `log2`, and `exp2` are the three safe core functions.
- `ln`, `log10`, `exp`, and `exp10` are thin transforms built on those safe cores.
- `div` and `pow` add their own domain logic around the cores.

## Core Pattern

Each safe core does only three passes conceptually:

1. Build exception masks.
2. Replace exceptional lanes with a safe placeholder and run the unsafe core.
3. Patch exceptional lanes in the result.

Unsafe cores assume valid in-range input and do no exception repair.

## Shared Predicates

- `is_nan(x)`: `exp == 0xFF` and `mant != 0`
- `is_inf(x)`: `abs(x) == INF_BF16`
- `is_inf_neg(x)`: `x == NEG_INF_BF16`
- `is_zero(x)`: `abs(x) == 0`
- `is_subnormal(x)`: `exp == 0` and `mant != 0`

## Core Safe Functions

### `inv_aie2_bf16`

Unsafe domain:

- finite
- nonzero

Safe mapping:

| input class | result |
| --- | --- |
| `NaN` | `NaN` |
| `+0` | `+inf` |
| `-0` | `-inf` |
| `+inf` | `+0` |
| `-inf` | `-0` |
| finite overflow | signed max finite |
| finite underflow | signed min normal |

Notes:

- overflow is detected from `abs(result) == INF_BF16`
- underflow is detected from zero or subnormal result

### `log2_aie2_bf16`

Unsafe domain:

- positive
- finite

Safe mapping:

| input class | result |
| --- | --- |
| `NaN` | `NaN` |
| negative finite | `NaN` |
| `-inf` | `NaN` |
| `+0`, `-0` | `-inf` |
| `+inf` | `+inf` |

### `exp2_aie2_bf16`

Unsafe domain:

- finite
- in supported range

Safe mapping:

| input class | result |
| --- | --- |
| finite `x < -126` | `0` |
| finite `x > 128` | `+inf` |
| `NaN` | `NaN` |
| `+inf` | `+inf` |
| `-inf` | `0` |

## Derived Functions

These should be read as "safe base function + final scaling".

### `ln_aie2_bf16`

Definition:

- `ln(x) = log2_aie2_bf16(x) * ln(2)`

Exception behavior:

- exactly the same as safe `log2`

### `log10_aie2_bf16`

Definition:

- `log10(x) = log2_aie2_bf16(x) * log10(2)`

Exception behavior:

- exactly the same as safe `log2`

### `exp_aie2_bf16`

Definition:

- `exp(x) = exp2_aie2_bf16(x * LOG2_E)`

Extra wrapper rules before delegating:

- `+0`, `-0` -> `1`
- finite `x < -92` -> `0`
- finite `x > 88.5` -> `+inf`
- `+inf` -> `+inf`
- `-inf` -> `0`
- `NaN` -> `NaN`

### `exp10_aie2_bf16`

Definition:

- `exp10(x) = exp2_aie2_bf16(x * LOG2_10)`

Extra wrapper rules before delegating:

- `+0`, `-0` -> `1`
- finite `x < -37.9296875` -> `0`
- finite `x > 38.53125` -> `+inf`
- `+inf` -> `+inf`
- `-inf` -> `0`
- `NaN` -> `NaN`

## `div_aie2_bf16`

Regular path:

- `a * inv_aie2_bf16(b)`

Direct exception repair:

| case | result |
| --- | --- |
| either input `NaN` | `NaN` |
| `0 / 0` | `NaN` |
| `inf / inf` | `NaN` |
| nonzero / `0` | signed `inf` |
| `0` / nonzero | signed `0` |
| finite / `inf` | signed `0` |
| `inf` / finite nonzero | signed `inf` |

Sign:

- `sign(a) XOR sign(b)`

## `pow_aie2_bf16`

Regular path:

- `exp2_aie2_bf16(log2_aie2_bf16(base) * exp)`

Invalid domain:

- either input `NaN`
- negative nonzero base

Forced result classes:

| case | result |
| --- | --- |
| `exp == 0` | `1` |
| `base == 1` | `1` |
| `0 ^ positive` | `0` |
| `0 ^ negative` | `+inf` |
| `+inf ^ positive` | `+inf` |
| `+inf ^ negative` | `0` |
| `base > 1`, `exp = +inf` | `+inf` |
| `base > 1`, `exp = -inf` | `0` |
| `0 < base < 1`, `exp = +inf` | `0` |
| `0 < base < 1`, `exp = -inf` | `+inf` |
| invalid domain | `NaN` |

Current limitation:

- negative finite bases are always treated as invalid, even for integer exponents
