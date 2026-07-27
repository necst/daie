# Apple Accelerate comparison on ARM

Date: 2026-07-22

Platform: Apple M5, macOS 26.5.1, Apple clang 21.0.0, Accelerate 1.11.

## Setup

Accelerate is part of macOS, so no package installation is required. The test
script enables it automatically for `arm fp32` builds and links with
`-framework Accelerate`. The registered vForce candidates are `vvrecf`,
`vvexp2f`, `vvexpf`, and `vvlog2f`.

If Apple's compiler tools are not installed, install them with:

```sh
xcode-select --install
```

## Experiment

The final run exhaustively tested all 4,294,967,296 fp32 bit patterns for every
function and candidate:

```sh
./test_cpu.sh arm fp32 \
  --machine m5-accelerate-exhaustive \
  --csv results/accelerate_arm_exhaustive_accuracy.csv \
  --error-by-area results/accelerate_arm_exhaustive_error_by_input_area.csv \
  --throughput results/accelerate_arm_exhaustive_throughput.csv
```

The reference is the platform scalar operation: `1.0f/x`, `exp2f`, `expf`, or
`log2f`. Mean and maximum ULP values below cover pairs that the harness
classifies as finite with the same sign; special-value differences are counted
separately as class mismatches.

| Function | DAIE safe mean/max ULP | vForce mean/max ULP | Class mismatches, DAIE/vForce | DAIE safe M elem/s | vForce M elem/s | vForce / DAIE |
|---|---:|---:|---:|---:|---:|---:|
| inv | 0.306865 / 1 | 0.322173 / 1 | 0 / 4,194,302 | 456.9 | 761.4 | 1.67x |
| exp2 | 0.005218 / 1 | 0.004477 / 1 | 0 / 0 | 484.5 | 676.5 | 1.40x |
| exp | 0.265237 / 64 | 0.040084 / 2 | 1 / 0 | 465.7 | 649.2 | 1.39x |
| log2 | 0.007912 / 4 | 0.238540 / 3 | 0 / 0 | 458.3 | 561.9 | 1.23x |

## Findings

- `vvexp2f` is slightly more accurate than DAIE safe on mean ULP, with the
  same 1-ULP maximum.
- `vvexpf` is substantially more accurate than DAIE safe for natural
  exponential: 2 maximum ULP versus 64, and about one-sixth the mean ULP.
- DAIE safe has much lower mean error for `log2`; vForce has a slightly lower
  observed maximum (3 versus 4 ULP).
- DAIE safe has slightly lower finite reciprocal error and correct special
  values. `vvrecf` returns the wrong infinity sign for all nonzero inputs with
  magnitude below bit pattern `0x00200000`: positive inputs map to negative
  infinity and negative inputs map to positive infinity. This accounts for all
  4,194,302 vForce reciprocal class mismatches and infinity-sign mismatches.

## Caveats

- This compares against scalar system libm, not an MPFR oracle.
- Throughput is one run without uncertainty estimates. The harness includes
  input generation and checksum work in the timed interval.
- Each library is exercised through its native interface: vForce receives
  65,536-element arrays, while DAIE receives four-lane NEON vectors. The
  throughput figures therefore describe these APIs in this harness, not only
  the latency of their internal approximation kernels.
- Accuracy results are deterministic; throughput should be repeated under
  controlled frequency and load if it will be used for publication.
