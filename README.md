# DAIE

DAIE contains SIMD approximations for `inv`, `exp2`, `exp`, and `log2`, and downstream
softmax / entropy workloads across CPU and AIE-oriented implementations.

## Repository Layout

- `library/` — the per-architecture implementations: `NEON_fp32`, `NEON_bf16`,
  `AVX512_fp32`, `AVX512_bf16` (placeholder), `AIE_fp32`, `AIEML_bf16`, plus the
  shared `highway_wrap.cc`/`highway_wrap.h` comparison wrapper.
- `test/` — the CPU accuracy/throughput and softmax/entropy test harnesses
  (`accuracy_test.c`, `entropy_test.c`, `softmax_test.c`) and the driver scripts
  (`test_cpu.sh`, `test_softmax_entropy.sh`) described below.
- `use_case/` — VOTED, the AI-Engine/FPGA toolkit used to deploy DAIE's kernels
  as a real accelerator on Versal hardware. See [`use_case/README.md`](use_case/README.md).
- `Polynomials/` — the polynomial-fitting tools used to derive the approximation
  coefficients. See [`Polynomials/README.md`](Polynomials/README.md).
- `results/` — accumulated accuracy/throughput CSVs, plots, and notebooks from
  past test runs.

This README focuses on how to build and run the test harnesses in `test/`.

## Requirements

Run the scripts from the repository root.

```sh
cd /path/to/DAIE
```

Compilers default to `gcc` / `g++`, except a few older helper scripts that use
`clang`. Override them when needed:

```sh
CC=clang CXX=clang++ ./test/test_cpu.sh arm fp32
```

Optional libraries:

- SLEEF: used for fp32 comparison candidates when found.
- Google Highway: used for fp32 comparison candidates when found.
- Apple Accelerate/vForce: used automatically by `arm fp32` builds on macOS;
  it is part of the operating system and needs no separate package install.

The scripts auto-detect common install locations and also honor:

```sh
export SLEEF_ROOT=/path/to/sleef-or-sleef-build
export HIGHWAY_ROOT=/path/to/highway
```

If a library is not found, the corresponding candidates are skipped and the
script prints a warning.

## CPU Accuracy And Throughput

Use `test/test_cpu.sh` for `inv`, `exp2`, `exp`, and `log2` sweeps.

```sh
./test/test_cpu.sh <arm|avx512> [fp32|bf16] [--machine NAME] \
  [--csv PATH] [--error-by-area PATH] [--throughput PATH] \
  [--function inv|exp2|exp|log2] [--sample-count N] [--abs-max X]
```

Supported targets:

- `arm fp32`: `library/NEON_fp32`
- `arm bf16`: `library/NEON_bf16`
- `avx512 fp32`: `library/AVX512_fp32`
- `avx512 bf16`: currently recognized, but `library/AVX512_bf16` is a
  placeholder and will fail until `DAIE.h` / `DAIE.c` are added there.

What it does:

- Sweeps the full input bit-pattern range by default.
- `--sample-count N` selects `N` evenly spaced bit patterns across the entire
  fp32 or bf16 bit space. This is useful before the exhaustive run.
- `--abs-max X` exhaustively checks the bit patterns in `[-X, X]`; it cannot be
  combined with `--sample-count`.
- fp32: `2^32` values, so expect minutes per run.
- bf16: `2^16` values, usually quick.
- Appends accuracy rows to `results/accuracy.csv`.
- Appends sign/exponent-area rows to `results/error_by_input_area.csv`.
- Appends timing rows to `results/throughput.csv`.

The reciprocal section includes:

- DAIE safe / unsafe reciprocal.
- Native hardware vector reciprocal baseline:
  `vdivq_f32(1/x)`, `_mm512_div_ps(1/x)`, or bf16 rounded native divide.
- Google Highway reciprocal candidates when available:
  `hwy::Div(1/x)` and `hwy::ApproximateReciprocal+NR`.

On Apple silicon, fp32 runs also include Accelerate/vForce's `vvrecf`,
`vvexp2f`, `vvexpf`, and `vvlog2f`. No package installation is necessary. If
the compiler tools are missing, install Apple's Command Line Tools once:

```sh
xcode-select --install
```

Examples:

```sh
# Full ARM fp32 sweep, appending to the default results CSVs.
./test/test_cpu.sh arm fp32 --machine "$(hostname -s)"

# Representative Apple-silicon experiment over one million uniformly spaced
# fp32 bit patterns, written to scratch CSVs.
scratch_dir="$(mktemp -d /tmp/daie-accelerate.XXXXXX)"
./test/test_cpu.sh arm fp32 \
  --machine "$(hostname -s)-arm-sample" \
  --sample-count 1048576 \
  --csv "${scratch_dir}/accuracy.csv" \
  --error-by-area "${scratch_dir}/error_by_input_area.csv" \
  --throughput "${scratch_dir}/throughput.csv"

# Full ARM bf16 sweep.
./test/test_cpu.sh arm bf16 --machine "$(hostname -s)"

# Full AVX-512 fp32 sweep.
./test/test_cpu.sh avx512 fp32 --machine stellar

# Full run into temporary files. This avoids touching checked-in results.
./test/test_cpu.sh arm fp32 \
  --machine smoke \
  --csv /tmp/daie_accuracy_smoke.csv \
  --throughput /tmp/daie_throughput_smoke.csv
```

## Softmax And Entropy

Use `test/test_softmax_entropy.sh` for application-level workloads.

```sh
./test/test_softmax_entropy.sh <arm|avx512> [fp32|bf16] [softmax|entropy|both] \
  [--csv PATH] [--machine NAME] [--size N] [--trials N] [--seed S] \
  [--lo X] [--hi X] [--max-count N]
```

Defaults:

- workload: `both`
- precision: `fp32`
- CSV: `results/softmax_entropy.csv`

Softmax options:

- `--size N`: vector length, default `1024`
- `--trials N`: number of vectors, default `200`
- `--lo X --hi X`: random input range, default `-8` to `8`
- `--seed S`: deterministic RNG seed

Entropy options:

- `--size N`: histogram length, default `1024`
- `--trials N`: number of histograms, default `1000`
- `--max-count N`: maximum random bin count, default `1024`
- `--seed S`: deterministic RNG seed

fp32 softmax/entropy candidates include SLEEF and Google Highway when
available. bf16 runs use the bf16 DAIE and scalar-reference candidates; Highway
comparison is fp32-only.

Examples:

```sh
# Paper-scale fp32 softmax + entropy on ARM.
./test/test_softmax_entropy.sh arm fp32 both \
  --machine "$(hostname -s)" \
  --size 1048576 \
  --trials 200 \
  --seed 0x0000002a

# Only entropy, ARM bf16.
./test/test_softmax_entropy.sh arm bf16 entropy \
  --machine "$(hostname -s)" \
  --size 1048576 \
  --trials 200 \
  --seed 0x0000002a

# Small smoke run into a temporary CSV.
./test/test_softmax_entropy.sh arm fp32 both \
  --machine smoke \
  --size 64 \
  --trials 2 \
  --seed 0x2a \
  --csv /tmp/daie_softmax_entropy_smoke.csv
```

## Result Files

The main scripts append rows; they do not replace old data.

- `results/accuracy.csv`: accuracy statistics for `inv`, `exp2`, `exp`, and
  `log2`.
- `results/error_by_input_area.csv`: accuracy grouped by input sign and
  exponent field.
- `results/throughput.csv`: throughput rows for the same exhaustive sweeps.
- `results/softmax_entropy.csv`: softmax and entropy workload rows.

For one-off checks, pass `--csv` / `--throughput` paths under `/tmp` or another
scratch directory.

## Accelerator Deployment

`use_case/` packages DAIE's kernels as an actual accelerator built with VOTED, a
toolkit for AI-Engine/FPGA development on Xilinx/AMD Versal systems: AI Engine
kernel code, the PL (FPGA) component, linking configuration, and host software
to run on hardware or in emulation. See [`use_case/README.md`](use_case/README.md)
for the full build and run instructions.
