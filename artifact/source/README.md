# DAIE

DAIE contains SIMD approximations for `inv`, `exp2`, `exp`, `log2`, and downstream
softmax / entropy workloads across CPU and AIE-oriented implementations.

This README focuses on how to build and run the test harnesses.

## Requirements

Use the scripts from `artifact/source/`.

```sh
cd /path/to/DAIE/artifact/source
```

Compilers default to `gcc` / `g++`, except a few older helper scripts that use
`clang`. Override them when needed:

```sh
CC=clang CXX=clang++ ./test_cpu.sh arm fp32
```

Optional libraries:

- SLEEF: used for fp32 comparison candidates when found.
- Google Highway: used for fp32 comparison candidates when found.
- Apple Accelerate/vForce: used automatically by `arm fp32` builds on macOS;
  it is part of the operating system and needs no separate package install.

The fp32 harness builds and runs without SLEEF or Highway; when either is
missing, its comparison candidates are skipped with a warning. See
[Optional Comparison Libraries](#optional-comparison-libraries) for setup
instructions.

## Optional Comparison Libraries

The commands below are for Linux and use local prefixes, so they do not
require administrator access. Install Git, CMake, and a C/C++ toolchain first.

### SLEEF

SLEEF needs both its header and library. Build and install it into a local
prefix:

```sh
mkdir -p "$HOME/src"
git clone --depth 1 https://github.com/shibatch/sleef.git "$HOME/src/sleef"
cmake -S "$HOME/src/sleef" -B "$HOME/src/sleef/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/daie-deps/sleef" \
  -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$HOME/src/sleef/build" --parallel
cmake --install "$HOME/src/sleef/build"
export SLEEF_ROOT="$HOME/.local/daie-deps/sleef"
```

The prefix must contain `include/sleef.h` and `lib/libsleef`. The harness uses
`SLEEF_ROOT` for the include path, link path, and runtime library path.

### Google Highway

The harness compiles Highway's wrapper directly against its headers; it does
not need to build or link a Highway library. A source checkout is sufficient:

```sh
mkdir -p "$HOME/src"
git clone --depth 1 https://github.com/google/highway.git "$HOME/src/highway"
export HIGHWAY_ROOT="$HOME/src/highway"
```

`HIGHWAY_ROOT` should be the directory containing `hwy/highway.h`. For a
package-managed installation, set it to the install prefix containing that
header, or leave it unset if the headers are in a detected system or active
Conda prefix.

### Run with the libraries

Set the variables in the same shell in which you run the harness (or add them
to your shell profile). The same optional-library setup applies to Arm NEON
and x86 AVX-512 FP32 runs. Build/install SLEEF on the target architecture
where you will measure.

```sh
# Arm NEON smoke test
./test_cpu.sh arm fp32 --function log2 --sample-count 1048576

# x86 AVX-512 smoke test (requires AVX-512F and FMA)
./test_cpu.sh avx512 fp32 --function log2 --sample-count 1048576
```

These are sampled smoke tests, not exhaustive paper table runs. For the full
x86 example, candidate mapping, output checks and archived comparison path,
see [`artifact/README.md`](../README.md#run-the-x86-candidates-locally).

The scripts auto-detect common install locations and the active Conda prefix.
Their explicit overrides are:

```sh
export SLEEF_ROOT=/path/to/sleef-or-sleef-build
export HIGHWAY_ROOT=/path/to/highway
```

If a library is not found, the corresponding candidates are skipped and the
script prints a warning.

## CPU Accuracy And Throughput

Use `test_cpu.sh` for `log2`, `log`, `log10`, `exp2`, `exp`, `exp10`, and
`inv` sweeps.

```sh
./test_cpu.sh <arm|avx512> [fp32|bf16] [--machine NAME] \
  [--csv PATH] [--error-by-area PATH] [--throughput PATH] \
  [--function log2|log|log10|exp2|exp|exp10|inv] \
  [--sample-count N] [--abs-max X]
```

Supported targets:

- `arm fp32`: `NEON_fp32`
- `arm bf16`: `NEON_bf16`
- `avx512 fp32`: `AVX512_fp32`
- `avx512 bf16`: currently recognized, but `AVX512_bf16` is a placeholder and
  will fail until `DAIE.h` / `DAIE.c` are added there.

What it does:

- Sweeps the full input bit-pattern range by default.
- `--sample-count N` selects `N` evenly spaced bit patterns across the entire
  fp32 or bf16 bit space. This is useful before the exhaustive run.
- `--abs-max X` exhaustively checks the bit patterns in `[-X, X]`; it cannot be
  combined with `--sample-count`.
- fp32: `2^32` values, so expect minutes per run.
- bf16: `2^16` values, usually quick.
- Appends accuracy rows to `bin/results/accuracy.csv`.
- Appends sign/exponent-area rows to `bin/results/error_by_input_area.csv`.
- Appends timing rows to `bin/results/throughput.csv`.

The reciprocal section includes:

- DAIE safe / unsafe reciprocal.
- Native hardware vector reciprocal baseline:
  `vdivq_f32(1/x)`, `_mm512_div_ps(1/x)`, or bf16 rounded native divide.
- Google Highway reciprocal candidates when available:
  `hwy::Div(1/x)` and `hwy::ApproximateReciprocal+NR`.

For fp32, installed SLEEF and Highway implementations are registered for every
function they provide. Highway does not expose an `Exp10` primitive, so that
row is explicitly labeled as the composition `Exp2(x*log2(10))`; SLEEF does
not expose a reciprocal primitive. On Apple silicon, runs also include the
corresponding Accelerate/vForce functions where available (`vvrecf`,
`vvexp2f`, `vvexpf`, `vvlog2f`, `vvlogf`, and `vvlog10f`). No package
installation is necessary. If the compiler tools are missing, install Apple's
Command Line Tools once:

```sh
xcode-select --install
```

Examples:

```sh
# Full ARM fp32 sweep, appending to the default results CSVs.
./test_cpu.sh arm fp32 --machine "$(hostname -s)"

# Representative Apple-silicon experiment over one million uniformly spaced
# fp32 bit patterns, written to scratch CSVs.
scratch_dir="$(mktemp -d /tmp/daie-accelerate.XXXXXX)"
./test_cpu.sh arm fp32 \
  --machine "$(hostname -s)-arm-sample" \
  --sample-count 1048576 \
  --csv "${scratch_dir}/accuracy.csv" \
  --error-by-area "${scratch_dir}/error_by_input_area.csv" \
  --throughput "${scratch_dir}/throughput.csv"

# Full ARM bf16 sweep.
./test_cpu.sh arm bf16 --machine "$(hostname -s)"

# Full AVX-512 fp32 sweep.
./test_cpu.sh avx512 fp32 --machine stellar

# Full run into temporary files. This avoids touching checked-in results.
./test_cpu.sh arm fp32 \
  --machine smoke \
  --csv /tmp/daie_accuracy_smoke.csv \
  --throughput /tmp/daie_throughput_smoke.csv
```

## Softmax And Entropy

Use `test_softmax_entropy.sh` for application-level workloads.

```sh
./test_softmax_entropy.sh <arm|avx512> [fp32|bf16] [softmax|entropy|both] \
  [--csv PATH] [--machine NAME] [--size N] [--trials N] [--seed S] \
  [--lo X] [--hi X] [--max-count N]
```

Defaults:

- workload: `both`
- precision: `fp32`
- CSV: `bin/results/softmax_entropy.csv`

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
./test_softmax_entropy.sh arm fp32 both \
  --machine "$(hostname -s)" \
  --size 1048576 \
  --trials 200 \
  --seed 0x0000002a

# Only entropy, ARM bf16.
./test_softmax_entropy.sh arm bf16 entropy \
  --machine "$(hostname -s)" \
  --size 1048576 \
  --trials 200 \
  --seed 0x0000002a

# Small smoke run into a temporary CSV.
./test_softmax_entropy.sh arm fp32 both \
  --machine smoke \
  --size 64 \
  --trials 2 \
  --seed 0x2a \
  --csv /tmp/daie_softmax_entropy_smoke.csv
```

## Result Files

For current VCK5000 mutual-information application comparisons, use the
[reproducible sparse/dense dataset](results/vck5000_sparse_dense/README.md).
Its default comparison CSVs exclude the HEPHAESTUS URAM v2 design because
its output is incorrect. Superseded VCK5000 application measurements,
figures and analysis scripts are preserved under
[results/legacy/vck5000](results/legacy/vck5000/).

The main scripts append fresh rows to `bin/results/` by default. This
directory is separate from the archived measurements under `results/`.

- `bin/results/accuracy.csv`: accuracy statistics for `inv`, `exp2`, `exp`, and
  `log2`.
- `bin/results/error_by_input_area.csv`: accuracy grouped by input sign and
  exponent field.
- `bin/results/throughput.csv`: throughput rows for the same exhaustive sweeps.
- `bin/results/softmax_entropy.csv`: softmax and entropy workload rows.

For one-off checks, pass `--csv` / `--throughput` paths under `/tmp` or another
scratch directory.
