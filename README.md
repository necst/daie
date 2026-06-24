# DAIE

DAIE contains SIMD approximations for `inv`, `exp2`, `log2`, and downstream
softmax / entropy workloads across CPU and AIE-oriented implementations.

This README focuses on how to build and run the test harnesses.

## Requirements

Use the scripts from the repository root.

```sh
cd /path/to/DAIE
```

Compilers default to `gcc` / `g++`, except a few older helper scripts that use
`clang`. Override them when needed:

```sh
CC=clang CXX=clang++ ./test_cpu.sh arm fp32
```

Optional libraries:

- SLEEF: used for fp32 comparison candidates when found.
- Google Highway: used for fp32 comparison candidates when found.

The scripts auto-detect common install locations and also honor:

```sh
export SLEEF_ROOT=/path/to/sleef-or-sleef-build
export HIGHWAY_ROOT=/path/to/highway
```

If a library is not found, the corresponding candidates are skipped and the
script prints a warning.

## CPU Accuracy And Throughput

Use `test_cpu.sh` for exhaustive `inv`, `exp2`, and `log2` sweeps.

```sh
./test_cpu.sh <arm|avx512> [fp32|bf16] [--machine NAME] \
  [--csv PATH] [--throughput PATH]
```

Supported targets:

- `arm fp32`: `NEON_fp32`
- `arm bf16`: `NEON_bf16`
- `avx512 fp32`: `AVX512_fp32`
- `avx512 bf16`: currently recognized, but `AVX512_bf16` is a placeholder and
  will fail until `DAIE.h` / `DAIE.c` are added there.

What it does:

- Sweeps the full input bit-pattern range.
- fp32: `2^32` values, so expect minutes per run.
- bf16: `2^16` values, usually quick.
- Appends accuracy rows to `results/accuracy.csv`.
- Appends timing rows to `results/throughput.csv`.

The reciprocal section includes:

- DAIE safe / unsafe reciprocal.
- Native hardware vector reciprocal baseline:
  `vdivq_f32(1/x)`, `_mm512_div_ps(1/x)`, or bf16 rounded native divide.
- Google Highway reciprocal candidates when available:
  `hwy::Div(1/x)` and `hwy::ApproximateReciprocal+NR`.

Examples:

```sh
# Full ARM fp32 sweep, appending to the default results CSVs.
./test_cpu.sh arm fp32 --machine "$(hostname -s)"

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

## Log2 Bit-Reduction Micro-Benchmark

Use this when changing the log2 range-reduction path.

```sh
./bench_log2_bitreduce.sh
```

It builds `bin/bench_log2_bitreduce` for `NEON_fp32`, checks bit-exact
agreement between the integrated log2 implementation and the standalone
bit-reduction copy over sampled positive inputs, and reports throughput.

## Older Per-ISA Scripts

These scripts are older comparison drivers kept under the implementation
folders:

```sh
./NEON_fp32/run_compare_all.sh
./AVX512_fp32/run_compare_all.sh
```

They are useful for local smoke testing or legacy workflows, but the preferred
CSV-producing entry points are:

```sh
./test_cpu.sh ...
./test_softmax_entropy.sh ...
```

## Result Files

The main scripts append rows; they do not replace old data.

- `results/accuracy.csv`: exhaustive accuracy statistics for `inv`, `exp2`,
  and `log2`.
- `results/throughput.csv`: throughput rows for the same exhaustive sweeps.
- `results/softmax_entropy.csv`: softmax and entropy workload rows.

For one-off checks, pass `--csv` / `--throughput` paths under `/tmp` or another
scratch directory.
