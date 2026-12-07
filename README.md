# DAIE

DAIE contains SIMD approximations for `inv`, `exp2`, `exp`, `log2`, and downstream
softmax / entropy workloads across CPU and AIE-oriented implementations.

To rebuild the paper experiments or replay archived measurements, start with
[AE.md](artifact/AE.md) and the [paper appendix](artifact/ae.tex). The
[artifact README](artifact/README.md) provides a quick start for the CPU tables.

This README covers the repository's CPU test harnesses. The original VOTED
example has its own [build guide](use_case/README.md).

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
- Appends accuracy rows to `results/accuracy.csv`.
- Appends sign/exponent-area rows to `results/error_by_input_area.csv`.
- Appends timing rows to `results/throughput.csv`.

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

## Result Files

For current VCK5000 mutual-information application comparisons, use the
[reproducible sparse/dense dataset](results/vck5000_sparse_dense/README.md).
Its default comparison CSVs exclude the HEPHAESTUS URAM v2 design because
its output is incorrect. Superseded VCK5000 application measurements,
figures and analysis scripts are preserved under
[results/legacy/vck5000](results/legacy/vck5000/).

The main scripts append rows; they do not replace old data.

- `results/accuracy.csv`: accuracy statistics for `inv`, `exp2`, `exp`, and
  `log2`.
- `results/error_by_input_area.csv`: accuracy grouped by input sign and
  exponent field.
- `results/throughput.csv`: throughput rows for the same exhaustive sweeps.
- `results/softmax_entropy.csv`: softmax and entropy workload rows.

For one-off checks, pass `--csv` / `--throughput` paths under `/tmp` or another
scratch directory.

## License

DAIE source code is available under the [MIT License](LICENSE).
Bundled third-party code is covered by the license notices included with it.


## Paper Citation

If you find this repository useful, please use the following citation:

```latex
@inproceedings{daie2027brunetta,
  title = {DAIE: A Vectorized Math Library for XDNA},
  author = {Brunetta, Giacomo and Sorrentino, Giuseppe and Santambrogio, Francesco and Conficconi, Davide},
  booktitle = {2027 IEEE International Symposium on High Performance Computer Architecture (HPCA)},
  pages = {1-12},
  year = {2027},
  organization = {IEEE}
}
```

