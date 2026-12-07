# DAIE artifact for HPCA 2027

This directory contains the DAIE experiment sources, runners, and archived measurements. Clone NECST/DAIE using the instructions in AE.md and run the commands below from `artifact/`.

For the paper's artifact appendix, see [ae.tex](ae.tex). For Phoenix setup,
all seven primitive tests, original and DAIE SoftMax, entropy, and VCK5000
mutual information, see [the evaluator instructions](AE.md).

## Reproduce a CPU table column

From `artifact/`, choose the function family (`log` for Table III, `exp` for IV, or `inv` for V) and host (`arm` or `avx512`). Give each command a new output directory.

In this guide, **replay** (`archived`) uses checked-in measurements to
regenerate the comparison report; it does not run the benchmark or collect new
timings. **Measure** (`fresh`) builds and runs the benchmark on the selected
host, then compares those new results with the paper's reference. Fresh
timings describe the machine you ran on and are not expected to match another
processor.

```sh
# Regenerate Table III's Arm column from the archived measurements on any laptop
./runners/cpu-accuracy.sh arm log archived log-reference

# Measure the same column on the Arm host, or the x86 column on the Xeon host
./runners/cpu-accuracy.sh arm log fresh log-arm
./runners/cpu-accuracy.sh avx512 log fresh log-x86
```

Open **`comparison.csv` in the output directory**. Each row uses the manuscript's implementation label and shows paper and measured mean ULP, maximum ULP, and ns/vector. Accuracy is checked at printed precision. Timing is reported as a percentage difference from the paper. A missing baseline or accuracy mismatch yields a nonzero exit status.

Fresh runs build FP32 locally and sweep all 2³² bit patterns for each function in the selected table. Install Highway for all three tables and SLEEF for III–IV (see `source/README.md`). Reference cells come from `DAIE_HPCA (11).pdf`. The archived x86 measurements are from the Xeon Max 9462. The archived Arm measurements identify an Apple M5, while the manuscript captions name Neoverse N1. Use M5 for comparison with the archived Arm timings pending author reconciliation.

### Set up CPU comparison libraries (Arm and x86)

SLEEF and Highway are optional FP32 comparison libraries shared by the Arm
NEON and x86 AVX-512 harnesses. DAIE itself does not depend on them. Build
SLEEF on the target machine/architecture where you will measure; do not copy
an x86-built SLEEF library to an Arm host. Highway is compiled from its
headers for the selected target.

On Linux, with Git, CMake and a C/C++ toolchain available, install both into
your home directory:

```sh
mkdir -p "$HOME/src"
git clone --depth 1 https://github.com/google/highway.git "$HOME/src/highway"
git clone --depth 1 https://github.com/shibatch/sleef.git "$HOME/src/sleef"
cmake -S "$HOME/src/sleef" -B "$HOME/src/sleef/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/daie-deps/sleef" \
  -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$HOME/src/sleef/build" --parallel
cmake --install "$HOME/src/sleef/build"
```

In the same shell you will use for a CPU run, expose these paths:

```sh
export HIGHWAY_ROOT="$HOME/src/highway"
export SLEEF_ROOT="$HOME/.local/daie-deps/sleef"
```

The harness detects the optional libraries from these variables and compiles
the candidates appropriate for the selected CPU target. For other install
locations and detection details, see
[Optional Comparison Libraries](source/README.md#optional-comparison-libraries).

### Run the x86 candidates locally

Run from `artifact/` on a Linux x86-64 machine whose CPU supports AVX-512F and
FMA. The runner compiles with those instruction sets enabled; a generic x86
machine without AVX-512 cannot run this backend. Check the CPU flags with
`lscpu` before starting. This measures your local processor, not the paper's
Xeon Max 9462, so the timings need not match the published x86 timings.

Use the shared comparison-library setup above, then change to the artifact
directory:

```sh
cd /path/to/DAIE/artifact
```

#### 1. Run a smoke test

This confirms the AVX-512 harness builds and collects a small sample. It is
not the exhaustive paper result:

```sh
./runners/cpu.sh avx512 fp32 primitives local-x86-smoke \
  --function log2 --sample-count 1048576
```

This log2 run includes DAIE, SLEEF and Highway candidates that were detected
during the build. There is no native log implementation. Check the build
output for warnings that a comparison library was not found.

#### 2. Main example: measure x86 log (Table III)

After the smoke test, run the exhaustive Table III measurement:

```sh
./runners/cpu-accuracy.sh avx512 log fresh local-x86-table-iii
```

This builds the x86 kernels and measures all three functions (`log2`, `log`,
`log10`) over the full FP32 bit-pattern space. Each run evaluates DAIE and all
detected SLEEF/Highway candidates together; there is no command-line option
for selecting just one implementation. Each candidate's row is identified in
the raw output by the function, `library` and `variant` fields.

#### 3. Extend the run to exp and reciprocal (Tables IV–V)

Use separate output directories for these exhaustive runs:

```sh
./runners/cpu-accuracy.sh avx512 exp fresh local-x86-table-iv
./runners/cpu-accuracy.sh avx512 inv fresh local-x86-table-v
```

These are the paper's implementation instances, identified by function and
the `library,variant` fields in the raw CSVs. The log rows are the main
example; the table also documents which other instances each family measures:

| Table | Function | DAIE | Native | SLEEF | Highway |
| --- | --- | --- | --- | --- | --- |
| III | `log2` | `daie,safe` | — | `sleef,u35`, `sleef,u10` | `highway,accurate`, `highway,fast` |
| III | `log` | `daie,safe` | — | `sleef,u35`, `sleef,u10` | `highway,accurate`, `highway,fast` |
| III | `log10` | `daie,safe` | — | `sleef,u10` | `highway,accurate`, `highway,fast` |
| IV | `exp2` | `daie,safe` | — | `sleef,u35`, `sleef,u10` | `highway,accurate`, `highway,fast` |
| IV | `exp` | `daie,safe` | — | `sleef,u10` | `highway,accurate`, `highway,fast` |
| IV | `exp10` | `daie,safe` | — | `sleef,u35`, `sleef,u10` | `highway,composed-accurate`, `highway,composed-fast` |
| V | `inv` | `daie,safe` | `native,div` | — | `highway,accurate`, `highway,fast` |

#### 4. Read and verify the results

Each output directory contains:

- `accuracy.csv`: one row per measured implementation, including `library`,
  `variant`, `function`, `total_values`, `mean_ulp_finite` and `max_ulp`.
- `throughput.csv`: timing rows keyed by `library`, `variant` and `function`;
  `vectors_per_s` is converted to ns/vector in the comparison.
- `comparison.csv`: the paper's rows with paper and local accuracy/timing
  side-by-side. `MATCH` means the accuracy matches the paper at printed
  precision; timing is shown as a percentage difference.

For the main example, open `local-x86-table-iii/comparison.csv`. For `log2`,
the paper rows are `log2f_u35` and `log2f_u10` (SLEEF), `Log2` and `FastLog2`
(Highway), and `daie_log2` (DAIE). Each row shows the paper and measured
mean/max ULP and ns/vector. In `accuracy.csv` and `throughput.csv`, identify
the same rows by `function=log2` and `library,variant`: `sleef,u35`,
`sleef,u10`, `highway,accurate`, `highway,fast`, and `daie,safe`.

For the native reciprocal example, open `local-x86-table-v/comparison.csv`:
inspect `div(1,x)` for native, `Div(1,x)` and `Approx.+NR` for Highway, and
`daie_inv` for DAIE. Their raw `function=inv` rows use `native,div`,
`highway,accurate`, `highway,fast`, and `daie,safe`. SLEEF has no reciprocal
candidate. Confirm `total_values` is `4294967296` for exhaustive rows.
`comparison.csv` checks only implementations printed in the paper, while
raw CSVs may contain additional measured variants, such as DAIE's unsafe
kernels.

If a required optional library was not detected, its rows will be absent and
the table comparison will fail with a missing-row status. Tables III–IV need
both SLEEF and Highway; Table V needs Highway, while its native divide needs
no separate library. To compare the archived Xeon results without an
AVX-512-capable machine, use archived mode instead; it does not make a local
measurement:

```sh
./runners/cpu-accuracy.sh avx512 log archived x86-log-reference
```

| Location | Contents and intended use |
| --- | --- |
| source/ | CPU kernels, test harnesses, polynomial fitting code and both accelerator kernel trees. The original CPU build guide is in source/README.md. |
| source/AIE_fp32/ | First-generation AIE FP32 kernels. Add the matching remote test project, build configuration and cycle collection procedure here. |
| source/AIEML_bf16/ | AIE-ML BF16 kernels and variants. Add the matching remote build, baseline, ablation and scaling tests here. |
| source/experiments/vck5000_sparse_dense/ | VCK5000 comparison driver. Bundled XRT hosts run the extracted images. |
| evidence/ | Local snapshot of results, reference data, table source and CPU output. source/results links here for existing relative paths. |
| runners/ | Shell entry points for the available CPU and VCK5000 drivers. The AIE-ML runner provides isolated setup, workload builds and Figure 5 replay. |

## Run on a measurement host

Choose a new output directory for each invocation. Example commands for a sampled Arm primitive run, a full x86 primitive run and an Arm application run follow.

~~~sh
./runners/cpu.sh arm fp32 primitives arm-smoke --sample-count 1024
./runners/cpu.sh avx512 fp32 primitives x86-full
./runners/cpu.sh arm fp32 applications arm-applications
~~~

Check source/README.md for compiler and comparison-library settings. Verify the expected baseline libraries appear in the run. The AVX512 BF16 directory is currently a placeholder. On the board host, substitute the actual integration tree and allocated device below.

~~~sh
./runners/vck5000.sh --images /path/to/vck5000-runtime --device 2 --output /path/to/new-run
~~~

## Paper coverage and completion

| Paper material | Local material | Work before release |
| --- | --- | --- |
| Tables I–II and Figures 1, 2, 7 | Kernel sources and evidence/results/platforms | Confirm configurations against the final paper. |
| Figure 3 | source/Polynomials | Verify the fitting inputs and regenerate the degree comparison. |
| Tables III–V and Figure 4 | CPU CSVs, results/accuracy_aie and error-by-area analysis under evidence | CPU columns have table runners. Confirm Arm attribution and accelerator inputs. |
| Tables VI–VII and Figure 5 | Accelerator kernels and summaries in evidence/results/aieml | Run the Phoenix accuracy, dependent chain, and sampled cycle suite. Check the older archives against the paper mask. |
| Figure 6 | Application CSVs and plotting code in evidence/results | Run original LUT and DAIE SoftMax and entropy. Match each scalar denominator to the plotted workload. |
| Table VIII and Figure 8 | [Offline image inspection and matched Vivado reports](evidence/vck5000-utilization/README.md), plus legacy and sparse/dense measurements under evidence/results | Verify the outstanding DAIE (1,1) utilization report, B-25 clock discrepancy and runtime power. |

The completed artifact should include an offline reporting command that regenerates tables and figures from frozen inputs, plus a mapping from each table row or plotted series to its producer. The local audit spans manuscript revisions; confirm the submission revision before freezing reference data. On each remote host collect the exact source revision, dependencies, build and run commands, raw logs, and elapsed time. Pin the mlir-aie revision actually used on each accelerator host.

## Build on the target CPU

Run `./runners/build-cpu.sh arm fp32` on the Arm host or
`./runners/build-cpu.sh avx512 fp32` on the AVX-512 host to compile the
primitive benchmark. Arm also supports `bf16` on a BF16-capable host.
The script honors the compiler and library settings in source/README.md
and writes the executable and objects under the Git-ignored source/bin/.
The CPU measurement runner also builds before running. The VCK5000 runner
builds host executables locally and currently requires board images on the
measurement host. See [AE.md](AE.md#vck5000-hardware-images-accuracy-and-mutual-information) for hardware builds and targeted runs.
