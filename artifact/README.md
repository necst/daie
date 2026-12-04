# DAIE artifact for HPCA 2027

This directory contains the DAIE experiment sources, runners, and archived measurements. Clone NECST/DAIE using the instructions in AE.md and run the commands below from `artifact/`.

For the paper's artifact appendix, see [ae.tex](ae.tex). For Phoenix setup,
all seven primitive tests, original and DAIE SoftMax, entropy, and VCK5000
mutual information, see [the evaluator instructions](AE.md).

## Reproduce a CPU table column

From `artifact/`, choose the function family (`log` for Table III, `exp` for IV, or `inv` for V) and host (`arm` or `avx512`). Give each command a new output directory.

```sh
# Regenerate Table III's Arm column from the archived measurements on any laptop
./runners/cpu-accuracy.sh arm log archived log-reference

# Measure the same column on the Arm host, or the x86 column on the Xeon host
./runners/cpu-accuracy.sh arm log fresh log-arm
./runners/cpu-accuracy.sh avx512 log fresh log-x86
```

Open **`comparison.csv` in the output directory**. Each row uses the manuscript's implementation label and shows paper and measured mean ULP, maximum ULP, and ns/vector. Accuracy is checked at printed precision. Timing is reported as a percentage difference from the paper. A missing baseline or accuracy mismatch yields a nonzero exit status.

Fresh runs build FP32 locally and sweep all 2³² bit patterns for each function in the selected table. Install Highway for all three tables and SLEEF for III–IV (see `source/README.md`). Reference cells come from `DAIE_HPCA (11).pdf`. The archived x86 measurements are from the Xeon Max 9462. The archived Arm measurements identify an Apple M5, while the manuscript captions name Neoverse N1. Use M5 for comparison with the archived Arm timings pending author reconciliation.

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
