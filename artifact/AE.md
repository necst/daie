# DAIE paper reproduction guide

This guide walks through reproducing the paper's main figures and tables.
**Replay** means regenerate a report or plot from checked-in measurements; it
does not collect new timings. **Measure** means run the benchmark on a
hardware target and record new results. Fresh measurements can be compared
with the paper, but their timings reflect the machine used. Use a new output
directory for each fresh run and preserve its raw outputs alongside summaries.

Use a GitHub account with read access to NECST/DAIE for the source, VCK5000
images and Phoenix wheelhouse. The CPU table runner uses the November 26
revision (`DAIE_HPCA (11).pdf`); the Phoenix comparison uses the December 3
revision (`DAIE_HPCA (13).pdf`). Keep these paper revisions in mind when
comparing output to the archived reference values.

```sh
git clone --branch main https://github.com/NECST/DAIE.git
cd DAIE/artifact
```

## Minimum system requirements

There is no single host that can freshly measure every paper result. Archived
results and plots can be replayed with the analysis environment; fresh
measurements require the matching processor or accelerator below.

| AE task | Minimum OS and hardware | Required software |
| --- | --- | --- |
| Replay archived plots and summaries | Linux or macOS; no accelerator | Python 3.12 analysis environment with NumPy, pandas, Matplotlib, lxml, and IPython. |
| Fresh x86 CPU Tables III–V and CPU Figure 4 | Linux x86-64 with AVX-512F and FMA exposed to the process | GCC/G++ and Make; Git/CMake if building dependencies from source. SLEEF and Highway supply comparison rows. Tables III–IV need both; Table V needs Highway, while native vector divide is built in. |
| Fresh Arm CPU tables | Linux AArch64 with NEON, or Apple silicon/macOS | Native C/C++ toolchain; Highway and SLEEF for the same comparison rows. Apple Accelerate is available on macOS. |
| Fresh Table VI simulator run | Host supported by the installed Vitis toolchain; no accelerator board required for simulation | Vitis 2022.2.2 AIE compiler/simulator and the VCK5000 QDMA 202220_1 platform. |
| Fresh AIE-ML Table VII and Figures 5–6 | x86-64 Ubuntu 24.04 with a Phoenix Ryzen AI NPU1 | Python 3.12, XRT, `amdxdna`, GNU Make, CMake, g++, Boost headers, and the supplied offline MLIR-AIE/LLVM-AIE wheelhouse. |
| Fresh Table VIII resource reports | Linux build host; a physical board is not needed to build/rout designs or inspect xclbin metadata | Vitis 2022.2, `xilinx_vck5000_gen4x8_qdma_2_202220_1`, XRT `xclbinutil`, and the matching Vivado reports. |
| Fresh Figure 8 latency and energy | Linux board host with a physical AMD Versal VCK5000 and working XRT | XRT host tools/libraries; runtime power additionally needs `xbutil` telemetry during the workload. |

For the x86 CPU measurements, WSL2 is suitable only when its Linux process
sees both `avx512f` and `fma` in `lscpu`. The Intel Core Ultra 7 165H reported
in the initial check does not provide AVX-512, so it cannot produce the
paper's AVX-512 measurements under WSL2 or native Linux. The x86 runner has no
AVX2 fallback. Use an AVX-512-capable CPU, or treat an AVX2 port as a separate
experiment rather than a reproduction of the paper's x86 column.

## Reproduction roadmap

Follow these steps in order. The detailed sections below contain environment
setup, command syntax, output locations and interpretation notes for each
stage.

| Step | Paper result | What to do |
| --- | --- | --- |
| 1. Replay analysis | Figures 3–4 | Create the Python analysis environment, then regenerate the archived polynomial-fit and per-input-area plots in [Replay and measure Figures 3 and 4](#replay-and-measure-figures-3-and-4). No accelerator is needed. |
| 2. Reproduce CPU tables | Tables III–V; Figure 4 evidence | Compare archived CPU columns anywhere, or run exhaustive sweeps on matching Arm and AVX-512 hosts. Follow the [CPU table instructions](README.md#reproduce-a-cpu-table-column). Figure 4 uses the positive-FP32 `log2` input-area evidence. |
| 3. Reproduce AIE-1 cycles | Table VI | Replay recorded cycles on any machine, or run the simulator with the Vitis 2022.2.2 AIE toolchain. Follow [First-generation AIE sampled cycles](#first-generation-aie-sampled-cycles-table-vi). |
| 4. Reproduce Phoenix results | Table VII; Figures 5–6 | Set up the Phoenix Ryzen AI NPU once, then run primitive accuracy, timing and cycle presets, followed by application presets. Follow [AIE-ML setup](#reproduce-the-aie-ml-environment-and-experiments) and [Phoenix primitives and applications](#phoenix-primitives-and-applications). |
| 5. Reproduce VCK5000 results | Table VIII; Figure 8 | Inspect archived xclbin metadata and routed reports without a board, then use a physical VCK5000 for application latency and power measurements. Follow [VCK5000 reproduction](#vck5000-hardware-images-accuracy-and-mutual-information). |
| 6. Verify static paper material | Tables I–II; Figures 1, 2 and 7 | Check function definitions, platform records and design diagrams against the paper revision selected above. These items do not have a single experiment runner. |

## Replay and measure Figures 3 and 4

### Python analysis environment

From `artifact/`, create an environment for the analysis and plotting scripts.
Use either a virtual environment with pip:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib lxml ipython
~~~

Or create the equivalent Conda environment from the included
[environment.yml](environment.yml):

~~~sh
conda env create -f environment.yml
conda activate daie-analysis
python -m pip install ipython
~~~

These are analysis dependencies only; the Phoenix and VCK5000 runners have
separate hardware and toolchain requirements described below.

Run the plotting scripts against the saved notebook results and archived FP32
per-input-area measurements:

~~~sh
python3 source/Polynomials/plot_loss_comparison_worst_case_ulp_3x1.py
python3 evidence/results/plot_log2_error_by_input_area.py
~~~

Figure 3 is written to `source/Polynomials/loss_comparison_worst_case_ulp_3x1.pdf`.
For fresh fits, open `log_fit.ipynb`, `exp_fit.ipynb`, and `inv.ipynb` in
Jupyter, run all cells, and save their outputs before plotting. Figure 4 is written
to `evidence/results/error_by_input_area_log2.pdf` and a matching PNG.

To measure the CPU portion of Figure 4 on an AVX-512 host, first install and
enable optional SLEEF and Highway as described in
[source/README.md](source/README.md). Run from `artifact/`; the exhaustive
`log2` sweep covers all FP32 bit patterns and can take a long time:

~~~sh
mkdir -p figure4-x86
./source/test_cpu.sh avx512 fp32 --function log2 --machine local-x86 \
  --csv "$PWD/figure4-x86/accuracy.csv" \
  --error-by-area "$PWD/figure4-x86/error_by_input_area.csv" \
  --throughput "$PWD/figure4-x86/throughput.csv"
cp evidence/results/plot_log2_error_by_input_area.py figure4-x86/
mkdir -p figure4-x86/accuracy_aie
cp evidence/results/accuracy_aie/logtest_log2_hw.csv figure4-x86/accuracy_aie/
python3 figure4-x86/plot_log2_error_by_input_area.py
~~~

This plot combines the new CPU sweep with the archived AIE curve copied in the
last two commands. To measure that AIE curve too, use the VCK5000 accuracy
procedure below and stage its `hw_accuracy_bundle/logtest_log2_hw.csv` in
`figure4-x86/accuracy_aie/` instead. The full AIE accuracy run covers the
FP32 domain in 2^24-value chunks and is hardware-intensive; the plotting
script expects that chunk size. The Figure 4 output is written inside
`figure4-x86/`.

## CPU tables III–V

The CPU table runner compares each implementation against the paper's recorded
mean/max ULP and ns/vector. First replay the archived columns on any machine;
then, if reproducing fresh measurements, run the matching command on each
target host. Each invocation needs a new output directory.

~~~sh
# Replay the archived Arm column for Table III.
./runners/cpu-accuracy.sh arm log archived log-reference

# Measure Table III on the Arm and AVX-512 hosts.
./runners/cpu-accuracy.sh arm log fresh log-arm
./runners/cpu-accuracy.sh avx512 log fresh log-x86
~~~

Use `exp` for Table IV and `inv` for Table V. Open `comparison.csv` in each
output directory. Fresh table sweeps cover all FP32 bit patterns and require
matching Arm or AVX-512 hardware; install Highway for all three tables and
SLEEF for Tables III–IV (see [source/README.md](source/README.md)). A missing
baseline or accuracy mismatch is reported as a failure. The archived Arm
measurements identify an Apple M5, while the manuscript captions name
Neoverse N1; retain that distinction when interpreting timing.

### Measure x86 DAIE and comparison libraries

Run these steps from `artifact/` on the x86 machine that will do the
measurement. The AVX-512 backend requires an x86-64 CPU with both AVX-512F
and FMA; this measures that local CPU, not the paper's Xeon Max 9462.

1. Check the machine and instruction flags:

   ~~~sh
   lscpu | grep -E '^(Architecture|Flags):'
   ~~~

   Confirm `x86_64`, `avx512f`, and `fma` are present before running the
   backend. If `avx512f` is absent, stop here: this x86 harness has no generic
   x86 fallback and its AVX-512 binaries will not run safely on that CPU.
   Virtualized environments, including WSL2, may mask host flags. Check the
   physical CPU; if AVX-512 is supported there but is still absent in Linux,
   use a Linux environment that exposes it or an AVX-512-capable host.
2. Install SLEEF and Highway, then expose `SLEEF_ROOT` and `HIGHWAY_ROOT` in
   this shell. Follow [the x86 dependency setup](README.md#run-the-x86-candidates-locally);
   both libraries are optional, but missing dependencies mean their candidate
   rows will be skipped.
3. Build and run a sampled smoke test before the exhaustive measurements:

   ~~~sh
   ./runners/cpu.sh avx512 fp32 primitives local-x86-smoke \
     --function log2 --sample-count 1048576
   ~~~

   Confirm the build output detects both libraries and the run completes.
   The sample is only a smoke test, not a paper result.
4. Run each exhaustive paper family in its own output directory:

   ~~~sh
   ./runners/cpu-accuracy.sh avx512 log fresh local-x86-table-iii
   ./runners/cpu-accuracy.sh avx512 exp fresh local-x86-table-iv
   ./runners/cpu-accuracy.sh avx512 inv fresh local-x86-table-v
   ~~~

   `log` covers `log2`, `log`, and `log10`; `exp` covers `exp2`, `exp`, and
   `exp10`; `inv` covers reciprocal. Every function is swept over all 2^32
   FP32 bit patterns. Each family measures DAIE and every detected
   literature-comparison implementation together; the runner does not select
   one candidate at a time.
5. Open each `comparison.csv` for the paper's rows and use `accuracy.csv` and
   `throughput.csv` to inspect all measured candidates. Match rows by
   `function`, `library`, and `variant`. The log and exp comparisons are
   SLEEF and Highway; reciprocal has native vector divide and Highway, with
   no SLEEF reciprocal candidate. Check `total_values` is `4294967296` for
   each exhaustive row and ensure no required candidate is missing.

The archived x86 column can be compared on any machine with
`./runners/cpu-accuracy.sh avx512 log archived x86-log-reference`; archived
mode does not measure local performance.

Figure 4 uses positive-FP32 `log2` per-input-area measurements. The earlier
plot command replays all archived CPU and AIE data; the fresh command above
measures CPU data and uses archived AIE data unless you replace it with a new
VCK5000 sweep.

## Figure 6 CPU measurements and replay

Replay the archived Figure 6 plot (including the archived CPU and AIE-ML
measurements) from `artifact/`:

~~~sh
(cd evidence/results && python3 regenerate_softmax_entropy_speedup_claude.py)
~~~

To measure the CPU rows, run the SoftMax and entropy workloads separately:
their paper trial counts and seeds differ. Install SLEEF and Highway first if
you want all comparison-library rows. This example recreates the two Porthos
FP32 workload inputs on an AVX-512 host and appends all candidate results to
one CSV:

~~~sh
mkdir -p figure6-porthos
./source/test_softmax_entropy.sh avx512 fp32 softmax \
  --machine porthos --size 1048576 --trials 200 --seed 0x2695d83e \
  --csv "$PWD/figure6-porthos/softmax_entropy.csv"
./source/test_softmax_entropy.sh avx512 fp32 entropy \
  --machine porthos --size 1048576 --trials 1000 --seed 0x51816188 \
  --csv "$PWD/figure6-porthos/softmax_entropy.csv"
~~~

For the complete CPU comparison, repeat both commands on each original host
using the target and seeds below. Use `avx512` on Porthos and Stellar, and
`arm` on M5 and Sami.

| Machine | Target | SoftMax seed (200 trials) | Entropy seed (1,000 trials) |
| --- | --- | --- | --- |
| `porthos` | `avx512` | `0x2695d83e` | `0x51816188` |
| `stellar` | `avx512` | `0x1dcf2e9e` | `0x5d5df36e` |
| `m5` | `arm` | `0x079b1820` | `0x070fdfca` |
| `sami` | `arm` | `0x8ffb789f` | `0xb922bd1f` |

Use the output CSV's scalar `expf` row for the SoftMax denominator and scalar
`log2f` row for the entropy denominator. A local x86 run reproduces only that
host's measurements; it does not replace the four-platform paper comparison.
The CSV is fresh evidence, not an input to the archived plot regeneration
command above.

## First-generation AIE sampled cycles (Table VI)

From `artifact/`, regenerate Table VI with Python 3 from the recorded
simulator outputs, FP32 inputs and compiler listings. Supply a new output
directory.

~~~bash
./runners/aie1.sh primitive-cycles archived primitive-cycles-replay
~~~

Open `primitive-cycles-replay/LATENCY_RANGES.md` for the seven rows. The
runner checks the regenerated `summary.csv` against the original host archive.
The 256-input scalar `log2` maximum is 3,513 cycles in the archived measurement
and 3,512 in the reference PDF. Preserve the measured value when reporting
this discrepancy.

For a fresh run, load the Vitis 2022.2.2 AIE compiler and simulator with the
VCK5000 QDMA 202220_1 platform installed at the path in `latency_ranges.py`,
then run:

~~~bash
./runners/aie1.sh primitive-cycles fresh primitive-cycles-fresh
~~~

The simulator uses three workers. The original project was
`Hpps24-fpga2aie/Versal/primitive_cc` on `arch-shared-students`. The separate
board accuracy projects and FPGA case study require a visible accelerator for
hardware execution.

## Reproduce the AIE-ML environment and experiments

Run the following commands from the artifact directory. The hardware target is an x86-64 Ubuntu 24.04 MiniPC with a Phoenix Ryzen AI NPU1. It needs Python 3.12 with venv, GNU Make, CMake, g++, Boost development headers, the `amdxdna` driver and XRT under `/opt/xilinx/xrt` with its headers and libraries. Reserve the NPU for fresh measurements. See the [Porthos reproduction report](evidence/results/aieml/porthos-2026-12-07/README.md) for the hardware comparison with Table VII and Figures 5–6.

### Set up once

Download the [offline AIE-ML wheelhouse](https://github.com/NECST/DAIE/releases/download/ae-phoenix-wheelhouse/DAIE-AIEML-wheelhouse-2026-12-02.tar) (SHA-256 `ea1282124d34833516f7ddc350b0a465d4ccf2c73ff36f458dba30792fbaef72`). Extract it once if the wheelhouse is absent. The runner checks the 133 wheel hashes against source/experiments/aieml/wheels.sha256. It installs from those local wheels into a new directory. If you use the GitHub CLI, authenticate with `gh auth login` and download the asset as shown below.

~~~bash
gh release download ae-phoenix-wheelhouse --repo NECST/DAIE \
  --pattern 'DAIE-AIEML-wheelhouse-2026-12-02.tar'
echo 'ea1282124d34833516f7ddc350b0a465d4ccf2c73ff36f458dba30792fbaef72  DAIE-AIEML-wheelhouse-2026-12-02.tar' | sha256sum -c -
tar xf DAIE-AIEML-wheelhouse-2026-12-02.tar -C source/experiments/aieml
./runners/aieml.sh setup review-env
~~~

Setup installs the recorded MLIR-AIE Python package and LLVM-AIE compiler. The compiler wheel carries a CPython 3.10 tag. Setup installs its native tools into a separate compiler directory while IRON runs under Python 3.12. It discovers the Clang resource directory and creates the AIE2 runtime links inside this environment. The runner loads XRT and the environment for each command. The bundle includes the host's installed aie-python-extras and einspect repacked as wheels, including the extras source revision f08db0630a6121b9811cf98fbf5dafb79d3fecfe.

### Target one result

The [Phoenix preset reference](source/experiments/aieml/PRESETS.md) lists the workloads, compile-time selectors, runtime settings, outputs and remaining paper comparisons. The same text is available with `./runners/aieml.sh list`. Use a new output directory for each invocation.

~~~bash
# Replay all eight archived Figure 5 lengths and verify against the reference CSV.
./runners/aieml.sh exec review-env \
  ./runners/aieml.sh exp-sweep archived figure5-replay

# Measure the original prebuilt host/image and a source rebuild on Phoenix.
./runners/aieml.sh exp-sweep prebuilt figure5-prebuilt review-env
./runners/aieml.sh exp-sweep fresh figure5-fresh review-env

# Optional: build a length sweep without launching it.
./runners/aieml.sh exp-sweep build figure5-build review-env
~~~

Omitting the final length runs all eight sizes: 16, 32, 64, 128, 256, 512,
1024 and 2048 BF16 elements. Compare `figure5-prebuilt/exp-sweep/summary.csv`
with `figure5-replay/summary.csv` and `figure5-fresh/summary.csv`.
Archived mode checks its output against the frozen reference CSV. The
[Porthos reproduction report](evidence/results/aieml/porthos-2026-12-07/README.md)
records a full run and its measurements.

The paper also compares linked footprint for one 1,024-element graph. The
archived section listings and byte counts are in the Porthos report's
`footprint/` directory. For a fresh build, inspect
`figure5-fresh/n1024/core_0_2.elf` with the LLVM tools installed in
`review-env`:

~~~sh
review-env/compiler/llvm-aie/bin/llvm-objdump -h \
  figure5-fresh/n1024/core_0_2.elf
~~~

Record code and static-data bytes separately for LUT, safe DAIE, and unsafe
DAIE. The current sweep runner does not emit a footprint summary, so retain
the ELF and section listing with the fresh run.

## Phoenix primitives and applications

After setup, use a different output directory for each command.

~~~bash
# All 65,536 BF16 encodings, seven DAIE primitives and host baseline rows.
TEST=exhaustive WARMUP=0 REPEAT=1 ./runners/aieml.sh primitives prebuilt bf16-accuracy review-env
# Rebuild the Table VII accuracy kernels with the archived exponential polynomials.
TEST=exhaustive WARMUP=0 REPEAT=1 ./runners/aieml.sh primitives fresh-paper bf16-accuracy-build review-env
# Dependent-vector timing. Choose distinct run directories when changing chain settings.
TEST=chained ./runners/aieml.sh primitives prebuilt bf16-chain review-env
# Existing summaries on any laptop, or regenerate hardware traces on Phoenix.
./runners/aieml.sh cycles archived cycle-reference
./runners/aieml.sh cycles fresh cycle-board review-env
# Original LUT SoftMax, DAIE safe/unsafe SoftMax and entropy, and historical streaming SoftMax.
WARMUP=5 REPEAT=100 ./runners/aieml.sh applications fresh applications-board review-env
~~~

The accuracy sweep writes `measurements/math3_error_details.csv` and `measurements/normal_ulp.csv`. The latter keeps normal BF16 inputs and normal rounded libm reference outputs, and counts nonnormal device outputs separately. The exhaustive host reports full-domain errors for the unchecked and vendor variants. Use `normal_ulp.csv` for Table VII. For chained latency use `measurements/math3_results.csv` and divide average launch/wait time in µs by dependent iterations per element for one active tile (the default). The vendor comparison rows are `default,inv` and `default,exp_e`.

`prebuilt` uses the original Table VII image. `fresh-paper` requires GNU Patch and restores the archived degree-six natural and base-10 exponential polynomials in the build directory. Read its output under `ivoted/measurements/`. `fresh` builds the current degree-two kernels for those functions.

The cycle suite includes log2, natural log, log10, exp2, natural exp, exp10, and reciprocal, with checked and unchecked DAIE variants and the corresponding vendor reciprocal and LUT experiments. Each suite writes its own `summary.csv`, raw cycles, and numeric verification data on fresh runs. The original summaries remain under `evidence/results/aieml/cycles/`. Trace cycles and dependent-chain wall time measure different quantities. Use `cycles build` to compile without launching onto the NPU.

The application suite runs prebuilt images with `prebuilt` and recompiles with `fresh`. The historical `softmax-daie-streaming` source runs in `build` and `fresh` modes. Compare the original LUT preset (`softmax`) with the streaming preset and the separate `softmax-daie` and `softmax-daie-unsafe` presets. Archived Phoenix application CSVs are in `evidence/results/aieml/applications/`; cross-platform application and scalar measurements are in `evidence/results/softmax_entropy.csv`. Verify outputs and match workload size and timing denominator before comparing a fresh run with Figure 6.

For Figure 6 on Phoenix, measure the AIE-ML applications and the scalar
FP32 CPU baseline at the same host and vector size:

~~~bash
WARMUP=5 REPEAT=100 \
  ./runners/aieml.sh applications fresh figure6-aieml review-env
~~~

The application suite runs 1,024 BF16 vectors of length 4,096 per launch.
The CPU baseline is the scalar row from the seeded Porthos runs in the
preceding section: FP32 vectors of length 1,048,576, with 200 SoftMax trials
and 1,000 entropy trials. Confirm host
verification in the application logs. Compute AIE-ML speedup as NPU
elements/second divided by the same-operation scalar CPU elements/second;
compute the LUT comparison as LUT latency divided by DAIE latency for the
same NPU workload. This command measures Phoenix and Porthos only; Figure 6's
other CPU platform rows require the host-specific runs in the preceding
section. The repository regenerates the archived plot, but does not yet
automatically combine these fresh outputs into a new Figure 6 plot.

### VCK5000 hardware images, accuracy and mutual information

Run these commands from `artifact/` on Linux. Python 3.9+ can prepare a project on any machine. Image builds use Vitis 2022.2, GNU Make and the installed `xilinx_vck5000_gen4x8_qdma_2_202220_1` platform. Host builds use a C++17 compiler and XRT development headers and libraries. Source the matching XRT setup script before compiling or running hosts. Hardware runs require a physical VCK5000.

**Rebuild one design.** The catalog covers 26 images across four design families. Each preset selects the graph, movers, linker configuration and compile-time constants. See the [preset and define reference](source/experiments/aie1/vck5000/README.md).

~~~bash
vck=source/experiments/aie1/vck5000
python3 "$vck/build.py" list
python3 "$vck/build.py" prepare 1+32-16-2 review-project
# Inspect or edit review-project, then build when ready.
./review-project/build.sh
# Alternatively, prepare and build in a single command.
python3 "$vck/build.py" build daie-log review-log
~~~

For a fresh Table VIII, build each paper configuration in its own directory:

~~~bash
for preset in bram uram uram_v2 scalar_1plus1 1+1 1+8 1+16 \
  1+32-8-4 1+32-16-2; do
  python3 "$vck/build.py" build "$preset" "table-viii-$preset"
done
~~~

Use the relative image paths from `build.py list` to stage the resulting
xclbins in a new runtime directory. Inspect their packaged clocks, memory and
AIE metadata with `vck5000-xclbin.py` as below. For fresh whole-design
utilization, read each build's
`impl_1_full_util_routed.rpt`; the script's `vivado-utilization.csv` only
joins reports archived for matching image hashes and does not parse a new
build's report.

**Use the prebuilt images.** From `artifact/`, fetch the image branch once and extract into a new directory. This reads the blobs from Git without switching branches.

~~~bash
git fetch origin refs/heads/ae/vck5000-images
rev=4c5ab9118296224549087ec999d4644ce59d3448
images="$PWD/vck5000-runtime"
mkdir "$images"
set -o pipefail
for bundle in accuracy-daie accuracy-scalar hephaestus hybrid; do
  git show "${rev}:artifact/evidence/vck5000-images/$bundle.tar.gz" | tar xzf - -C "$images" || exit 1
done
git show "${rev}:artifact/evidence/vck5000-images/SHA256SUMS" > "$images/SHA256SUMS"
(cd "$images" && sha256sum -c SHA256SUMS)
~~~

**Inspect clocks, memory, and utilization (Table VIII).** With Python 3 and
`xclbinutil` from XRT on PATH, use the same extracted images. The inspection
runs on Linux without a VCK5000 card.

~~~bash
python3 runners/vck5000-xclbin.py "$images" xclbin-review
~~~

The command inspects all 26 images. To inspect only one preset, append
`--variant '1+8'` or another preset name. Open `images.csv` for image hashes,
clocks and AIE compute-tile counts, `memory-banks.csv` for addressable memory
and `compute-unit-resources.csv` for routed resources embedded in
`SYSTEM_METADATA`. Each preset directory contains the original
`xclbinutil --info` output and extracted sections. For whole-design counts
and utilization percentages, including BRAM and URAM, use
`vivado-utilization.csv`. Its rows come from archived full routed reports
associated with the image by SHA-256. See the
[Table VIII evidence notes](evidence/vck5000-utilization/README.md) for the
paper labels, clock discrepancies and scope of the recovered reports.
Runtime board power requires a separate measurement.

**FP32 accuracy (Tables III–V).** Compile the three bundled XRT hosts into the extracted runtime. The first example tests one chunk of scalar log2. The smoke runner tests one chunk of each of the eight DAIE/vendor images. The original four-image host opens device 0. The updated DAIE and scalar hosts honor `DEVICE_ID`.

~~~bash
bash source/experiments/aie1/vck5000/install-accuracy-hosts.sh "$images"
FUNCTIONS=log2 DEVICE_ID=0 TOTAL_COUNT=1048576 OUT_DIR="$PWD/scalar-log2-smoke" \
  bash "$images/scalar_accuracy_sweeps/run_accuracy_sweeps.sh"
DEVICE_ID=0 ./runners/aie1-accuracy.sh smoke "$images" accuracy-smoke
~~~

For exhaustive DAIE/vendor results use `full` in place of `smoke` with a new output directory. For exhaustive scalar results omit `TOTAL_COUNT` and `FUNCTIONS` and use a new `OUT_DIR`. The drivers write CSVs and logs. To exercise a newly built image, stage it under the relative archive path printed by `build.py list` in a separate runtime directory and install the same hosts there.

For a fresh Figure 4 AIE curve, run the exhaustive accuracy sweep and stage
the log2 CSV beside the fresh CPU area CSV:

~~~bash
DEVICE_ID=0 ./runners/aie1-accuracy.sh full "$images" accuracy-full
mkdir -p figure4-x86/accuracy_aie
cp accuracy-full/hw_accuracy_bundle/logtest_log2_hw.csv \
  figure4-x86/accuracy_aie/
python3 figure4-x86/plot_log2_error_by_input_area.py
~~~

**Mutual information.** This example runs the 1+8 image on sparse and dense 512² inputs, with five warmups and 100 total repetitions per input mode. See `summary.csv` for hardware and CPU MI, timings and run status. Inspect failed rows before interpreting aggregate results.

~~~bash
./runners/vck5000.sh --images "$images" --device 0 --variant 1+8 --sizes 512 --output mi-1plus8
~~~

Repeat `--variant` to compare designs. The PL-only labels are `HEPHAESTUS-bram`, `HEPHAESTUS-uram` and `HEPHAESTUS-uram_v2`. Omitting the selector runs the seven archived hybrid configurations and these three baselines. The two scalar 1+1 ablations can be selected individually with `--variant scalar_1plus1` and `--variant scalar-libm`. Omitting `--sizes` runs all four paper sizes. This host measures MI and latency. Figure 8 energy also requires board power.

For the full MI matrix including the two separately selected scalar ablations, use new directories:

~~~bash
./runners/vck5000.sh --images "$images" --device 0 --output mi-matrix
./runners/vck5000.sh --images "$images" --device 0 \
  --variant scalar_1plus1 --variant scalar-libm --output mi-scalar
~~~

Replay the paper-version-13 Figure 8 plots from archived legacy measurements
and the current scalar measurement:

~~~sh
python3 evidence/results/plot_legacy_new_scalar.py
~~~

This writes latency/estimated-energy CSV, PDF, SVG and PNG files under
`evidence/results/plots/`. The plotter intentionally uses legacy measurements
for non-scalar designs and the current `CURRENT.json` measurement for the
scalar design; it is not a plot of the full fresh matrix above. The paper's
energy is estimated as average power times end-to-end latency. The v13 plot
uses 38 W for HEPHAESTUS BRAM (not 36 W); the other power assumptions are
listed in Table VIII and encoded in the plotter.

To measure Figure 8 energy afresh, collect board power while each
configuration runs using `xbutil` telemetry on the board host. The bundled
runner's default is 100 total repetitions with the first five excluded from
the summary. For each sampling point during the run, record a timestamp and
the electrical report:

~~~sh
date -Is
xbutil examine --report electrical
~~~

Repeat throughout each run, calculate the mean power for each configuration,
and multiply
that mean by the runner's end-to-end latency; propagate latency variation
when reporting error bars. The xclbin metadata and `vck5000.sh` runner do not
capture runtime power, and the repository has no automated `xbutil` sampler
or fresh-matrix Figure 8 plotter. Do not label the Table VIII fixed-power
estimate as a fresh runtime-power measurement.

## Final reproduction checks

Before comparing with a paper table or figure:

1. Record the repository revision, paper revision, host/accelerator model,
   operating system, compiler/runtime versions and any selected preset.
2. Keep the command, complete console log, raw CSVs/traces and generated
   summaries in the same new output directory. Do not overwrite archived
   evidence.
3. Check every runner's success/verification status and confirm the requested
   number of samples, input domain, seed, workload size and warmup exclusion.
4. Compare matching metrics only: ULP summaries with the same input filter,
   cycles with cycles, per-vector throughput with the same vector length, and
   end-to-end latency with the same transfer scope.
5. Treat static material (Tables I–II and Figures 1, 2 and 7) as a source
   verification task: compare formulas and implementation references with
   `source/`, platform identities with `evidence/results/platforms/`, and
   Figure 7's PL/AIE dataflow with the VCK5000 project presets. No runner
   regenerates these tables or diagrams.
