# DAIE artifact evaluation inventory

Use a GitHub account with read access to NECST/DAIE for the source, VCK5000 images, and Phoenix wheelhouse.

The commands below cover the CPU tables, AIE-1 accuracy and cycles, Phoenix primitives and applications, and VCK5000 mutual information. The CPU table runner uses the November 26 revision (`DAIE_HPCA (11).pdf`). The Phoenix comparison uses the December 3 revision (`DAIE_HPCA (13).pdf`).

```sh
git clone --branch main https://github.com/NECST/DAIE.git
cd DAIE/artifact
```

| Paper result | Experiment and required output |
| --- | --- |
| Table I, Table II, Figures 1, 2, 7 | Document function definitions, platform configuration and design diagrams. Record device, compiler and build options for each measured platform. |
| Figure 3 | Fit logarithm, exponential and reciprocal polynomials under all four objectives. Plot worst-case ULP by degree with the FP32 and BF16 thresholds. Start with source/Polynomials. |
| Tables III–V | Sweep FP32 inputs for log/log2/log10, exp/exp2/exp10 and reciprocal. Report mean/max ULP for each printed implementation, plus ns/vector on AVX-512 and NEON. Reproduce first-generation AIE accuracy separately. Existing CPU commands are in README.md. Resolve the archived Apple M5 versus captioned Neoverse N1 before attributing Arm timings. |
| Figure 4 | Group positive FP32 log2 inputs by exponent, average across mantissas and regenerate each plotted error curve. Use the per-input-area evidence. |
| Table VI | On first-generation AIE, sample 256 FP32 inputs per primitive. Record minimum and maximum cycles for DAIE safe/unsafe and scalar, normalizing eight-lane DAIE calls per element. |
| Table VII | On AIE-ML, sweep all 65,536 BF16 encodings against the scalar libm reference and apply the paper’s normal-input/normal-output mask for the reported error. Collect mean/max ULP, dependent 32-lane vector latency in µs, sampled cycles/vector and cycles/element. Cover all seven functions in safe and unsafe modes plus aie::inv and getExpBf16 (16 rows). |
| Figure 5 and accompanying footprint claim | Sweep natural exponential over BF16 lengths 16–2048 for safe, unsafe and LUT. Retain raw and adjusted cycles and the adjustment method for both panels. Capture linked code and static data sizes for each binary. |
| Figure 6 | Measure SoftMax and Shannon entropy on each plotted CPU configuration and the Ryzen/AIE-ML system. Preserve absolute times and the matching scalar libm denominator. Include AIE-ML safe and unsafe for both kernels and the LUT baseline for SoftMax. |
| Table VIII, Figure 8 | Inspect the prebuilt images and the matched Vivado reports for clocks, AIE tiles and PL utilization. Sweep the paper’s image sizes from 512² to 4096² for FPGA-only and hybrid designs. Include PCIe transfers in latency and identify the matching power measurement or estimate for energy. |

## Replay Figures 3 and 4

From `artifact/`, install NumPy, pandas, Matplotlib, and lxml in your Python
environment. Run these scripts against the saved notebook results and archived
FP32 per-input-area measurements.

~~~sh
python3 source/Polynomials/plot_loss_comparison_worst_case_ulp_3x1.py
python3 evidence/results/plot_log2_error_by_input_area.py
~~~

Figure 3 is written to `source/Polynomials/loss_comparison_worst_case_ulp_3x1.pdf`.
For fresh fits, rerun `log_fit.ipynb`, `exp_fit.ipynb`, and `inv.ipynb`
in that directory and save their outputs before plotting. Figure 4 is written
to `evidence/results/error_by_input_area_log2.pdf` and a matching PNG.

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
# Replay one Figure 5 point locally.
./runners/aieml.sh exp-sweep archived exp-sweep-reference 128

# Run the original host and prebuilt image on an available Phoenix NPU.
./runners/aieml.sh exp-sweep prebuilt exp-sweep-board review-env 128

# Build a selected image and host without launching the workload.
./runners/aieml.sh exp-sweep build exp-sweep-build review-env 128

# Run the application host and record absolute latency.
REPEAT=100 WARMUP=5 ./runners/aieml.sh softmax-daie-unsafe prebuilt softmax-board review-env
~~~

Compare `exp-sweep-board/exp-sweep/summary.csv` with `exp-sweep-reference/summary.csv`. Omit the length to run all eight sizes. Archived mode needs Python with Matplotlib. If Matplotlib is installed only in the offline environment, run the archived command after `source review-env/bin/activate`. For applications, inspect verification and average NPU latency in `softmax-board/measurements.log`. The preset reference covers the primitive accuracy host, LUT SoftMax and both DAIE variants of SoftMax and entropy. Use `fresh` to compile and then run the selected workload.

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

## First-generation AIE sampled cycles (Table VI)

From artifact/, regenerate Table VI with Python 3 from the recorded simulator outputs, FP32 inputs and compiler listings. Supply a new output directory.

~~~bash
./runners/aie1.sh primitive-cycles archived primitive-cycles-replay
~~~

Open primitive-cycles-replay/LATENCY_RANGES.md for the seven rows. The runner checks the regenerated summary.csv against the original host archive. The 256-input scalar log2 maximum is 3,513 cycles in the archived measurement and 3,512 in the reference PDF. Preserve the measured value when reporting this discrepancy.

For a fresh run, load the Vitis 2022.2.2 AIE compiler and simulator with the VCK5000 QDMA 202220_1 platform installed at the path in latency_ranges.py, then run the following command. The simulator uses three workers. The original project was Hpps24-fpga2aie/Versal/primitive_cc on arch-shared-students. The separate board accuracy projects and FPGA case study require a visible accelerator for hardware execution.

~~~bash
./runners/aie1.sh primitive-cycles fresh primitive-cycles-fresh
~~~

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
