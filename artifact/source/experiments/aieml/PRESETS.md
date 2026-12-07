# Phoenix AIE-ML reviewer presets

Work from the artifact directory (DAIE-AIEML in the standalone evaluator).
For fresh and prebuilt measurements reserve a Phoenix Ryzen AI NPU1, device 0.
Set up the offline Python 3.12 and LLVM-AIE environment once.

~~~bash
./runners/aieml.sh setup review-env
~~~

| Paper target | Preset | Selector and output |
| --- | --- | --- |
| Table VII BF16 accuracy and dependent timing | primitives | Use TEST=exhaustive or TEST=chained. Select `prebuilt` for the original image or `fresh-paper` to rebuild the paper polynomials. |
| Table VII hardware cycles | cycles | Archived summaries or fresh traces for seven primitives and the vendor reciprocal and LUT. |
| Figure 5, natural exponential | exp-sweep | ELEMENTS is shared by the kernel, graph and host. Select 16, 32, 64, 128, 256, 512, 1024 or 2048 as the last argument. Omit it for the full sweep. |
| Figure 6, SoftMax | softmax, softmax-daie, softmax-daie-unsafe | LUT, DAIE safe, DAIE unsafe. The DAIE selector applies to both exponential and reciprocal. |
| Figure 6, historical DAIE streaming SoftMax | softmax-daie-streaming | Source build and fresh run. |
| Figure 6, Shannon entropy | entropy-daie, entropy-daie-unsafe | DAIE safe or unsafe logarithm. Both preserve the zero-probability treatment. |

**Figure 5 at 128 BF16 elements.** Choose one command. Each creates a new output directory.

~~~bash
./runners/aieml.sh exp-sweep archived exp-sweep-reference 128
./runners/aieml.sh exp-sweep prebuilt exp-sweep-board review-env 128
./runners/aieml.sh exp-sweep build exp-sweep-build review-env 128
./runners/aieml.sh exp-sweep fresh exp-sweep-rebuild-run review-env 128
~~~

Archived replay checks its three CSV rows against frozen evidence and needs only Python and Matplotlib. Prebuilt runs the original archived host, instruction stream and xclbin for the selected length. It traces ten repetitions each of the control, safe, LUT and unsafe kernels, retaining 48 samples per repetition. Compare exp-sweep-board/exp-sweep/summary.csv with exp-sweep-reference/summary.csv. The 128-element archived adjusted medians are 599.5, 459 and 391.5 cycles for safe, LUT and unsafe respectively. Build compiles the device binary, instructions and host. Fresh also launches the host, summarizes traces and writes summary.csv at the output root.

**Primitive accuracy and application timing.**

~~~bash
./runners/aieml.sh primitives prebuilt primitive-check review-env
REPEAT=100 WARMUP=5 ./runners/aieml.sh softmax-daie-unsafe prebuilt softmax-check review-env
./runners/aieml.sh entropy-daie build entropy-build review-env
~~~

Use build or fresh for individual workloads or the applications suite. Prebuilt mode is available for primitives, Figure 5, original LUT SoftMax, and both DAIE SoftMax and entropy variants. Cycles also supports archived summaries. For the application presets, REPEAT sets measured host iterations (default 1) and WARMUP sets discarded iterations (default 0). Check the host verification and Avg NPU time in measurements.log. Application source builds set DAIE_UNSAFE=0 or 1 on the device compiler in an isolated work directory. The unsafe presets select the library's unsafe functions in the bundled application source.

For Table VII accuracy, use `TEST=exhaustive WARMUP=0 REPEAT=1` with `primitives prebuilt`. On Porthos the original primitive image reproduced all 16 rows, including the 3 ULP maximum for checked reciprocal. `normal_ulp.csv` applies the normal-input and normal-rounded-reference filter. With `primitives fresh-paper`, GNU Patch restores the archived degree-six base-e and base-10 polynomials for the rebuild. `primitives fresh` builds the current degree-two polynomials for those bases. See the [Porthos comparison](../../../evidence/results/aieml/porthos-2026-12-07/README.md) for values and timing results.

**Prebuilt provenance.** `phoenix-runtime.tar.gz` contains 14 Phoenix host/image/instruction sets with per-file SHA-256 checksums. The eight length presets come from `I-Voted/ivoted/primitive_cc_aie2_exp_sweep` on Porthos and include their matching trace-decoding MLIR. The primitive preset uses the original Table VII host, image and instructions from `I-Voted/ivoted`. The LUT and checked application presets come from the December 2 evaluator builds. The two unchecked application presets were compiled from the bundled sources with `DAIE_UNSAFE=1`. The runner verifies the archive before launching any host.
