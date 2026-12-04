# Primitive latency on AIE-ML / RyzenAI NPU1

Measured on 2026-10-03 using the native `DAIE/AIEML_bf16` backend and the configured tmux `ironenv` environment. These are **hardware trace cycle deltas per 32 BF16 elements**, not simulator counts or host wall-clock timings.

| Primitive | Checked DAIE raw / adjusted | Checked cc/el | Unchecked DAIE raw / adjusted | Unchecked cc/el | BF16 API/LUT raw / adjusted | API/LUT cc/el | Scalar FP32 raw / adjusted | Scalar cc/el |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reciprocal | 75 / 74 | 2.313 | 52 / 51 | 1.594 | 62 / 61 | 1.906 | 10458 / 10457 | 326.781 |
| log2 | 93 / 92 | 2.875 | 67 / 66 | 2.063 | unavailable | unavailable | unavailable | unavailable |
| Natural exponential, e^x | 122 / 121 | 3.781 | 84 / 83 | 2.594 | 66 / 65 | 2.031 | unavailable | unavailable |

**cc/el = baseline-adjusted cycles / 32 elements**, rounded to three decimal places. This normalizes invocation latency; it is not a measured sustained-throughput rate.

Scalar FP32 baseline added 2026-10-04: 32 scalar `1.0f/x` evaluations using compiler-runtime `__divsf3`, with FP32 input conversion before and FP32 output copying after the events. Timings include scalar loop, scratch-memory and runtime call costs; this is not the same precision or memory behavior as vector BF16. All 640 scalar reciprocal intervals have the same cycle count. `<math.h>` logarithm/exponential calls and scaled fallbacks were explicitly compiled and linked, but target implementations are missing; no timing is invented for those paths. See [scalar measurements and failed-fallback evidence](../primitive_cc_aie2_scalar/RESULTS.md).

Separately measured on 2026-10-04: **one 16-element LUT call takes 48 raw / 47 adjusted cycles (2.9375 cc/el)**, constant across 640 invocations. The table's two-call result is 65 adjusted cycles for 32 elements, not twice 47: isolated call latencies are not additive here. See [single-call evidence](../primitive_cc_aie2_lut16/RESULTS.md).

Empty baseline: **1 cycle**, independently reproduced for all three operation selectors. Every variant has 640 measured invocations: ten independently created XRT contexts, each supplying 64 vectors to one kernel on one compute tile. Minimum, median and maximum are identical within each variant. The repeated invocations make enough trace data to flush the trace DMA; each measured interval still contains exactly one invocation on 32 independent lanes. The gaps, FIFO transfers and graph control are excluded. This is invocation latency, not sustained throughput.

Evidence: [summary.csv](summary.csv), [cycles.csv](cycles.csv), [numeric_outputs.csv](numeric_outputs.csv), [linked instruction listing](linked_instructions.txt), [object instruction listing](instructions.txt), [toolchain and device](toolchain.txt), [build log](compile.log), [link log](link.log), [source/artifact hashes](manifest.sha256). Raw packets and parsed timestamps are saved as `trace_<op>_<impl>_<repeat>.txt` and `.json`. Examples: [checked reciprocal packets](trace_0_1_0.txt), [checked reciprocal timestamps](trace_0_1_0.json), [checked log2 timestamps](trace_1_1_0.json), [checked exponential timestamps](trace_2_1_0.json), [baseline timestamps](trace_0_0_0.json).

## 1024-element standalone exponential loop

An additional [repeated isolated-call kernel](../primitive_cc_aie2_exp_throughput/RESULTS.md) uses four separately timed exponential calls per invocation, with each input loaded before and output stored after its event interval. It reports 132 cc checked, 62 cc LUT and 83.5 cc unchecked per 32 BF16 elements, closely reproducing the original isolated-call numbers (121/65/83). A concurrent multi-vector prototype caused compiler spill traffic inside the timed window and its counts were discarded. This validates the isolated primitive latency; it does not convert whole-softmax latency into primitive latency.

Memory follow-up: separate polynomial-only builds remove **4 KiB of LUT static data per core**. Including code, the standalone 1024-element graph occupies 5664 code-plus-static-data bytes for LUT, 3344 for checked DAIE, and 1744 for unchecked DAIE. This excludes common buffers and reserved stack; see [memory analysis](../primitive_cc_aie2_exp_memory/RESULTS.md) for linked evidence and scratch-memory caveats.

The follow-up [16–2048-element sweep and plot](../primitive_cc_aie2_exp_sweep/RESULTS.md) measures every power of two with 480 hardware intervals per implementation/size. At 2048 elements: checked DAIE 9197 adjusted median cycles, LUT 7139.5, unchecked DAIE 5734 (2.800 cc/el versus LUT 3.486). All sampled maximum BF16 ULPs are 1. The 16-element DAIE case uses a padded native 32-lane operation.

Measured 2026-10-06, including input loads, output stores and loop overhead on one core: checked DAIE **4611 adjusted median cycles (4.503 cc/el)**; MLIR-AIE LUT **3576.5 (3.493 cc/el)**; unchecked direct DAIE **2884.5 (2.817 cc/el)**. LUT performs 64 calls of 16 lanes; DAIE performs 32 calls of 32 lanes. Each implementation has 480 hardware intervals and maximum BF16 ULP 1 on the repeated handout inputs. Unchecked DAIE is 1.240x faster than LUT here. These block-loop timings cannot be directly compared with isolated primitive timings that exclude memory operations. See [1024-element report](../primitive_cc_aie2_exp1024/RESULTS.md), including worker-stack correction and raw evidence.

## Full softmax: workload and latency alongside cycle counts

**Matched streaming comparison, 2026-10-10:** [common-loop DAIE/LUT experiment](../softmax_streaming_matched_20261010/RESULTS.md) supersedes any interpretation of the earlier speedup as an inherent DAIE advantage. With identical 32-lane accumulation/normalization and shared reciprocal, DAIE and LUT are approximately tied within this batch's timing uncertainty. LUT exponential plus LUT reciprocal averages **6.583 ms**, versus DAIE exponential plus polynomial reciprocal **6.780 ms**, with lower output error on the tested inputs. All 100 launches passed. Earlier baseline-specific timings remain valid.

**2026-10-10 paired-LUT follow-up:** [full-kernel experiment and accuracy](../softmax_paired_lut_20261010/RESULTS.md), 20 rotating-order runs each: original LUT 10.301 ms, paired LUT 7.822 ms, checked DAIE 9.441 ms, streaming DAIE 6.745 ms. Streaming remains fastest, but its speedup falls to **1.160x versus paired LUT**, compared with 1.527x versus original LUT in the same batch. Paired LUT retains original LUT accuracy metrics; streaming DAIE has higher error on this input set. Earlier results below retain their original baseline and date.

Reran the three full softmax binaries on 2026-10-09 (20 fresh-process launches each; all passed): LUT **10171.20 us**, checked DAIE **9364.90 us**, streaming DAIE **6847.25 us**. Streaming is 1.485x faster than LUT. The end-to-end ranking reproduces the earlier batch, while wall times vary by a few percent; it is a different measurement from isolated primitive cc. See [rerun details and CSV evidence](softmax_rerun_20261009.md).

Freshly rebuilt device binaries on the same machine, 20 runs per implementation:

| Softmax implementation | Mean launch time | Min–max | Speedup over LUT | BF16 elements per loop iteration |
|---|---:|---:|---:|---:|
| LUT | 9945.65 us | 9781–10723 us | 1.00x | 16 |
| Checked DAIE | 9171.30 us | 9078–9239 us | 1.08x | 32 |
| Unchecked streaming DAIE | 6551.45 us | 6457–6626 us | 1.52x | 32 |

All runs passed the existing verification. Each timed launch processes **4,194,304 BF16 elements**, arranged as **1024 independent 4096-element softmax vectors**, across two AIE cores (512 vectors per core). Each 4096-element kernel invocation performs an exponential/sum pass followed by a normalization pass. LUT executes 256 iterations per pass; DAIE executes 128. Neither version processes fewer total elements.

These softmax numbers are **host elapsed microseconds around XRT launch/wait**, including dispatch and device data movement, but excluding subsequent output synchronization and verification. They are not hardware cycle counts. One launch, seed 42, no warmup, sequential batches rather than interleaved runs. Existing verification passed, but does not establish exhaustive accuracy.

### Why the softmax and isolated exponential rankings differ

The primitive table above measures **one isolated invocation on 32 BF16 elements**, on one core, excluding FIFO/graph overhead. Its LUT result includes **two 16-lane calls**, so the 83-cycle unchecked DAIE versus 65-cycle LUT comparison already matches element counts. Dividing those latencies by 32 gives 2.594 and 2.031 cycles per element respectively, but these are normalized invocation costs, not measured streaming throughput.

The softmax exponential is a different computation: DAIE uses **degree-2 exp2(x * BF16(log2(e)))**, not the split-constant direct natural-exponential core used for the primitive cycle counts. The streaming variant also uses unchecked polynomial reciprocal and preconstructed constants. The checked variant uses checked library entry points. Combined with 32-lane versus 16-lane loops and whole-kernel scheduling, this means isolated direct-exp latency cannot predict softmax throughput. The measured full unchecked DAIE kernel is **1.52x faster (34.1% less elapsed time)**; these runs do not isolate how much each implementation difference contributes.

One existing softmax event0/event1 region encloses a **4096-element** kernel invocation, not a 32-element primitive or the entire 4,194,304-element launch. Hardware tracing was not configured in the softmax graphs used here, so no full-softmax cycle count is claimed or inferred from wall time.

**Follow-up verification, 2026-10-04:** the actual scaled unchecked exp2 arithmetic path measured 75 adjusted cycles per 32 elements, versus 83 for direct unchecked exp and 65 for LUT. A whole-softmax ablation changing only the streaming exponential measured 6522.50 us for scaled exp2 and 7269.50 us for direct exp; rerun LUT measured 9877.30 us (20 launches each, all PASS). Thus the simpler exponential accounts for a measurable benefit, but not the whole ranking: direct-exp streaming softmax is still 1.359x faster than LUT. The individual contributions of width, scheduling and other whole-kernel differences remain unisolated. See [the experimental report](../primitive_cc_aie2_exp_paths/RESULTS.md) for accuracy, traces, instructions and timings.

Evidence and detailed workload description: [softmax report](/home/gbrunetta/softmax_comparison_current/RESULTS.md), [LUT/checked summary](/home/gbrunetta/softmax_comparison_current/summary.csv), [LUT/checked individual runs](/home/gbrunetta/softmax_comparison_current/runs.csv), [unchecked streaming summary](/home/gbrunetta/softmax_streaming_current/summary.csv), [unchecked streaming individual runs](/home/gbrunetta/softmax_streaming_current/runs.csv). Raw run logs are retained alongside these CSV files.

## End-to-end softmax and entropy accuracy

Measured on the NPU on 2026-10-03 using current degree-2 BF16 DAIE sources and the same softmax device binaries as the timing comparison. Entropy was freshly rebuilt. Seeds **42, 43, 44** each process 1024 independent 4096-element tiles (4,194,304 BF16 inputs). These errors include approximation, intermediate rounding, accumulation, reduction and final BF16 output.

| Kernel | Compared outputs | Mean absolute error | Maximum absolute error | Mean relative error | Maximum relative error | Maximum softmax sum discrepancy |
|---|---:|---:|---:|---:|---:|---:|
| LUT softmax | 12,582,912 | 1.50764e-6 | 2.73262e-5 | 0.64349% | 2.27020% | 0.00973516 |
| Checked DAIE softmax | 12,582,912 | 1.49750e-6 | 4.30953e-5 | 0.73162% | 3.63555% | 0.00916187 |
| Unchecked streaming DAIE softmax | 12,582,912 | 3.79114e-6 | 6.00454e-5 | 1.77012% | 4.68557% | 0.02110119 |
| Checked DAIE entropy | 3,072 tile entropies | 0.0721208 bits | 0.0953245 bits | 0.61525% | 0.81355% | not applicable |

Means are weighted over finite compared outputs; maxima cover all three seeds. Every compared output was finite. All 12 launches passed the existing benchmark checks. Streaming softmax's 1.52x timing advantage comes with higher error on this workload: it is not an equal-accuracy speedup.

Softmax inputs are pseudorandom logits in [-4, 4], rounded to BF16 and identical across implementations for each seed. The CPU reference uses these actual BF16 inputs, max-subtracted `std::exp(float)`, a double sum and FP32 normalized output. Relative error is `abs(candidate-reference)/abs(reference)` per element. Sum discrepancy is the maximum absolute difference between device and reference sums for a tile (reference sum approximately 1). This is not exhaustive or an extreme-logit stability test; device kernels do not subtract the maximum before exponentiation.

Entropy is a **standalone kernel**, not a softmax-to-entropy pipeline. Inputs are random histogram counts in [0, 1024], normalized per tile and rounded to BF16. The reference computes `-sum(p*std::log2(p))` on those actual BF16 probabilities, skipping zeros, with double accumulation and final FP32 conversion. Thus input-quantization error relative to the original histogram is excluded. Device output is one BF16 entropy per tile; the host checks every remaining output lane is zero. No alternative entropy implementation was present in these benchmark examples, so no LUT-versus-DAIE entropy comparison is claimed.

An additional `--max-count 0` test covers 1024 one-hot tiles, each including 4095 zero bins. Absolute and relative entropy errors were **zero**, and all output tails were zero. Its FP32 ordered-bit ULP metric reports 1 because +0 and -0 are adjacent representations in that metric.

CSV `mean_ulp` and `max_ulp` measure **FP32 ULP distance after promoting BF16 outputs**, not BF16 ULPs; do not compare them with the primitive ULP table below. Existing PASS checks use softmax `nearly_equal(..., 0.04)` and entropy absolute/relative epsilon 0.08. Softmax PASS does not imply ordinary relative error is everywhere below 4%; the measured errors above are the accuracy evidence. Single-launch timings in the accuracy CSVs do not replace the 20-run timing summary.

Evidence: [aggregate CSV](end_to_end_accuracy/summary.csv), per-seed [LUT](end_to_end_accuracy/softmax.csv), [checked DAIE](end_to_end_accuracy/softmax-daie.csv), [streaming DAIE](end_to_end_accuracy/softmax-daie-streaming.csv), [entropy](end_to_end_accuracy/entropy-daie.csv), [one-hot entropy](end_to_end_accuracy/entropy-one-hot.csv). Raw logs are retained as `end_to_end_accuracy/<implementation>_seed<seed>.log`, plus [one-hot log](end_to_end_accuracy/entropy_one_hot.log) and [entropy rebuild log](end_to_end_accuracy/entropy_rebuild.log). Reproduce using [run.sh](end_to_end_accuracy/run.sh) in the configured tmux environment, then [summarize.py](end_to_end_accuracy/summarize.py). The script appends CSV rows; use a fresh output directory for an independent dataset.

## Functions and precision

Input is the handout's `[0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]`, repeated four times to fill the native 32-lane vector. All values are exactly representable in BF16. Outputs and polynomial coefficients are BF16; polynomial multiply/MAC operations use FP32 `accfloat` accumulators with explicit conversion back to BF16 at intermediate stages. Rounding mode is `floor`, saturation `none`, matching the existing local benchmark.

| Variant | Exact entry point / algorithm | Maximum BF16 ULP on these inputs |
|---|---|---:|
| Checked reciprocal | `inv_aie2_bf16`; normal-input path calls `aie::inv`, with DAIE classification before it | 1 |
| Unchecked reciprocal | `inv_aie2_bf16_unsafe`; degree-2 mantissa polynomial | 2 |
| API reciprocal | `aie::inv(aie::vector<bfloat16,32>)`; bit seed and refinement, BF16 intermediates / FP32 accumulators, internally two 16-lane groups | 1 |
| Checked log2 | `log2_aie2_bf16`; checks followed by native core | 1 |
| Unchecked log2 | `log2_aie2_bf16_unsafe`; degree-2 polynomial times `(m-1)`, hence degree-3 effective mantissa approximation | 1 |
| Checked exponential | `exp_aie2_bf16`; checks followed by `exp_e_finite_core` | 1 |
| Unchecked exponential | `exp_aie2_bf16_unsafe`; direct base-e `exp_e_finite_core`, degree 2 | 1 |
| LUT exponential | two `getExpBf16(v16bfloat16)` calls and `to_v16bfloat16`; BF16 integer/fraction LUT entries multiplied in FP32 accumulation, then BF16 output | 1 |

The LUT converts its BF16 input to fixed point with eight fractional bits for indexing. These are native BF16 interfaces with FP32 accumulation, not scalar FP32 `expf`/`logf` followed by output conversion. The methods have different intermediate quantization and rounding sequences; equal input/output types do not imply identical arithmetic or accuracy. The ULP reference is host FP32 `1/x`, `std::log2`, or `std::exp`, rounded to BF16 with round-to-nearest-even. The unchecked reciprocal has a 2-ULP error, for example at x=0.125 (7.9375 versus 8), so its lower latency does not establish equal accuracy.

The installed target `libm.a` exports only `fabs`, `fabsf`, and `fabsl`, and the existing benchmark's default log2 implementation returns its input. Neither provides a usable scalar/API log2 reference. No log2 reference timing is reported. For these inputs, checked reciprocal and the API reference return identical BF16 values; the checked DAIE reciprocal timing measures the API implementation plus DAIE checks, not the degree-2 polynomial core.

## Measurement adaptation and instruction verification

The first-generation handout uses `get_cycles()` and `chess_separator_scheduler()`. This Peano installation declares `get_cycles()` without implementing it (link error), and the Chess scheduling macros expand to nothing. Attempts to read the core timer at `0x340f8` and memory-module timer at `0x140f8` using `read_tm` caused `qds_device::wait() unexpected command state`; removing those reads made the same graph run successfully. No numbers from these failed probes are used.

The successful implementation uses `__builtin_aiev2_sched_barrier()` around `event0()` and `event1()`. Hardware trace gives their timestamps in tile clock cycles, and `summarize.py` pairs the first 64 complete start/stop events in each launch and subtracts the independently measured empty baseline. It rejects missing pairs. Trace decoding uses the repository's `programming_examples/utils/parse_trace.py`, with `--colshift 1`. Every launch creates a fresh hardware context because subsequent launches in the same context produced empty trace buffers after stopping tracing. The host briefly waits after completion for trace writes before synchronizing the trace buffer; this wait is outside every measured interval.

One kernel and one compute tile are used. The first-generation window/stream interface is replaced with ObjectFIFO buffers, and lane count changes from eight FP32 elements to 32 BF16 elements. Dispatch and input loads precede `event0`; output stores follow `event1`. Each variant is a compile-time specialization, with its primitive inlined between the same barriers and identical `-O2` settings.

The linked instruction listing confirms the boundaries in [instruction_evidence.md](instruction_evidence.md), regenerated by [instruction_evidence.py](instruction_evidence.py). It checks both external vector loads before the start event, output stores after the stop event, and absence of spills on the normal path.

Input loads have sufficient intervening bundles to complete before the start event; vector computation and BF16 output conversions are present before the stop event. No input-buffer loads or output-buffer stores occur between the events. Scalar immediate constants, some coefficient setup and LUT base addresses are hoisted before the start event by the compiler; their setup cost is excluded. Vector coefficient broadcasts and LUT fetches remaining between the events are included.

No register spills occur on the measured positive-normal paths or in the unchecked/API variants. Checked reciprocal and exponential contain stack spills in their exceptional branches; those branches are not taken for this input. Their function prologue/epilogue saves are outside the events. Do not count every instruction between the event addresses as executed: these functions include alternate branches.

## Environment and reproduction

Device: XRT reports `RyzenAI-npu1`, PCI `0000:c5:00.1`; graph device `NPU1Col1` / `npu1_1col`, logical compute tile `(0,2)`. This is the local Ryzen AI AIE-ML target, not the VCK5000 AIE1 platform or a Versal XSA. XRT 2.19.0, NPU firmware 1.5.2.380. Compiler: Peano clang 22.0.0, llvm-aie revision `81c3c66fa078d4195fb397756f658d53eb43b114`.

Kernel flags: `-O2 -std=c++20 --target=aie2-none-unknown-elf -Wno-parentheses -Wno-attributes -Wno-macro-redefined -DNDEBUG`, with the installed `mlir_aie/include` headers. Graph/link flags: `--aie-generate-xclbin --no-compile-host --no-xchesscc --no-xbridge --aie-generate-npu-insts`. See [run.sh](run.sh) for exact commands. The existing benchmark's `toolchain_compat` target provides the runtime-path symlinks required by the installed compiler.

The exact DAIE source hash is recorded in [toolchain.txt](toolchain.txt) and [manifest.sha256](manifest.sha256). The local DAIE working tree already had changes; this measurement uses that working-tree source, not an assumed upstream revision. Relevant source snapshots are archived in [source_snapshot](source_snapshot/).

## Degree-2 correction and broader audit

The original run measured the existing degree-6 natural exponential in the BF16 backend. Its sources, binary and results are preserved in [primitive_cc_aie2_degree6](../primitive_cc_aie2_degree6/RESULTS.md). Replacing the polynomial with a degree-2 fit, while retaining split-constant range reduction, reduced unchecked latency from 116 to 83 adjusted cycles and checked latency from 154 to 121. The LUT remains faster at 65 cycles; range reduction and exponent reconstruction still contribute to DAIE latency.

The same degree mismatch was corrected in AIE-ML BF16 `exp10_finite_core` and NEON BF16 `exp_core_e_f32`. Coefficients are transformed from the existing degree-2 exp2 fit: `c_i(base) = c_i(2) * log2(base)^i`. Higher coefficients were removed, rather than truncating the old degree-6 fit. Reciprocal and log2 BF16 polynomial cores already use degree 2. The BF16 ablation backend and ML helpers already route exponential computations through their configured exp2 core. AVX512 BF16 remains a placeholder.

A further audit found that the three FP32 backends honored `DAIE_EXP2_POLY_GRADE` for exp2 but hardcoded degree 6 in checked exp/exp10. They now use the selected exp2 polynomial on the scaled reduced variable for non-default degrees. The default degree-6 direct fits and range reduction are retained. Native AVX512 execution verified every supported degree 2–10, and sampled default-degree output bits are identical before/after. NEON FP32 is cross-compiled for AArch64 at every supported degree; its default-degree compiled object bytes are identical before/after. NEON BF16 passed native AArch64 syntax checking. NEON code could not be executed on this x86 machine. AIE1 FP32 compilation could not be checked here because Peano lacks `aiev1intrin.h`. See [verification log](fp32_verification/verification.log), [verify_fp32.sh](verify_fp32.sh) and [fp32_verification](fp32_verification/).

Both degree-6 and degree-2 AIE-ML versions were rebuilt and tested on all 65,536 BF16 input encodings with the existing math3 harness. For checked natural exponential and exp10, maximum finite BF16 ULP remains 2 and threshold-failure count remains zero, including special-value checks. Mean ULP changes from 0.0818063 to 0.0893493 for exp and from 0.0777177 to 0.0892583 for exp10. The whole harness exits 1 because other operations have existing failures (including checked exp2); these are retained in the logs, not reported as a passing whole-suite test. The unchecked exponential is only intended for its ordinary finite domain, so its all-encoding errors must not be interpreted as a checked-function accuracy bound. Before/after evidence: [degree-6 accuracy](accuracy_degree6/results.csv), [degree-2 accuracy](accuracy_degree2/results.csv), [degree-2 per-input outputs](accuracy_degree2/errors.csv), and [accuracy.sh](accuracy.sh).

From the configured tmux shell:

```sh
bash /home/gbrunetta/I-Voted/ivoted/primitive_cc_aie2/run.sh
```

To decode the existing traces and regenerate CSV summaries without hardware execution:

```sh
python3 /home/gbrunetta/I-Voted/ivoted/primitive_cc_aie2/summarize.py
```

No cycle-accurate simulator is installed in the inspected environment, so simulator measurements are not supplied. These hardware trace counts must remain separately labeled from the handout's AIE1 simulator results. In particular, AIE1 uses FP32 and eight lanes, whereas these results use BF16 and 32 lanes; direct cross-generation speedup ratios would conflate precision, width, algorithms and toolchains. The test covers only the supplied positive normal vector, not exceptional-value latency, a full-domain accuracy bound, or sustained throughput.

Method references: [AMD tile cycle-counter definition](https://download.amd.com/docnav/aiengine/xilinx2026_1/aiengine_ml_intrinsics/intrinsics/group__intr__counter.html), [MLIR-AIE event trace cycle measurements](https://xilinx.github.io/mlir-aie/dev/programming_guide/section-4/section-4c/). The actual evidence for this run is the local raw trace, numeric outputs and final linked listing above.
