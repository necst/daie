# Numerical changelist — DAIE_HPCA (9).pdf

Audited file: `/Users/giacomobrunetta/Downloads/DAIE_HPCA (9).pdf`.
Audit date: 2026-10-10. Page numbers refer to the PDF's printed pages.

This audit preserves the old accelerator experiments, as requested for the rebuttal. Only the scalar baseline is replaced. It does not substitute the new sparse/dense matrix for the old accelerator measurements. Historical input modes are unspecified; sparse scalar is the working choice, not a proven match. The dense alternative is provided separately below.

## 1. Required edits to system-level claims

| Location | Current claim | Change |
|---|---|---|
| p. 11, §VII-B | Scalar/API implementation is “up to 4.5× slower than DAIE” | With the **new sparse scalar** and old DAIE bars, 1+1 alone achieves **2.01× geometric-mean speedup**, range **1.15–3.62×**. Across all five DAIE versions and four sizes, the largest ratio is **6.38×**, for 1+16 at 512². Specify whether the comparison is 1+1 or all DAIE designs. |
| p. 11, §VII-B | API version is slower than original HEPHAESTUS | After replacing scalar, this is not true at every size. The sparse scalar is slower at 512², 1024², and 2048², but its **11.608 ms** at 4096² is faster than both old HEPHAESTUS means (**11.996 ms URAM**, **12.411 ms BRAM**). Change to “slower at the three smaller resolutions.” |
| p. 11, §VII-B | 1+1 average speedup **0.96×** and energy reduction **1.64×** | These are arithmetic means of per-size ratios (0.960073× and 1.645839×). To use geometric means consistently, change to **0.91× speedup** and **1.56× energy ratio**. The arithmetic energy ratio rounds to **1.65×**, not 1.64×. |
| p. 11, §VII-B | 1+16 highest average speedup **1.15×** | **Keep 1.15×**, explicitly call it a geometric mean over the four image sizes versus HEPHAESTUS-U-25. The arithmetic mean would be **1.16×**. |
| p. 11, §VII-B | Best average energy reduction **1.91×** for 1+8, followed by **1.89×** for 1+16 | With geometric means: **1.90×** and **1.88×**, respectively. With arithmetic means of ratios: **1.92×** and **1.90×**. Current values do not round correctly from either consistently applied definition. |
| pp. 1–2, Abstract/Introduction | **1.15×** speedup and **47.1%** lower energy | For the same 1+16 design: geometric-mean speedup **1.148457×**, energy ratio **1.879293×**, equivalent energy saving **46.8%**. Replace **47.1% → 46.8%** and define the aggregation. If highlighting the best energy design (1+8), use **1.90× / 47.3%** and explicitly name that different design. |
| p. 11, Conclusion | **1.15×** latency and **1.89×** energy reduction | Use “**1.15× geometric-mean end-to-end speedup and 1.88× energy-efficiency improvement for 1+16**.” A speedup is a baseline/candidate ratio, not a multiplicative reduction in latency. |
| p. 11, §VII-B and Insight | Peak speedup **1.33×** at 2048² | For the pooled legacy data used in the bar plot: **1.320936× → 1.32×**, achieved by 1+32-8-4 against URAM. |
| p. 11, §VII-B and Insight | Peak energy reduction **2.17×** at 2048² | **2.163380× → 2.16×**, achieved by 1+8 against URAM. |
| p. 11, §VII-B | At 4096²: latency **1.26×**, energy **2.09×** | **Keep**: exact ratios **1.260584×** and **2.093661×**. |

All ratios above use unrounded means. A ratio of 1.90× corresponds to approximately 47.4% less energy, not 90% less energy. The report's 47.3% uses the unrounded 1.899286× ratio. “Equivalent saving from the geometric mean” is different from the arithmetic mean of per-size percentage savings; for 1+16 the latter is **46.3%**, not 46.8%.

### Recommended consistent summary table (old accelerators vs old URAM)

The four image sizes are weighted equally. Power follows Table VII.

| DAIE build | Geomean latency speedup | Geomean energy ratio | Equivalent energy saving |
|---|---:|---:|---:|
| 1+1 / (1,1) | 0.909376× | 1.558930× | 35.9% |
| 1+8 / (4,2) | 1.107917× | 1.899286× | 47.3% |
| 1+16 / (8,2) | 1.148457× | 1.879293× | 46.8% |
| 1+32-8-4 / (8,4) | 1.144809× | 1.791875× | 44.2% |
| 1+32-16-2 / (16,2) | 1.140717× | 1.785471× | 44.0% |

Suggested Abstract/Introduction replacement:

> Relative to HEPHAESTUS-U-25, AIE-EPE(8,2) achieves a 1.15× geometric-mean end-to-end speedup across four image sizes, corresponding to a 1.88× energy-efficiency improvement (46.8% lower estimated energy).

Suggested scalar replacement for §VII-B:

> Replacing scalar logarithms with DAIE in the 1+1 design gives a 2.01× geometric-mean end-to-end speedup across the four image sizes, with per-size speedups of 1.15–3.62×. Across all evaluated DAIE array configurations, the largest speedup over the scalar baseline is 6.38×.

This scalar sentence combines new sparse scalar measurements with historical accelerator inputs whose mode was not recorded. Disclose that limitation; do not describe the comparison as a controlled, matched-input experiment. If a strict matched-input claim is needed, use new sparse scalar **and new sparse DAIE** instead: that is a different dataset and conflicts with the requested “replace scalar only” figure.

### New scalar choice affects the claim

| Image | Old DAIE 1+1 (ms) | New sparse scalar (ms) | Speedup | New dense scalar (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| 512² | 0.533089 | 1.929480 | 3.619435× | 3.798109 | 7.124724× |
| 1024² | 0.945336 | 2.556166 | 2.703976× | 4.080852 | 4.316827× |
| 2048² | 2.504101 | 3.641841 | 1.454351× | 5.781227 | 2.308704× |
| 4096² | 10.051665 | 11.608069 | 1.154840× | 13.336181 | 1.326763× |
| Geomean | | | **2.013533×** | | **3.115470×** |

Do not silently swap sparse and dense scalar results. The dense scalar vs historical DAIE comparison is not a matched dense-input experiment.

## 2. Figure 7, power, frequency, and methodology

1. **Correct power in the figure generator.** Table VII lists **BRAM 38 W** and **scalar/API 21 W**; the archived notebook uses **36 W for both**. The PDF's BRAM energy bars (10.2, 30.6, 113, 447 mJ) reproduce the 36 W calculation. If Table VII is authoritative, multiply those bars by **38/36 = 1.05556**. Correct BRAM energies are approximately **10.8, 32.3, 119.3, 471.6 mJ**. Compute new scalar energy with **21 W**, giving **40.5, 53.7, 76.5, 243.8 mJ** for the sparse baseline. Scalar power is **21 W**, confirmed by the user; the old 36 W plotting constant was incorrect.
2. **The plots generated immediately before this audit also inherited the notebook's 36 W mapping for BRAM and scalar.** Scalar energy bars and CSVs have now been regenerated using **21 W** in both legacy-with-new-scalar and current sparse/dense plots. The BRAM power discrepancy remains separate and unchanged in the plots. The archive is untouched.
3. **Remove HEPHAESTUS-U-32 / URAM v2** from Figure 7 and Table VII's evaluated-performance set, following the previous decision to exclude its incorrect output. The current valid registry excludes it for an MI error of approximately +7 bits. Do not use its timing as a valid computational baseline. If its hardware-resource row is retained for an isolated hardware comparison, label it as an excluded, incorrect implementation.
4. **Fix Figure 7 caption:** the present figure contains three FPGA-only variants, although the caption says “two HEPHAESTUS baselines.” Removing URAM v2 makes “two” correct.
5. **p. 10 frequency range:** 316–326 MHz vs URAM's 218 MHz gives **44.954–49.541%**, so **45.0–49.5% is correct**. It is the range across builds, not the range “for the best build.” Relative to BRAM's 215 MHz the range is **47.0–51.6%**. Name URAM as the baseline. Conclusion's “+45.0–49%” should be **+45.0–49.5%** for consistency.
6. **p. 10 power reduction:** 36 → 21–23 W gives **36.1–41.7% lower power**. “−41.7%” applies only to 21 W builds. The Insight's rounded **36–42%** range is correct. The extra 2 W from 21 to 23 W is correct. Frequency and power improvements also appear in the scalar-offloaded build; attribute them to offloading/co-design, rather than exclusively to DAIE.
7. **p. 10 repetitions statement needs correction.** The notebook pools 95 retained DAIE samples per size; BRAM/URAM pool **145** samples per size from 100-, 50-, and 10-repetition files, each discarding repetitions 0–4. Old scalar and URAM v2 pool **50** retained samples per size. New scalar has **95** retained samples. “Each configuration is timed over 100 repetitions” does not describe all plotted legacy data. State the actual pooling rule/counts. Do not call all error bars 95-run estimates.
8. **State the input relationship.** “Two images with uniform random intensities” does not specify whether the pair is independent. Sparse uses identical images; dense uses independent images. Identical images can individually have uniform intensities while producing a sparse joint histogram. Historical pairing is unspecified. Describe the new scalar as fixed-seed sparse, and identify the remaining accelerator data as historical.
9. **p. 10 geometric-mean definition:** add: “Per-size latency is the arithmetic mean after five warm-ups. Speedup is baseline mean latency divided by candidate mean latency. Aggregate speedups and energy ratios are geometric means across the four resolutions.” Estimated energy is fixed configuration power × mean total latency, not independently measured per-image energy.
10. **Do not claim power/resource values were reverified here.** Ratios above check the arithmetic of Table VII. The local manifest contains xclbin hashes, but not Vivado utilization reports or xbutil power measurements. Those original reports are needed to certify the table's measured values and BRAM 16-HPE/16-EPE mapping.

## 3. Primitive tables and performance prose

**All 60 CPU entries in Tables III–V reproduce their source CSVs**, within their displayed precision: mean ULP, maximum ULP, and ns/vector. The values themselves can remain. The source files are `results/x86-stellar-20260728-142643/{accuracy,throughput}.csv` and `results/arm_seven_function_exhaustive_{accuracy,throughput}.csv`.

| Location | Required change / verified result |
|---|---|
| pp. 7, Tables III–V captions | **Replace “Neoverse N1 is used for ARM” with “Apple M5 is used for NEON.”** Every printed NEON latency and accuracy entry matches the M5 CSVs. |
| pp. 6–7, logarithm prose | “Consistently achieves lower average error than Highway and SLEEF u35, trailing only u10” is true for **log2**, not all logarithms. For natural log, DAIE averages **0.2526 ULP**, vs SLEEF u35 **0.2403** and Highway **0.0063**. For log10, DAIE **0.5685**, vs Highway **0.3387**. Restrict the favorable claim to log2. |
| p. 7, logarithm latency | Replace the joint **0.9–1.1×** range with **0.91–1.06× on AVX-512 and 0.81–1.10× on NEON**, measured as competitor latency / DAIE latency over all listed same-function SLEEF/Highway comparisons. DAIE does beat all listed SLEEF u10 log variants. |
| p. 7, exponential latency | **Keep:** geomean **1.15×** on AVX-512, maximum **1.37×**, and geomean slowdown **1.14×** on NEON. Exact: 1.154023×, 1.370639×, 1.135613×. Specify nine comparisons against the displayed same-function SLEEF/Highway rows; Table IV excludes composed Highway exp10 rows. |
| p. 7, reciprocal latency | **Keep:** geomean slowdowns **1.08×** AVX-512 and **1.57×** NEON. Exact: 1.082509× and 1.568800×, over native division and the two Highway rows. Explicitly call these geometric means. |
| p. 8, BF16 latency comparisons | Ratios from Table VI are correct: unsafe inverse **1.064×**, unsafe natural exponential **1.112×**, safe inverse slowdown **1.096×**, safe natural exponential slowdown **1.674×**. Keep displayed 1.06×, 1.11×, 1.10×, 1.67×. These compare different dependent-vector implementations; preserve the latency metric. |

## 4. SoftMax and entropy claims

Recomputed from `results/softmax_entropy.csv`, using the newest row per logical key as the plotting notebook does.

1. **p. 8 safe speedup range 1.2–1.8× → 1.2–2.0×.** Exact CPU range is **1.225622–2.023267×**, with the maximum on Xeon entropy. Unsafe range **1.5–2.2× is correct** at one decimal (exact **1.492559–2.172729×**). The introductory/conclusion “up to 2.2×” is correct and belongs to entropy, not CPU SoftMax alone, whose DAIE maximum is **1.785982×**.
2. **p. 8 exception-handling throughput gain “up to +30%” → “up to +32.7%”** (or approximately 33%). Maximum is Neoverse N1 SoftMax, unsafe/safe = **1.327163×**. On AVX-512 the range is approximately **0.2–7.4%**; “marginal” is qualitative, not a numerical error.
3. **p. 8 SLEEF u35 beats safe entropy on every CPU: correct.** DAIE unsafe is fastest on **two of four** CPU entropy platforms: Xeon and Neoverse N1. Unsafe DAIE is fastest for SoftMax on **all four** CPUs: correct.
4. **pp. 1–2, 9, 11 AIE-ML SoftMax 1.49× vs LUT and 2.1× vs scalar: correct.** Exact unsafe-vs-LUT ratio **1.493762×**; unsafe-vs-Ryzen scalar **2.097853×**. Safe-vs-LUT ratio **1.088645×**. Specify **BF16 AIE-ML vs FP32 CPU** for the cross-device result; it is not an equal-precision comparison. Also specify that this is the tested LUT baseline, not all current MLIR-AIE implementations.
5. **p. 9 coefficient memory: 6 bytes is correct for three BF16 coefficients.** The local BF16 exp2 core declares c0, c1, c2. This is coefficient storage, not the entire kernel's memory footprint. The claimed **1024-byte LUT allocation is not independently verifiable from the local experiment CSVs**; retain only with the tested LUT kernel/version and allocation evidence.
6. **p. 9 “64 KB SRAM for instructions, data, and working memory” needs correction.** Earlier paper text distinguishes local data memory from **16 KB program memory**. Say “64 KB of local data memory” for AIE-ML, and keep instruction storage separate.

## 5. Accuracy means, bounds, and scope

1. **CPU safe-kernel maxima and averages in Tables III–V are verified.** CPU exhaustive tests cover 2^32 input bit patterns; mean ULP is over finite result/reference pairs. This is an empirical maximum against scalar libm, not a formal absolute error bound or correctly rounded reference proof. Prefer “maximum observed error” over an unqualified “bounds.” Unsafe kernels require their own restricted input contract.
2. **AIE log2 mean in Table III: 0.0080 → 0.0077**, if using the archived hardware CSV's non-subnormal-input statistics. Weighted mean is **0.007737362**, maximum 4. The other AIE printed means/maxima round correctly from these statistics: natural log **0.2530 (3)**, log10 **0.5690 (5)**, exp2 **0.0083 (1)**, exp **0.0088 (1)**, exp10 **0.0087 (1)**, inverse **0.3177 (1)**, API inverse **0.1165 (1)**. If a different log2 subset was used, document it rather than replacing the mean blindly.
3. **Do not average chunk averages without weights.** Aggregate ULP mean = sum(chunk finite_pairs × chunk mean_ulp) / sum(chunk finite_pairs). Aggregate maximum = maximum of chunk maxima. The recomputation follows this rule; the stored six-decimal chunk means limit reconstruction precision.
4. **AIE full-domain correctness is not established by a 1-ULP finite-pair maximum.** Archived non-subnormal-input results still include class mismatches for reciprocal and exponentials. Their finite-pair ULP maxima remain 1 because special-result mismatches are counted separately. State the evaluation domain and report special cases separately; do not equate low finite-pair ULP with whole-domain correctness. The paper already mentions first-generation subnormal limitations, but the broader claims should reference that qualification.
5. **BF16 Table VI has no current raw accuracy/latency dataset in this workspace.** Its printed safe maxima (inverse 3, exp2 1, exp/exp10 2, logarithms 3–4) support the paper's summary within the table's stated domain. Its unsafe maxima are **128, 75, 51, 93** for inverse/exp2/exp/exp10, so do not extend safe bounds to unsafe versions. The older `AIEML_bf16/error_handling_report.md` contains different safe inverse results (**128 ULP** at the minimum-normal output boundary), and is not proof of the newer 3-ULP result. Archive the newer benchmark output, kernel hash, and domain filter before claiming verification.
6. **p. 8 “whole BF16 floating-point domain” is unsupported by Table VI**, whose caption restricts inputs and outputs to normal values. Replace with a claim about the tested normal domain unless full-domain exception results are supplied. The API inverse's 1-ULP range **[2^-126, 2^125]** is not independently verifiable without the BF16 per-input results; also clarify whether the range is positive-only or applies to |x|.
7. **Figure 4 caption:** the plotted normalized exponent bins contain **2^23** positive FP32 values each. This count is correct for normal exponent bins; do not extend it to the zero/subnormal bin without qualification. Figure 3 reports observed maxima over a validation domain; keep its fitting-domain results distinct from exhaustive whole-format testing.

## 6. Reproducibility and audit limits

- `recompute.py` writes per-size ratios, arithmetic/geometric aggregates, CPU table checks, workload speedups, and weighted AIE error aggregates.
- `cpu_table_verification.csv`: 60 checked CPU entries, zero numerical mismatches; the platform captions remain wrong.
- `vck5000_ratios.csv` and `vck5000_aggregates.csv`: old, sparse-new, and dense-new scalar options. The BRAM energy comparisons use Table VII's **38 W**, scalar **21 W**. Accelerator timings retain the archived notebook's pooled samples.
- `cpu_primitive_ratios.csv` and `cpu_primitive_aggregates.csv`: explicit comparison sets and denominators.
- `softmax_entropy_ratios.csv`: all Figure 5 normalized throughput ratios.
- `aie_accuracy_aggregates.csv`: weighted means, maxima, sample counts, and special-result class mismatches for the hardware logs.
- `DAIE_HPCA_9.txt`: page-tagged PDF extraction.

This checks all quantitative performance/energy prose in the evaluation and summary sections and the available accuracy tables. Hardware resource percentages, physical memory/frequency specifications, BF16 Table VI's underlying experiments, and polynomial-fitting Figure 3 data are not certified by this audit: the necessary original reports or current raw datasets are absent. No manuscript or archived experiment was modified. After the user confirmed scalar power, existing plots were regenerated with scalar power corrected to 21 W.

## Scalar power correction confirmed by user

Scalar power is **21 W**, not 36 W. Earlier scalar-to-DAIE energy ratios computed with 36 W were overstated by **36/21 = 1.714286**; multiply them by **21/36 = 0.583333**. Scalar and DAIE 1+1 both use 21 W, so their energy ratio equals their latency speedup. The audit recomputation already used 21 W and its scalar ratios require no change.
