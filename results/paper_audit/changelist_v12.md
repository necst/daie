# Numerical audit — DAIE_HPCA (12).pdf

Audited 2026-10-10. Source: `/Users/giacomobrunetta/Downloads/DAIE_HPCA (12).pdf`.
Locations below use **printed manuscript pages**; add one for the PDF viewer page because the rebuttal is PDF page 1. “Rebuttal” means that first, unnumbered page.

## Scope and evidence

I read the full extracted manuscript and rebuttal, checked the numerical evaluation claims against local CSVs, checked table arithmetic, and visually inspected Figures 3 and 8. I preserved the requested **legacy accelerator timings plus new sparse scalar**, and used 21 W for scalar. This audit does not silently substitute the new accelerator timings. It distinguishes raw-data verification from arithmetic based on numbers printed in the paper. No manuscript, plot, or experiment was changed.

Reproduction: `results/paper_audit/recompute_v12.py`. Outputs are in `results/paper_audit/v12/`. The script independently reaggregates archived repetitions, computes per-size and aggregate ratios, checks all 60 CPU table rows, and aggregates hardware FP32 accuracy with finite-pair weights. The extracted paper is `DAIE_HPCA_12.txt`.

## 1. Confirmed corrections: headline and system results

| Location | Present statement | Correction / reason |
|---|---|---|
| Abstract, p. 1 | At equal tile count, latency reduced “by up to 37%” | **Up to 72.4%** with Figure 8's new sparse scalar and old (1,1). Per-size reductions are 72.37%, 63.02%, 31.24%, 13.41%. The abstract disagrees with §VII-B's correct 1.15–3.62× range. This remains a historical/new-input comparison, with the limitation below. |
| Introduction p. 2; rebuttal Results-2 | **47.1%** lower energy for (8,2) | **46.8%**, if using the geometric-mean energy ratio. Abstract already says 46.8%. Exact result 46.788508%; arithmetic mean of per-size savings would instead be 46.297135%. |
| §VII-B p. 11 | Scalar “up to **8.6×** slower” than U-25 | **6.91× → 6.9×**, at 512². New scalar is 1.929480 ms and pooled legacy U-25 is approximately 0.279253 ms. |
| §VII-B pp. 11–12 | Scalar “only matches” U-25 at 4096² | Scalar **11.608069 ms**, U-25 approximately **12.005383 ms**: scalar is **3.3% faster**. “Approximately matches at 4096²” is reasonable; equality and an unconditional regression are inaccurate. |
| §VII-B p. 12 | (1,1) average speedup **0.96×**, energy **1.64×** | 0.96 is an arithmetic mean (0.960073); its corresponding arithmetic energy ratio is **1.65×** (1.645839). For consistent **geometric means**, use **0.91× / 1.56×**. |
| §VII-B p. 12 | (8,2) highest average speedup **1.15×** | Correct **as a geometric mean** (1.148457). Under the currently described arithmetic-mean methodology, it must be **1.16×** (1.158326). |
| §VII-B p. 12 | (4,2) average energy **1.91×**, followed by (8,2) **1.89×** | Geometric means: **1.90× / 1.88×**. Arithmetic means: **1.92× / 1.90×**. Current numbers match neither consistent method with current pooled data. |
| §VII-B p. 12 | (8,2) per-size speedups **0.92, 1.15, 1.32, 1.23×** | **0.92, 1.17, 1.32, 1.23×**. Exact 0.922651, 1.168858, 1.316600, 1.225197. The 1024² number appears to come from another aggregation. |
| §VII-B p. 12 | (8,2) per-size energy ratios **1.51, 1.89, 2.16, 2.01×** | **1.51, 1.91, 2.15, 2.00×**. Exact 1.509793, 1.912676, 2.154436, 2.004867, computed from unrounded latency × 36/22. |
| Insight p. 12 | Peak **1.33× / 2.17×** | **1.32× / 2.16×**. The immediately preceding prose already has the corrected values. Different configurations achieve these peaks: (8,4) latency; (4,2) energy, both at 2048². |
| Conclusion pp. 12–13 | (8,2) **1.15× latency / 1.89× energy reduction** | **1.15× speedup / 1.88× energy ratio**, with an explicit geometric-mean definition. Alternatively 12.9% lower latency and 46.8% lower energy, derived from those geometric ratios. |
| Table VIII vs Figure 8 | B-25 **38 W** in table, but plotted energies **10.2, 30.6, 113, 447 mJ** | Figure uses **36 W**. If the table's 38 W is authoritative, energies are **10.7823, 32.2502, 118.9056, 472.2637 mJ** before label rounding. This discrepancy does not affect ratios against U-25. Power measurement provenance is unavailable locally. |
| §VII-A p. 11 | 36 → 21–23 W described as **−41.7%** | Range is **−36.1% to −41.7%**. −41.7% applies only to 21 W designs. Insight's rounded −36–42% is correct. |

### Consistent reference values versus legacy U-25

Four resolutions weighted equally; powers from Table VIII. All accelerator timings use the same pooling as Figure 8.

| Configuration | Geomean speedup | Geomean energy ratio | Saving derived from geomean energy ratio |
|---|---:|---:|---:|
| (1,1) | 0.909376× | 1.558930× | 35.8534% |
| (4,2) | 1.107917× | 1.899286× | 47.3486% |
| (8,2) | 1.148457× | 1.879293× | 46.7885% |
| (8,4) | 1.144809× | 1.791875× | 44.1925% |
| (16,2) | 1.140717× | 1.785471× | 43.9924% |

Verified peak values: **1.320936× latency / 2.163380× energy at 2048²**, **1.260584× latency / 2.093661× energy at 4096²**. Both peak pairs round correctly in the main prose, but the Insight does not.

Verified new-scalar versus legacy-(1,1) ratios: **3.619435, 2.703976, 1.454351, 1.154840×**, geomean **2.013533×**. Both use 21 W, so their energy and latency ratios are identical. The updated range 1.15–3.62× is correct.

### Methodology that must match these numbers

1. **Aggregation contradiction:** §VII says “average the four ratios,” describing an arithmetic mean. The 1.15× / 46.8% headline uses geometric means. Specify which one and use it throughout. Recommended: “We take the arithmetic mean latency after five warm-ups, form baseline/candidate ratios per resolution, and report geometric means across the four resolutions. Energy is estimated as fixed configuration power multiplied by end-to-end latency.”
2. **Repetition counts:** Figure 8 pools **145 retained samples per HEPHAESTUS baseline/resolution** (100-, 50-, and 10-run files, each dropping five). DAIE and new scalar each retain **95**. “Each configuration ... 100 repetitions” does not describe all plotted data. The five warm-ups are currently omitted from the methodology.
3. **Input matching:** scalar bars are explicitly new **sparse** measurements, using identical image pairs; legacy accelerator input pairing was not recorded. Uniform marginal intensity does not establish an independent/dense pair. The hybrid figure is reproducible, but does not establish a controlled matched-input vectorization comparison. Disclose this if keeping the rebuttal's old results.
4. **Spatial scaling 1.3×:** justified at one decimal as roughly **1.26× geomean** for fixed (8,2) versus (1,1). State the configuration and averaging rule. “No array size compensates for a scalar logarithm” is not demonstrated: the evaluated scalar build uses three tiles; there is no scalar replication sweep.
5. **Single-tile mislabel:** (1,1) uses **three total AIE tiles**, as Table VIII states. Say “smallest configuration” or “one joint-entropy tile,” rather than “single-tile configuration.” The joint grid is supplemented by marginal/reduction tiles. Counts are consistent with **NM + N + 1**: 3,12,24,40,48.
6. **Geometry notation:** §VI defines N rows with M consecutive tiles, while §VII calls the configuration M,N. The table/figure naming should consistently state which coordinate is row count. Total tile counts above are consistent when the first coordinate is N.
7. **U-32:** still in Table VIII, whose caption calls configurations “evaluated,” but absent from Figure 8 and previously excluded because of incorrect MI (~+7 bits). Retaining a hardware-resource row is possible, but explicitly mark it **excluded from valid performance/correctness comparisons**. It cannot certify a valid 25-vs-32-bit performance ablation.
8. **Crossover claims:** 512² is a tested point, not a measured threshold. Data support that the best DAIE design changes from slower at 512² to faster at 1024²; they do not locate the exact crossover below or between these sizes.

## 2. MI accuracy: current claim is incomplete and the causal explanation is unproven

Locations: rebuttal Evaluation-2/4 and §VII-B p. 12.

The manuscript says error is largest at 512² (~10^-3), falling to ~10^-4 at 4096². The available reproducible data show the following **absolute MI errors in bits for DAIE**, across its five configurations (scalar is nearly identical):

| Input | 512² | 1024² | 2048² | 4096² |
|---|---:|---:|---:|---:|
| Dense | 0.001908–0.002015 | **0.003042–0.003078** | 0.000244–0.000398 | 0.000125–0.000149 |
| Sparse | 0.0001225–0.0001235 | 0.0001020–0.0001025 | 0.0000429–0.0000439 | 0.0000148–0.0000162 |

Thus **dense error peaks at 1024²**, not 512², and **sparse error goes from ~10^-4 to ~10^-5**, not 10^-3 to 10^-4. State the input mode and the measured range; do not claim monotonic improvement for dense inputs.

Suggested wording: “On the fixed dense image pairs, DAIE's absolute MI error is 1.9–3.1 × 10^-3 bits at the two smaller resolutions and 1.2–4.0 × 10^-4 bits at the two larger resolutions. On fixed sparse pairs it falls from about 1.2 × 10^-4 to 1.5–1.6 × 10^-5 bits.” These ranges describe tested pairs, not a distribution across random seeds.

Further issues:

- “Approximation does not alter the application result” is too strong: nonzero MI changes are measured, and no complete registration-quality experiment is in these data. Say the MI deviation is small on these tested inputs.
- Rebuttal “same or lower than FPGA baseline” is **false at 512²**: dense DAIE (1,1) 0.00201535 versus HEPHAESTUS 0.00191212; sparse DAIE ~0.0001235 versus HEPHAESTUS ~0.0000014–0.0000024. Results depend on size and mode.
- Valid BRAM/U-25 sparse errors actually **grow** at larger sizes: ~0.0379, 0.0521, 0.0619 bits at 1024²–4096². This reinforces the need to distinguish inputs and implementations; “valid” registry status is not a proof of an error bound.
- Larger counts alone do not prove that logarithms become less sensitive. The measurements are end-to-end errors, and scalar and DAIE errors are nearly identical. They do not isolate the polynomial's error from histogram, normalization, or accumulation effects. Remove or qualify the causal explanation.
- The reference's **99.6% registration accuracy** is a different metric from absolute MI error. The current local data do not verify that number or establish that DAIE preserves it. Supply the original registration experiment/reference and an acceptance tolerance. The rebuttal item mentions a tolerance, but the response still gives no numeric acceptance threshold.
- Each case supplies an MI result for one fixed pair, not 95 independent input pairs. Timing repetition count must not be used as accuracy sample count.

Evidence: `v12/mi_errors.csv`, copied from the current valid summary's `mi_diff` (which retains more precision than subtracting printed `mi_hw` and `mi_cpu`). Do not present these new MI cases as correctness measurements of the unspecified old timing inputs.

## 3. Primitive tables, performance ranges, and added cycles

### Tables III–V: raw CSV checks

**All 60 CPU implementation/platform rows match** their current source CSVs for mean ULP, maximum ULP and ns/vector at displayed precision. This covers 180 displayed numeric entries. But all three captions falsely identify **Neoverse N1** as the ARM target: the printed NEON values come from **Apple M5**, confirmed by the exhaustive report and throughput files.

| Location | Issue / corrected value |
|---|---|
| Table III, AIE log2 | **0.0080 → 0.0077**, using weighted non-subnormal-input hardware mean 0.007737362. Other AIE means/maxima in Tables III–V round correctly. A different subset needs its own provenance. |
| Logarithm prose p. 7 | “Consistently lower average error than Highway and SLEEF u35” is true for **log2 only**. ln DAIE 0.2526 exceeds SLEEF u35 0.2403 and Highway 0.0063; log10 DAIE 0.5685 exceeds Highway 0.3387. |
| Logarithm latency p. 7 | Combined **0.9–1.1×** range omits NEON's 0.809901×. Correct ranges: **0.91–1.06× AVX-512**, **0.81–1.10× NEON**, competitor latency / DAIE latency over the 11 listed comparisons. |
| Exponential p. 7 | Geomean **1.15× AVX-512**, peak **1.37×**, NEON slowdown **1.14×** verified (1.154023, 1.370639, 1.135613). Comparison set is nine displayed rows, excluding composed Highway exp10. |
| Reciprocal p. 8 | Slowdowns **1.08× / 1.57×** verified as geometric means (1.082509 / 1.568800), not unspecified arithmetic averages. |
| SLEEF storage/parallelism p. 7 | Two FP32 words mean 64 bits of intermediate storage, but **do not imply halving logical SIMD lanes**. Clarify increased storage/instruction demand instead of asserting half parallelism. |

### New Table VI: arithmetic verified; raw cycles not found

- CC / 8 produces the printed CC/el, except decimal half-up rounding would give **29.13** (233/8), **36.88** (295/8), **30.88** (247/8), **29.63** (237/8), **28.63** (229/8), **16.13** (129/8). Current values are consistent with truncation, rather than consistently using half-up or ties-to-even rounding. Choose and state a rounding policy; preferably use three decimals to preserve eighths exactly.
- Unsafe lowest ratio is **303/(247/8) = 9.8138** for log, but reciprocal is **281/(229/8) = 9.8166** and **log10/exp families do not set the minimum**. Including exp10: **304/(129/8) = 18.8527**. The actual overall minimum is **9.8138 → 9.8×**. Therefore the printed **9.8–254× unsafe range is correct** (maximum 3178/12.5 = 254.24).
- Safe lower endpoint **303/45.75 = 6.622951 → 6.6×** is correct.
- Safe **127×** is an **upper envelope**, 3178/(200/8) = 127.12, pairing maximum scalar with minimum DAIE exp2 cost. DAIE safe exp2 spans **200–295 CC**, so the table alone does not prove this ratio was observed on the same input. Max scalar / max DAIE would be 86.18×; constant-cost exp reaches 108.84×. Retain 127× only with paired input measurements or explicitly call it an envelope.
- Abstract says DAIE cost “is constant,” contradicted by safe exp2's **200–295 CC**. Say “constant for most sampled primitives; safe exp2 varies with the input.”
- **256 inputs per primitive** is a small sampled timing set, not exhaustive latency coverage. Minima/maxima need input selection, repetition statistic, kernel/compiler versions and timing-overhead treatment. Those raw records are absent.

### Table VII and Figure 5: arithmetic versus measurement

- All **16 CC/el entries equal CC/32** rounded to three decimals.
- Printed latency ratios are correct: inverse unsafe **1.0641×**, exp unsafe **1.1115×**, inverse safe slowdown **1.0956×**, exp safe slowdown **1.6744×**.
- At the stated **1 GHz**, 61 CC would be **0.061 µs**, whereas the inv latency column says **0.1444 µs**. Every row similarly has different latency and sampled-cycle costs. These can be distinct experiments/overheads, but **they must be explained**; columns currently look like two units for the same operation. Do not reconcile them by inventing a frequency.
- Figure 5 uses **adjusted median hardware cycles**, Table VII uses sampled cycles and latency per dependent vector. Define adjustment, timing overhead and statistic. Raw length-sweep and cycles files were not found, so its 16–2048-element curves, plateau, and “16 for LUT / 32 for DAIE” cannot be certified.
- Table VII exp safe costs **121/32 = 3.781 cycles/element**, LUT **65/32 = 2.031**; only unsafe exp **83/32 = 2.594** is compared there, and even that is higher than LUT. Thus p. 10's explanation of SoftMax's gain as “lower cycles-per-element ... (Table VII)” is **not supported by Table VII** for natural exp. Cite the appropriate Figure 5 workload experiment and explain why it differs.
- Table VII's underlying BF16 accuracy and timing records are absent. Older `AIEML_bf16/error_handling_report.md` has safe inverse **128 ULP**, not the new **3 ULP**. The newer result may be a fix, but cannot be verified against that older experiment.

## 4. Memory, workload speedups and accuracy scope

| Location | Finding |
|---|---|
| Rebuttal Results-3; §V-C p. 9 | (4096 + 1568)/1744 = **3.247706 → 3.25×**, not 3.24×. Safe ratio 5664/3344 = **1.693780 → 1.69×**, correct. Underlying code/static-data byte counts are not locally verifiable without build size reports. |
| Intro p. 2 and §V-D pp. 9–10 | **1024-byte LUT** conflicts with §V-C's **4096 B static data** unless one is logical table payload and the other physical allocation/replication. Explain this distinction and cite the tested kernel/build. |
| Intro p. 2 and §V-D p. 9 | **6 coefficient bytes** verified: three BF16 coefficients. This is coefficient storage, not total kernel memory. “No static data” needs build evidence since constants may also be emitted into sections. |
| §V-D p. 10 | **64 KB “for instructions, data, and working memory”** conflicts with the separate 16 KB program memory and 64 KB local data memory elsewhere. Say **64 KB local data memory**, and separate program memory. |
| §V-D p. 9 | CPU safe **1.2–2.0×**, unsafe **1.5–2.2×** verified. Exact ranges 1.225622–2.023267 and 1.492559–2.172729. CPU SoftMax alone peaks at **1.785982×**; 2.2× belongs to entropy. |
| §V-D p. 9 | Unsafe throughput gain “up to +30%” → **+32.7%** (Neoverse N1 SoftMax, unsafe/safe 1.327163×); approximately +33% is acceptable. |
| Abstract/Intro/§V-D | AIE-ML SoftMax **1.49× vs LUT**, **2.1× vs scalar**, safe also faster than LUT: verified. Exact unsafe/LUT 1.493762; unsafe/scalar 2.097853; safe/LUT 1.088645. CPU baseline is FP32, AIE-ML is BF16, with different vector lengths (CPU 1,048,576, AIE 4096) in the CSV. Disclose both precision and workload-size differences for the cross-device ratio. |
| Conclusion p. 12 | “MLIR-AIE's LUT-based exponential by **1.49×**” misattributes a **SoftMax kernel** speedup to a standalone primitive. Replace “exponential” with “SoftMax implementation.” Table VII unsafe standalone natural exp ratio is 1.11×. |

### Error bounds and safe/unsafe claims

1. FP32 CPU tables verify finite-pair observed maxima of **1 ULP reciprocal/exp**, and logarithms **3–4 ULP CPU**, **up to 5 ULP AIE on non-subnormal inputs**. These are comparisons against **scalar libm**, not correctly rounded MPFR guarantees. Use “maximum observed finite-pair error” and state the domain.
2. First-generation AIE whole-domain log maxima are far larger (log2 **1,703,936 ULP**, ln **2,180,452**, log10 **1,893,918**) because subnormal inputs are included. Small table maxima rely on the non-subnormal-input subset. §V's “across all platforms” needs this qualification immediately, despite the later FTZ caveat.
3. AIE non-subnormal-input tests still count separate class mismatches: reciprocal **33,554,430**, exp2 **1,703,935**, exp **2,180,453**, exp10 **1,893,918**. Their finite-pair 1-ULP maximum excludes these outcomes. Report class exceptions separately; low ULP is not whole-domain correctness.
4. Even CPU DAIE safe exp and exp10 have respectively **1 and 2 class mismatches** in the exhaustive files. “Safe valid over the entire input space” must state what special-case behavior is promised and account for these boundary cases. No formal certification follows from rounded table means.
5. “Safe and unsafe use the same arithmetic kernel, with errors only outside the input contract” is contradicted by current FP32 exp code/data: unsafe natural exp uses a single `x * LOG2_E` scaling; safe uses Cody–Waite reduction. Unsafe has **64 ULP** at input **0x42abe4b8** (~85.95), where both input and exp output are normal. Normal input/output alone does not imply equal accuracy. Restrict the statement by primitive, align the implementations, or document the actual narrower accuracy contract.
6. Table VII is restricted to normal inputs/outputs; §V-C's “whole BF16 floating-point domain” and the abstract's unqualified BF16 bounds are not established by it. Supply full-format tests including specials/subnormals. The vendor reciprocal's asserted 1-ULP interval **[2^-126, 2^125]** also lacks current per-input records; clarify sign/domain.
7. Entropy input range **[0,1]** does not itself satisfy an unsafe **normal-only** input/output contract: p=0 is common and p=1 gives log2(p)=0. Show zero-bin masking and treatment of the endpoint before claiming exception handling is unnecessary.
8. Exact power-of-two scaling is exact only while values remain representable; subnormal rounding/underflow and FTZ invalidate the blanket “introduces no error beyond the core polynomial” claim.

### Figures 1, 3 and 4

- FP32 **1+8+23**, BF16 **1+8+7**, bias **127**, special exponent **255**, and **2^23 mantissas per positive normal exponent bin** are arithmetically correct. Zero/subnormal bins need qualification for the Figure 4 count.
- **1 BF16 ULP = 2^16 FP32 ULPs** is the normal same-exponent spacing ratio; it is not a whole-format bound or a substitute for evaluating BF16 rounding. Figure 3 does not establish BF16-kernel accuracy.
- Saved notebooks contain **36 fitted candidates per primitive** (4 objectives × degrees 2–10). I exported their saved metrics. Log evaluation has **8,388,609** points; exp/inverse have **50,000**, so their plotted “worst cases” are validation-grid maxima, not exhaustive mathematical bounds.
- **Figure 3 reciprocal dashed BF16 line visually lies near 2^14**, while the caption states 2^16 and the current plotting script uses 2^16. Regenerate from the documented source and verify all three thresholds. The exact embedded curve provenance is not established; saved notebook tables and current script alone cannot certify the PDF's plotted coordinates.
- Equation (2) “for a finite x” fails at maximum finite x, where nextafter is infinity. Restrict to finite neighbors; also clarify that step-distance Equation (3) and normalized absolute error Equation (10) are different metrics near exponent boundaries.

## 5. Hardware/platform numbers: corrections and unverifiable entries

1. **Table II Ryzen 9 7940HS maximum 5.3 GHz → 5.2 GHz** as a product specification. AMD lists 4.0 GHz base / 5.2 GHz boost. If 0.4–5.3 is a measured OS-reported range, label it as such and supply the log. [AMD specification](https://www.amd.com/en/products/processors/laptop/ryzen/7000-series/amd-ryzen-9-7940hs.html), [AMD launch table](https://ir.amd.com/news-events/press-releases/detail/1111/amdextends-its-leadership-with-the-introduction-of-its-broadest-portfolio-of-high-performance-pc-products-for-mobile-and-desktop).
2. **Table II Xeon Max 9462: Intel specifies 32 cores / 75 MB cache per socket**, while the paper says 64 / 150 MiB. Those values may describe **two sockets**, but the table must explicitly say “2 × Xeon Max 9462” and clarify per-socket versus system totals. Alternatively 64 could mistakenly count hardware threads. Source machine topology is absent, so this is a conditional inconsistency, not proof the server total is wrong. The 150 MiB unit also needs verification against the cache-size convention. [Intel specification](https://www.intel.com/content/www/us/en/products/sku/232597/intel-xeon-cpu-max-9462-processor-75m-cache-2-70-ghz/specifications.html).
3. **Table II machine RAM** (32 GB,16 GB,2 TB,539 GB), observed frequency minima, M5 core clock/cache values, Neoverse model/cache/frequency and actual tested socket/core affinity require machine logs. I cannot certify them from performance CSVs. Apple does confirm a 10-core M5 CPU option, but this does not prove the tested configuration. [Apple M5 announcement](https://www.apple.com/eg/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/).
4. Table VIII REG/LUT/BRAM/URAM/DSP percentages, HPE/EPE counts, PL frequencies and runtime powers need the original Vivado reports, matching xclbin/host/build manifests and xbutil logs. Local data verify derived arithmetic, not those measurements or the claimed causal explanation. Frequency range **316–326 vs 218 MHz = +44.954–49.541%**, correctly rounded **45.0–49.5%**. For fixed (8,2), 316 vs 218 gives **45.0%**, consistent with abstract; 36→22 W gives **38.9% lower power**. Extra power from 21→23 W is indeed **2 W**.
5. AI Engine tile counts **400 VCK5000 / 20 AIE-ML**, clocks **1.25 / 1 GHz**, local memories **32/64 KB**, **512 KB memory tiles**, **16 KB program memory**, and LUT hardware access widths are architectural claims rather than established experimental results. Verify the specific device and compiler/runtime configuration before treating them as measured values. Table VIII tile-count arithmetic is internally consistent, as noted above.
6. **0% PL DSP** does not alone prove “no floating-point datapath in PL” (floating-point logic can be implemented in LUTs). That stronger statement needs architecture/netlist evidence.
7. References' years, page ranges, volume numbers, and bibliographic identifiers have not been independently checked against each publication. They are outside what local experimental data can certify. The same applies to external 99.6% registration accuracy and novelty assertions such as “only viable option”; pin those claims to the evaluated version rather than all current software.

## 6. Rebuttal and editorial inconsistencies

- Results-2 contains **“§VII and ??”**: unresolved cross-reference.
- Results-2 still states **47.1%**, arithmetic averaging and 100 executions, contradicting corrected headline and pooled data.
- Evaluation-2/4 incorrectly says largest MI error at 512²; see input-specific evidence above.
- Evaluation-1 correctly refers to new Tables VI/VII, but must describe the sampling and distinguish throughput from dependent-vector latency.
- Results-3 **3.24× → 3.25×**; compiler/static-data sizes need attached reports.
- Conclusion repeats the entire CPU accuracy/performance sentence twice. Keep one, explicitly identify unsafe for the 2.2× result.
- Reciprocal discussion p. 8 points to **Equation (14)** for SoftMax, but SoftMax is **Equation (11)** in this version.
- Intro uses coefficient/table payload comparison 6/1024; later prose uses code+static totals. These are different memory metrics, not interchangeable gains.

## 7. What remains unverified — evidence needed

| Claim/data family | Missing evidence |
|---|---|
| Table VI 256-input timing samples and paired 127× safe speedup | Raw per-input scalar/DAIE cycles, chosen inputs, timing overhead/statistic, source/build versions |
| Table VII BF16 accuracy, dependent latency and sampled CC | Current full per-input accuracy output, latency/cycle runs, BF16 reference conversion/domain filters and kernel hashes |
| Figure 5 length sweep 16–2048 and plateau | Raw adjusted and unadjusted cycles, repetition medians, adjustment rule and exact build |
| Code/static bytes 1568/4096/1744/3344, logical LUT 1024 | ELF/map/size reports and LUT source/allocation version |
| Table VIII hardware utilization/frequency/power | Vivado timing/utilization, matching build manifests, xbutil power logs and averaging method |
| Table II tested hardware totals and actual clocks | lscpu/sysctl/dmidecode/device logs, socket topology and benchmark affinity |
| Historical timing input pairing and correctness | Original generated input/seed/host and accuracy logs; current sparse/dense cases cannot prove historical pairing |
| Whole-domain BF16 correctness and vendor inverse interval | Full 65,536-pattern tests with special-case accounting |
| Figure 3 exact embedded coordinates / Figure 4 every plotted bin | Exact figure source/export provenance; saved polynomial metrics and primitive CSVs are available but don't certify every embedded curve |
| 99.6% registration accuracy preserved by DAIE | Original benchmark and a matched DAIE registration evaluation with explicit acceptance tolerance |
| Bibliographic numeric metadata / external novelty | Source-by-source publication and version audit |

**Verified evidence is provided, not inferred:** all 60 CPU table rows pass; system means/ranges are recomputed from original retained samples; current MI errors are exported for every valid size/build/mode; hardware FP32 errors use weighted finite-pair means; new cycle and memory entries have arithmetic checks only. Neither the manuscript nor the legacy results were modified.
