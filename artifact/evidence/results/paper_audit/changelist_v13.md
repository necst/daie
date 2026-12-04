# Numerical audit — DAIE_HPCA (13).pdf

Audited 2026-10-10 against the local experimental data. Source: `/Users/giacomobrunetta/Downloads/DAIE_HPCA (13).pdf`. Page references below are **printed manuscript pages**; the PDF viewer page is one higher because of the rebuttal.

I read the full extracted text, compared it with version 12, independently reran the data aggregation and CPU table checks, and visually inspected manuscript pages 7–9 and 12. No experiment, figure or manuscript was changed. Script: `recompute_v13.py`; results: `v13/`; extracted text: `DAIE_HPCA_13.txt`. The comparison deliberately keeps legacy accelerator timings and new sparse scalar timings, as requested. B-25 uses 38 W, U-25/U-32 36 W, scalar 21 W. Restored **legacy U-32 is included**; the correctness problem with new U-32 is not grounds for excluding its old timing bars. Old correctness still requires its own logs.

## Fixed in version 13

- Abstract: **50.3% geometric-mean latency reduction**, new sparse scalar versus legacy (1,1), is numerically correct. Per-size ratios are 3.619435, 2.703976, 1.454351, 1.154840; geomean 2.013533; reduction `1 - 1/2.013533 = 50.3360%`. This is a hybrid historical comparison, not a demonstrated matched-input experiment.
- Figure 8: corrected **38 W BRAM energy**, showing 10.8, 32.3, 119, 472 mJ. Unrounded values: 10.782257, 32.250215, 118.905556, 472.263686.
- Figure 8: legacy **U-32 restored**, showing latency 0.28, 0.84, 3.0, 12.1 ms and energy 10.2, 30.2, 109, 437 mJ. These match the hybrid CSV at displayed precision. Its archived retained sample count is 50 per resolution.
- Page 12 Insight: **1.32× latency / 2.16× energy** now agrees with the preceding prose and the data. These are different configurations' peaks: (8,4) latency and (4,2) energy at 2048².
- Page 9 memory ratio: **3.25×** is now correct. The rebuttal still has 3.24×.
- Rebuttal Results-2 unresolved “??” is replaced by §VIII.

## Remaining system numbers to change

| Location | Version 13 | Correct value / action |
|---|---|---|
| Rebuttal Results-2 and introduction p. 2 | 47.1% energy reduction | **46.8%**, from the geometric mean versus U-25. Abstract already has 46.8%. |
| §VII-B p. 11 | Scalar up to 8.6× slower than U-25 | **6.9×** (exact 6.909531 at 512²). |
| §VII-B p. 11 | Scalar only matches U-25 at 4096² | Say **approximately matches**: scalar 11.608069 ms versus U-25 12.005383 ms, so scalar is 3.3% faster. “Offloading alone is a net regression” needs this exception. |
| §VII-B p. 12 | (1,1) average speedup 0.96×; energy 1.64× | With **geomeans**, use **0.91× / 1.56×**. If explicitly using arithmetic means, use 0.96× / **1.65×**. |
| §VII-B p. 12 | (4,2) average energy 1.91×; (8,2) 1.89× | Geomeans: **1.90× / 1.88×**. Arithmetic means: **1.92× / 1.90×**. |
| §VII-B p. 12 | (8,2) per-size speedups 0.92, 1.15, 1.32, 1.23× | **0.92, 1.17, 1.32, 1.23×**. |
| §VII-B p. 12 | (8,2) per-size energy ratios 1.51, 1.89, 2.16, 2.01× | **1.51, 1.91, 2.15, 2.00×**. Use unrounded timings and powers, not bar labels. |
| Conclusion p. 12 | (8,2) 1.15× latency and 1.89× energy | **1.15× speedup / 1.88× energy ratio**, explicitly geometric means. Correct the broken wording “reduces latency and e a …”. |
| §VII-A p. 11 | 36 → 21–23 W called −41.7% | **−36.1% to −41.7%**. −41.7% applies only to the 21 W configurations. |
| Figure 8 caption p. 12 | “two HEPHAESTUS baselines” | **three HEPHAESTUS baselines**, now that U-32 is restored. |
| Rebuttal Results-3 | 3.24× memory improvement | **3.25×**, matching the corrected main text. |

### Use one aggregation rule throughout

§VII still says “average the four ratios,” describing arithmetic averaging; the headline 1.15× / 46.8% and the new 50.3% use geometric means. Recommended wording:

> For each configuration and resolution, we compute mean end-to-end latency after discarding five warm-up runs. We form baseline-to-candidate latency and energy ratios per resolution and report their geometric means across the four resolutions. Energy is estimated as configuration power multiplied by end-to-end latency.

This wording still requires an accurate description of pooling: B-25/U-25 use **145 retained samples**, U-32 **50**, DAIE and new scalar **95** per size. Each source run drops five independently. Saying all configurations use 100 repetitions does not describe the plotted dataset. The hybrid CSV identifies the source files and historical input mode as unspecified. Scalar is new sparse data, while the old accelerator input pairing is undocumented; disclose that provenance.

Correct geomeans versus legacy U-25:

| Configuration | Latency speedup | Energy ratio | Energy saving derived from geometric ratio |
|---|---:|---:|---:|
| (1,1) | 0.909376× | 1.558930× | 35.8534% |
| (4,2) | 1.107917× | 1.899286× | 47.3486% |
| (8,2) | 1.148457× | 1.879293× | 46.7885% |
| (8,4) | 1.144809× | 1.791875× | 44.1925% |
| (16,2) | 1.140717× | 1.785471× | 43.9924% |

The 1.15–3.62× vectorization range is correct. Spatial scaling “1.3×” rounds the approximately 1.26× geomean of (8,2) versus (1,1); identify that comparison. “No array size compensates for a scalar logarithm” is not established by one three-tile scalar configuration. “Single-tile (1,1)” is wrong: it uses **three total tiles**. Tile counts 3,12,24,40,48 agree with NM+N+1, but coordinate order needs consistency between §VI and §VII. The data bracket a crossover between tested 512² and 1024² cases; they do not establish a threshold at 512².

## Accuracy paragraph: the new wording needs correction

Page 12 now says “In all cases, we match HEPHAESTUS’s accuracy, proving the design correctness.” **The current sparse/dense data do not support this.**

- Sparse 512²: DAIE absolute MI error is about **1.23×10^-4 bits**, versus HEPHAESTUS B-25/U-25 **1.4–2.4×10^-6 bits**. DAIE has roughly 50–90 times larger error in this case, although both errors are small.
- Dense 512²: DAIE (1,1) **0.00201535 bits**, versus HEPHAESTUS **0.00191212 bits**.
- Dense error is largest at **1024²**, around **0.003042–0.003078 bits**, not 512². Thus the main text and rebuttal's monotonic trend is inaccurate.
- Sparse DAIE error falls from approximately **1.2×10^-4** to **1.5–1.6×10^-5 bits**. The main text's 10^-3→10^-4 describes neither that sparse range nor the full dense trend.
- Dense larger cases: 2048² **0.000244–0.000398**, 4096² **0.000125–0.000149 bits**.
- The explanation that larger histogram counts reduce logarithm sensitivity is unproven; scalar and DAIE errors are nearly identical, so these measurements do not isolate polynomial error.
- These are one fixed image pair per size/build/mode, not 95 independent accuracy samples. They cannot verify legacy timing inputs or registration quality.

Suggested replacement:

> On the tested dense image pairs, DAIE’s absolute MI error ranges from 1.9–3.1×10^-3 bits at the two smaller resolutions and 1.2–4.0×10^-4 bits at the two larger resolutions. On sparse pairs, it decreases from about 1.2×10^-4 to 1.5–1.6×10^-5 bits. These measurements quantify agreement with the software reference on the tested inputs.

This explicitly uses current accuracy measurements alongside historical performance data; identify that distinction. External 99.6% registration accuracy and preservation of registration quality are unverified locally.

## Primitive, workload and memory checks still outstanding

All **60 CPU implementation/platform rows** still match the source CSVs: **180 numeric entries, zero mismatches**. The following interpretation or non-CPU issues remain:

| Location | Problem / correction |
|---|---|
| Tables III–V captions, pp. 7–8 | NEON numbers are **Apple M5**, not Neoverse N1. |
| Table III AIE log2 | **0.0080 → 0.0077** using finite-pair-weighted non-subnormal mean 0.007737362. |
| Logarithm prose p. 7 | Consistently lower mean error than Highway/SLEEF u35 holds for **log2**, not ln/log10. ln DAIE 0.2526 versus SLEEF u35 0.2403 and Highway 0.0063; log10 DAIE 0.5685 versus Highway 0.3387. |
| Logarithm latency p. 7 | **0.91–1.06× AVX-512 / 0.81–1.10× NEON**, rather than combined 0.9–1.1×. |
| SLEEF prose p. 7 | Two FP32 words increase storage; they do not establish **halved SIMD parallelism**. |
| Table VI p. 8 | CC/8 values truncate some halves. Preserve three decimals (e.g. 247/8=30.875). Unsafe **9.8–254×** range and safe lower **6.6×** are arithmetically correct. Safe **127×** is an envelope pairing scalar maximum with DAIE exp2 minimum, not verified paired-input speedup. |
| Abstract versus Table VI | “Constant” cost conflicts with safe exp2 **200–295 CC**. Qualify as constant for most sampled primitives. |
| Table VII p. 8 | All 16 CC/32 entries are correct. Latency and CC are different measurements: at 1 GHz, 61 CC is **0.061 µs**, not the displayed **0.1444 µs**. Explain measurement overhead and statistics. |
| Table VII / §V-D p. 10 | SoftMax explanation using lower natural-exp CC/el is unsupported by this table: unsafe **2.594**, safe **3.781**, LUT **2.031**. Explain workload/length-sweep differences. |
| §V-D p. 9 | NEON unsafe/safe throughput gain peaks at **32.7%**, rather than “up to +30%”. |
| Conclusion p. 12 | **1.49×** is the **SoftMax kernel** speedup versus LUT, not standalone exponential. Standalone unsafe exp latency ratio is 1.11×. |
| §V-C/D pp. 9–10 | Explain **1024-byte LUT payload versus 4096-byte static allocation**. Six bytes is coefficient storage, not total kernel footprint. |
| §V-D p. 10 | **64 KB is local data memory**; program memory is separate **16 KB**. Do not include instructions in the 64 KB. |
| Reciprocal p. 8 | SoftMax is Equation **(11)**, not (14). |
| Conclusion p. 12 | CPU accuracy/performance paragraph remains duplicated. Retain one copy and specify unsafe for 2.2×. |

Verified CPU exponential geomean **1.15×**, peak **1.37×**, NEON slowdown **1.14×**; inverse slowdowns **1.08× / 1.57×**. Workload ranges safe **1.2–2.0×**, unsafe **1.5–2.2×** are correct. AIE-ML SoftMax ratios **1.49× versus LUT / 2.1× versus CPU scalar** are correct, but cross-device comparison uses BF16 versus FP32 and vector lengths 4096 versus 1,048,576; disclose that.

### Domain and error claims

The full-domain and safe/unsafe concerns from version 12 remain unchanged:

- FP32 table maxima are observed **finite-pair** errors versus scalar libm, not correctly rounded guarantees. AIE small maxima use a **non-subnormal-input subset**; whole-domain log maxima exceed one million ULP.
- AIE non-subnormal records contain class mismatches: inverse **33,554,430**; exp2 **1,703,935**; exp **2,180,453**; exp10 **1,893,918**. Low finite-pair ULP alone does not establish whole-domain correctness. CPU safe exp/exp10 also record **1 / 2** class mismatches.
- Unsafe natural exp has **64 ULP** at normal input/output `0x42abe4b8` (~85.95), while safe uses Cody–Waite and unsafe plain LOG2_E scaling. The assertion that increased unsafe error occurs only outside the normal contract is unsupported by current code/data.
- Table VII is normal-input/output only; it cannot establish whole-domain BF16 correctness. Current full BF16 raw records were not located; older inverse report has 128 ULP rather than the newer 3.
- Entropy probabilities in [0,1] do not guarantee normal input/output: zero-bin masking and p=1 handling need explanation.
- Exact power-of-two scaling needs representability/underflow/FTZ qualifications. Equation (2)'s finite-nextafter definition fails at maximum finite x; step-count and normalized-error metrics differ near exponent boundaries.
- Figure 3 saved polynomial evaluations cover 8,388,609 log points and 50,000 exp/inverse points, not mathematical exhaustive bounds. The previous reciprocal BF16 threshold concern requires exact figure provenance; it was not newly validated visually in this audit. The 2^16 FP32/BF16 spacing ratio is for normal same-exponent values, not all formats/values.

## Hardware and unavailable evidence

Hardware entries are unchanged. The earlier specification discrepancies remain: Ryzen 7940HS **5.3 GHz versus specified 5.2 GHz** (unless a documented observed range), and Xeon 9462 **64 cores / 150 MiB** needs explicit two-socket/system-total provenance (per socket 32 cores / 75 MB). See the primary-source links in the version-12 audit; product pages were not newly fetched for this local-data recheck.

PL frequency arithmetic **+45.0–49.5%**, 36→22 W **38.9%** reduction, and the extra **2 W** across arrays are correct. Local CSVs do not certify hardware utilization, measured clocks or power. 0% DSP does not prove absence of all floating-point logic in LUTs.

Still unable to independently verify:

1. Raw Table VI 256-input timing records and paired-input 127× speedup.
2. Current Table VII full BF16 accuracy, cycle/latency runs and Figure 5 length sweep/adjustment.
3. ELF/map reports for 1568/4096/1744/3344-byte footprints and LUT allocation.
4. Table VIII utilization, frequency and xbutil power provenance; actual hardware topology/RAM/clocks in Table II.
5. Legacy input/accuracy records, including old U-32 correctness, and matched-input provenance for the hybrid scalar comparison.
6. Exact embedded Figure 3/4 coordinates, whole-domain BF16/vendor inverse interval, and any formal whole-domain accuracy guarantee.
7. External registration accuracy, bibliography metadata (including newly added references 46–48 and 52–54), and current-version novelty assertions. Reference renumbering itself is not an inconsistency.

The previous audit (`changelist_v12.md`) provides detailed underlying evidence for unchanged issues. This report supersedes its U-32 exclusion recommendation and its now-fixed BRAM/peak/abstract observations.
