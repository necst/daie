# HEPHAESTUS → hybrid multi-AIE performance ablation

## Executive result

The hybrid design has a workload-size crossover. HEPHAESTUS remains best at 512x512, where the fastest hybrid reaches 0.912x the best HEPHAESTUS performance (a value below 1 means slower). From 1024x1024 onward, the fastest hybrid is unambiguously faster under the 95% bootstrap intervals.

| Image | Best HEPHAESTUS | Total ms | Best hybrid | Total ms | Speedup vs HEPHAESTUS (95% CI) | Kernel speedup | Hybrid transfer share |
|---:|---|---:|---|---:|---:|---:|---:|
| 512x512 | HEPHAESTUS-U | 0.276 | 8x2 AIEEPE | 0.303 | 0.912x [0.880, 0.949] | 0.839x | 52.7% |
| 1024x1024 | HEPHAESTUS-U | 0.820 | 16x2 AIEEPE | 0.709 | 1.156x [1.133, 1.178] | 1.382x | 58.0% |
| 2048x2048 | HEPHAESTUS-B | 3.113 | 8x4 AIEEPE | 2.355 | 1.322x [1.279, 1.362] | 1.737x | 60.4% |
| 4096x4096 | HEPHAESTUS-U | 11.996 | 8x4 AIEEPE | 9.523 | 1.260x [1.248, 1.273] | 1.814x | 64.2% |

## URAM bin-width micro-ablation (512x512)

This is kept separate from the balanced architecture matrix because it contains only 50 raw repetitions at one image size. After the same 5-sample warm-up, the 25-bit version averages 0.1215 ms kernel and 0.2796 ms end-to-end; v2 with 32-bit bins averages 0.1236 ms and 0.2812 ms, respectively.

The 32-bit v2 speedup is 0.982x [0.927, 1.048] for the kernel and 0.994x [0.924, 1.070] end-to-end. Both intervals include 1, so the current data show no detectable performance difference. The point estimates make v2 1.8% slower in the kernel and 0.6% slower end-to-end, but these small differences should be reported as noise-level rather than a regression.

## What the ablations show

1. **HEPHAESTUS memory choice (URAM vs BRAM).** 512x512: URAM is 1.1% faster (1.011x [0.969, 1.052]). 1024x1024: URAM is 2.7% faster (1.027x [1.011, 1.043]). 2048x2048: URAM is 0.4% slower (0.996x [0.975, 1.020]). 4096x4096: URAM is 4.1% faster (1.041x [1.032, 1.050]).

2. **Adding hybrid AIE parallelism.** Relative to the 1x1 hybrid, the multi-AIE variants reduce kernel time strongly, but the end-to-end gain is smaller because transfers do not scale with AIE parallelism. The complete ratios are in `hybrid_scaling.csv`.

3. **32-engine geometry (8x4 vs 16x2).** 512x512: 16x2 leads by about 1.5% (8x4/16x2 speedup 0.985x). 1024x1024: 16x2 leads by about 2.6% (8x4/16x2 speedup 0.974x). 2048x2048: 8x4 leads by about 5.2% (8x4/16x2 speedup 1.052x). 4096x4096: 8x4 leads by about 0.5% (8x4/16x2 speedup 1.005x). The small and changing lead means that geometry is secondary to reaching sufficient parallelism; it should not be presented as a universal winner.

4. **Kernel versus end-to-end performance.** At large inputs the hybrid kernel is substantially faster than HEPHAESTUS, while upload and download account for a majority of the best hybrid's total latency. This is the main reason end-to-end scaling saturates.

## Method

- Input: `/Users/giacomobrunetta/Projects/DAIE/results/results_aie`; 28 balanced `DAIE_*.csv` files, 7 configurations x 4 image sizes.
- Repetitions: 95 retained per cell after discarding repetitions 0–4.
- Warm-up evidence: the removed samples range from -2.1% to 58.7% relative to each cell's retained mean. The same fixed rule is applied to every cell.
- Estimator: arithmetic mean latency. Error bars and speedup intervals are percentile 95% intervals from 20,000 circular moving-block bootstrap resamples (block length 10). Baseline and candidate series are resampled independently; blocks preserve local serial dependence. No post-warm-up outliers were removed.
- End-to-end time includes host-to-device upload, kernel execution, and device-to-host download. Kernel-only effects are reported separately.
- Speedup is baseline mean latency divided by candidate mean latency; values above 1 favor the candidate.

## Data quality and scope

- All balanced files have positive complete timings. Component sums agree with totals within 52 ns (CSV rounding).
- Largest retained end-to-end coefficient of variation: 12.2% in `DAIE_1plus32-16-2_2048_2048.csv`. Means, medians, p95, and CVs are all available in `summary.csv`.
- The maximum retained lag-1 timing autocorrelation is 0.84; this is why moving-block rather than iid bootstrap intervals are used.
- The three lowercase `hephaestus_*_50rep.csv` files are excluded: they cover only 512x512 and do not form part of the balanced 7x4 architecture matrix. The two URAM files are instead used in the separate bin-width micro-ablation above; the BRAM file is not needed for that comparison.
- Power/energy is not analyzed. The CSVs contain timing only; power values elsewhere in the notebook are configuration constants without measurement provenance in these result files.
- The labels 1x1, 4x2, 8x2, 8x4, and 16x2 follow the mapping already used by `visualize_results_aie.ipynb`. Confirm these labels against the hardware build manifests before publication.
- These are repeated executions of one generated image pair per process, so the confidence intervals quantify run-to-run timing variation, not variation across image content or independent board sessions.
- “Best” is selected descriptively from the observed mean at each image size. Use the fixed BRAM and URAM comparisons in `comparisons_vs_hephaestus.csv` when avoiding per-size selection.

## Recommended paper claim

“After five warm-up executions, the best observed hybrid multi-AIE configuration delivers 1.16x, 1.32x, and 1.26x end-to-end speedup over the faster HEPHAESTUS memory variant at 1024x1024, 2048x2048, and 4096x4096, respectively. These gains correspond to 13.5%, 24.4%, and 20.6% lower latency. HEPHAESTUS remains faster for 512x512. Kernel acceleration is larger than end-to-end acceleration because data movement dominates the hybrid design at large image sizes.”

## Generated artifacts

- `summary.csv`: descriptive statistics and component shares.
- `comparisons_vs_hephaestus.csv`: each hybrid against BRAM, URAM, and the faster HEPHAESTUS variant.
- `hephaestus_memory_ablation.csv`: URAM versus BRAM.
- `hybrid_scaling.csv`: multi-AIE scaling and 8x4/16x2 geometry.
- `data_quality.csv`: warm-up and variability diagnostics.
- `uram_bin_width_summary.csv`, `uram_bin_width_comparison.csv`, and `uram_bin_width_ablation.{pdf,png}`: focused 25-bit versus 32-bit URAM results.
- `latency_ablation.{pdf,png}`, `speedup_vs_best_hephaestus.{pdf,png}`, and `time_breakdown.{pdf,png}`: publication-oriented figures.
