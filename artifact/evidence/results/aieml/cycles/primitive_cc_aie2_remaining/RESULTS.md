# Remaining BF16 primitive cycle counts, 2026-10-10

Fresh hardware traces, same isolated 32-lane invocation methodology as primitive_cc_aie2. Each row has 640 invocations (10 independent XRT contexts, 64 vectors/context), and raw minimum/median/maximum agree. Input load precedes event0; output store follows event1; scheduling barriers delimit computation. Empty baseline is 1 CC for every operation selector.

| Function | Implementation | Raw CC | Adjusted CC | CC/el | Max sampled BF16 ULP |
|---|---|---:|---:|---:|---:|
| Natural log | unchecked | 75 | 74 | 2.3125 | 2 |
| Natural log | checked | 109 | 108 | 3.375 | 2 |
| log10 | unchecked | 75 | 74 | 2.3125 | 1 |
| log10 | checked | 109 | 108 | 3.375 | 1 |
| exp10 | unchecked | 76 | 75 | 2.34375 | 3 |
| exp10 | checked | 122 | 121 | 3.78125 | 1 |

Unchecked natural log and log10 follow the wrappers in ../math3_kernel.cc: unchecked log2 multiplied by BF16 ln(2) and log10(2), respectively. Unchecked exp10 follows the same benchmark's wrapper: unchecked exp2 of BF16(x * BF16(log2(10))). These three unchecked operations do not have standalone named public entry points in the current native BF16 header. Checked variants call ln_aie2_bf16, log10_aie2_bf16, and exp10_aie2_bf16. BF16 exponential polynomial degree is 2. Op selectors 0/1/2 correspond to ln/log10/exp10; impl selectors 0/1/3 correspond to empty/checked/unchecked.

Numeric verification samples repeated BF16 inputs 0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, against host FP32 log/log10/pow(10,x) rounded to BF16. Sampled ULPs are not exhaustive accuracy bounds; existing publication accuracy/latency numbers are not replaced by this test. These cycle counts are isolated latency, not dependent-vector chain latency or streaming throughput.

Evidence: [summary](summary.csv), [cycles](cycles.csv), [numeric outputs](numeric_outputs.csv), [kernel](kernel.cc), [host](host.cc), [run script](run.sh), [linked assembly](linked_instructions.txt), [source/artifact hashes](manifest.sha256). Source snapshots retain DAIE and API implementations used in the run.
