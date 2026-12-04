# Base-2 exponential isolated latency, 2026-10-10

Fresh hardware experiment: both implementations produce approximately `2^x` for 32 BF16 elements. LUT uses natural `getExpBf16(BF16(x * BF16(ln(2))))`, two 16-lane calls. Scaling is inside the timed region. DAIE uses degree-2 direct exp2.

| Implementation | Raw CC | Adjusted CC / 32 elements | CC/el | Max sampled BF16 ULP |
|---|---:|---:|---:|---:|
| Checked DAIE exp2 | 99 | 98 | 3.0625 | 1 |
| Natural-exp LUT scaled by ln(2) | 76 | 75 | 2.34375 | 2 |
| Unchecked DAIE exp2 | 63 | 62 | 1.9375 | 1 |

Each implementation has 640 event-timed invocations (10 hardware launches, 64 invocations each). All observed latencies equal the respective median. Empty event interval is 1 CC and is subtracted. Input load precedes timing; output store follows it; scheduled barriers surround events. These are isolated invocation latencies, not streaming throughput or full softmax results.

Unchecked DAIE takes 17.33% fewer cycles than scaled LUT, a 1.210x latency ratio. Checked DAIE is slower. Accuracy samples repeat eight exactly representable BF16 inputs: 0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2. Reference is host FP32 exp2 rounded to BF16; these sampled errors are not domain-wide bounds. LUT scaling uses a BF16 constant and BF16 scaled input, matching the BF16 scaling style of the earlier natural-exp comparison.

Evidence: [summary](summary.csv), [cycles](cycles.csv), [numeric outputs](numeric_outputs.csv), [kernel](kernel.cc), [host](host.cc), [run script](run.sh), [linked instructions](linked_instructions.txt), [manifest](manifest.sha256). The copied instruction_evidence.py is unused; it was written for the earlier natural-exp experiment.
