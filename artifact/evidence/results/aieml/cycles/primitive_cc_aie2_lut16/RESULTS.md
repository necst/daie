# Single 16-element LUT exponential, 2026-10-04

One `to_v16bfloat16(getExpBf16(v16))` call measured **48 raw cycles / 47 baseline-adjusted cycles**, or **2.9375 adjusted cycles per element**. All 640 samples have identical minimum, median and maximum, from ten fresh XRT contexts with 64 invocations each. Empty baseline is 1 cycle.

Same hardware trace boundaries, compiler flags, rounding and handout inputs as the main primitive benchmark. The harness still loads/stores a 32-element buffer outside the timing region, but only the lower 16 elements are exponentiated; the upper 16 are unchanged. Accuracy summary includes only the 16 computed outputs (maximum BF16 ULP 1). The unused upper outputs must not be interpreted as exponential results.

For comparison, two 16-element LUT calls in one region measured 65 adjusted cycles for 32 computed outputs, not 94 cycles. Their combined latency is therefore not the sum of two separately measured single-call latencies. The measurements demonstrate non-additivity, not a loop initiation interval or sustained-throughput figure.

Evidence: [summary](summary.csv), [all cycle samples](cycles.csv), [computed numeric outputs](numeric_outputs.csv), [linked instruction boundaries](instruction_evidence.md), [linked instructions](linked_instructions.txt), [artifact hashes](manifest.sha256), [run log](run.log). Reproduce with [run.sh](run.sh) in the configured tmux environment. Raw traces and original per-context numeric files are retained; original numeric files include the untouched upper lanes.
