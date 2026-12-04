# Phoenix isolated primitive traces

These four projects came from the corresponding directories under
`I-Voted/ivoted` on the Phoenix measurement machine. They use the original
kernel, graph, host and summarizer, with build paths adapted to the evaluator.
`inputs/` preserves the DAIE and LUT sources from the benchmark snapshot.
The MLIR-AIE API comes from the evaluator environment.

| Suite | Operations |
| --- | --- |
| primitive_cc_aie2 | Reciprocal, log2 and natural exponential, with the vendor reciprocal and natural-exponential LUT comparisons |
| primitive_cc_aie2_remaining | Natural log, log10 and exp10 |
| primitive_cc_aie2_exp2_paths | Exp2 and the input-scaled natural-exponential LUT comparison |
| primitive_cc_aie2_lut16 | Original 16-lane natural-exponential LUT call |

Run `./runners/aieml.sh cycles build OUT ENV` or replace `build` with
`fresh` on a reserved Phoenix NPU. The archived summaries and corresponding
method descriptions are in `evidence/results/aieml/cycles/` from the artifact
root. The method descriptions refer to output filenames from the original
runs. A fresh run writes new traces, numerical checks and summary CSVs.
