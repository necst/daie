# Current VCK5000 application results

The authoritative application comparison is [20261006_224459/](20261006_224459/).
[CURRENT.json](CURRENT.json) records its paths and experiment settings so
analysis code can select the current data explicitly.

Use these files for default comparisons:

- [valid_summary.csv](20261006_224459/valid_summary.csv): 64 cases across eight
  builds, sparse/dense inputs and sizes 512², 1024², 2048² and 4096². Timing
  summaries exclude five warm-ups and average the remaining 95 repetitions.
- [valid_repetitions.csv](20261006_224459/valid_repetitions.csv): 6,400 timing
  rows, including warm-ups; filter `is_warmup=False` for analysis.

The full [summary.csv](20261006_224459/summary.csv),
[all_repetitions.csv](20261006_224459/all_repetitions.csv), and
[raw/](20261006_224459/raw/) preserve every new measurement and failure record.
They include HEPHAESTUS URAM v2, whose MI output is incorrect by approximately
+7 bits. URAM v2 is excluded from the default comparison CSVs. The other
designs still have nonzero approximation errors; their MI errors remain in
the summary, and “valid” does not imply exact arithmetic or exhaustive
numerical validation. This is a fixed-seed application experiment.

The 1+32-32-1 and archived 1+8-B designs did not complete and have no timing
CSV measurements. Their failure records remain in the complete summary.

Seed 42 and the portable xorshift32 generator provide identical inputs across
builds. Sparse inputs are identical image pairs; dense inputs are independent
image sequences. Input fingerprints were verified across every successful
build. CPU/MI columns ending in `_last` describe the final output of a test,
not individual repetition accuracy measurements.

The [report](20261006_224459/report.md) shows all measured builds and flags
URAM v2. [Runner instructions](../../experiments/vck5000_sparse_dense/README.md)
describe how to reproduce the experiment.

Superseded application datasets, plots and analysis scripts are in
[../legacy/vck5000/](../legacy/vck5000/). CPU and function-level accuracy
datasets are unchanged.
