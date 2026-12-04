# Local CSVs

All 72 successful sparse/dense runs are in raw/: nine working builds, two input cases, four sizes (512, 1024, 2048, 4096). Each raw CSV has 100 repetitions.

all_repetitions.csv combines 7,200 rows. Filter is_warmup=False to obtain the 6,840 measured repetitions used in summary.csv. summary.csv includes means, sample standard deviations, MI output comparisons and all failure/skipped records.

MI columns ending in _last are each run's final output/reference, repeated as run metadata. They are not per-repetition accuracy measurements. The original hybrid CSV MI columns also contain the final output repeated across the timing rows.

HEPHAESTUS URAM v2 output is incorrect in these runs (about +7 bits); large_mi_error=True flags this. 1+32-32-1 failed during loading in both modes. Archived 1+8-B stalled and was stopped in both modes. There are no fabricated timing CSVs for those builds.

The remote archive SHA256 was verified before extraction. All 72 raw CSVs were checked for 100 ordered repetitions; kernel and total means after discarding five warm-ups match summary.csv.

raw/ includes full logs, xclbin metadata, manifest and source snapshots. The .log files in this parent directory are earlier extracted input/MI evidence rather than full logs. report.md contains the full latency tables.

The older application datasets and plots are now deprecated under results/legacy/vck5000/. Use valid_summary.csv and valid_repetitions.csv for default comparisons; these exclude URAM v2. summary.csv and all_repetitions.csv retain all new measurements and failure records. See ../CURRENT.json and ../README.md.
