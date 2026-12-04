# VCK5000 sparse and dense inputs

72 successful tests across nine working variants; 100 repetitions each, excluding the first five. Means and sample standard deviations are in summary.csv. All successful variants have identical input fingerprints at each size and mode.

Sparse means identical image pairs (256 occupied joint bins). Dense means independent xorshift32 input sequences (64,331 occupied bins at 512²; 65,536 at larger sizes). Fixed seed 42. All tests used device 2 sequentially.

HEPHAESTUS uses its own host interface. Input generation, histogram diagnostics and xclbin loading are outside reported timings. Kernel latency includes host launch/wait overhead. Total additionally includes transfers.

**HEPHAESTUS URAM v2 has incorrect output:** MI error ranges from +7.000 to +7.062 across these tests. Treat its timing measurements as execution measurements, not a validated implementation.

1+32-32-1 was killed during loading in both modes (exit 137). Archived 1+8-B stalled before producing any measurements in both modes and was stopped with SIGTERM. The remaining sizes for these variants were skipped.

## Kernel latency (ms)

Each cell is sparse / dense.

| Variant | 512² | 1024² | 2048² | 4096² |
|---|---:|---:|---:|---:|
| 1+1 | 0.354 / 2.099 | 0.505 / 2.251 | 1.113 / 2.857 | 3.545 / 5.291 |
| 1+16 | 0.143 / 0.219 | 0.306 / 0.375 | 0.934 / 1.010 | 3.444 / 3.520 |
| 1+1scalarmath | 1.690 / 3.438 | 1.847 / 3.586 | 2.446 / 4.206 | 4.885 / 6.628 |
| 1+32-16-2 | 0.145 / 0.153 | 0.300 / 0.311 | 0.918 / 0.928 | 3.375 / 3.379 |
| 1+32-8-4 | 0.148 / 0.154 | 0.294 / 0.310 | 0.931 / 0.938 | 3.411 / 3.428 |
| 1+8 | 0.156 / 0.340 | 0.315 / 0.498 | 0.936 / 1.116 | 3.405 / 3.582 |
| HEPHAESTUS-bram | 0.120 / 0.119 | 0.422 / 0.423 | 1.616 / 1.620 | 6.371 / 6.372 |
| HEPHAESTUS-uram | 0.120 / 0.114 | 0.411 / 0.411 | 1.571 / 1.571 | 6.199 / 6.204 |
| HEPHAESTUS-uram_v2 | 0.118 / 0.114 | 0.413 / 0.413 | 1.573 / 1.588 | 6.224 / 6.228 |

## Total latency (ms)

Each cell is sparse / dense.

| Variant | 512² | 1024² | 2048² | 4096² |
|---|---:|---:|---:|---:|
| 1+1 | 0.526 / 2.329 | 0.906 / 2.752 | 2.473 / 4.317 | 9.604 / 11.836 |
| 1+16 | 0.292 / 0.382 | 0.703 / 0.767 | 2.321 / 2.587 | 9.888 / 9.901 |
| 1+1scalarmath | 1.929 / 3.798 | 2.556 / 4.081 | 3.642 / 5.781 | 11.608 / 13.336 |
| 1+32-16-2 | 0.297 / 0.295 | 0.711 / 0.730 | 2.552 / 2.491 | 9.885 / 10.050 |
| 1+32-8-4 | 0.313 / 0.299 | 0.644 / 0.707 | 2.429 / 2.411 | 9.398 / 9.739 |
| 1+8 | 0.308 / 0.504 | 0.715 / 0.925 | 2.519 / 2.639 | 9.810 / 10.052 |
| HEPHAESTUS-bram | 0.258 / 0.262 | 0.841 / 0.847 | 3.079 / 3.172 | 13.217 / 12.556 |
| HEPHAESTUS-uram | 0.267 / 0.256 | 0.815 / 0.794 | 2.917 / 3.130 | 12.257 / 12.325 |
| HEPHAESTUS-uram_v2 | 0.267 / 0.257 | 0.827 / 0.817 | 3.123 / 3.029 | 12.606 / 12.653 |

## MI output evidence

| Variant | Mode | Size | CPU MI | Hardware MI | Difference |
|---|---|---:|---:|---:|---:|
| 1+1 | sparse | 512 | 7.99932 | 7.9992 | -0.000123501 |
| 1+1 | dense | 512 | 0.188289 | 0.190304 | 0.00201535 |
| 1+16 | sparse | 512 | 7.99932 | 7.9992 | -0.000122547 |
| 1+16 | dense | 512 | 0.188289 | 0.190223 | 0.00193417 |
| 1+1scalarmath | sparse | 512 | 7.99932 | 7.9992 | -0.000122547 |
| 1+1scalarmath | dense | 512 | 0.188289 | 0.190304 | 0.00201547 |
| 1+32-16-2 | sparse | 512 | 7.99932 | 7.9992 | -0.000122547 |
| 1+32-16-2 | dense | 512 | 0.188289 | 0.190198 | 0.00190902 |
| 1+32-8-4 | sparse | 512 | 7.99932 | 7.9992 | -0.000122547 |
| 1+32-8-4 | dense | 512 | 0.188289 | 0.190197 | 0.00190824 |
| 1+8 | sparse | 512 | 7.99932 | 7.9992 | -0.000123024 |
| 1+8 | dense | 512 | 0.188289 | 0.190218 | 0.00192976 |
| HEPHAESTUS-bram | sparse | 512 | 7.99932 | 7.99932 | 2.38419e-06 |
| HEPHAESTUS-bram | dense | 512 | 0.188289 | 0.190201 | 0.00191212 |
| HEPHAESTUS-uram | sparse | 512 | 7.99932 | 7.99932 | 1.43051e-06 |
| HEPHAESTUS-uram | dense | 512 | 0.188289 | 0.190201 | 0.00191212 |
| HEPHAESTUS-uram_v2 | sparse | 512 | 7.99932 | 14.9993 | 7 |
| HEPHAESTUS-uram_v2 | sparse | 1024 | 7.99983 | 15.0377 | 7.03786 |
| HEPHAESTUS-uram_v2 | sparse | 2048 | 7.99995 | 15.0521 | 7.05213 |
| HEPHAESTUS-uram_v2 | sparse | 4096 | 7.99999 | 15.0619 | 7.0619 |
| HEPHAESTUS-uram_v2 | dense | 512 | 0.188289 | 7.1902 | 7.00191 |
| HEPHAESTUS-uram_v2 | dense | 1024 | 0.0423994 | 7.04581 | 7.00341 |
| HEPHAESTUS-uram_v2 | dense | 2048 | 0.0110006 | 7.01161 | 7.00061 |
| HEPHAESTUS-uram_v2 | dense | 4096 | 0.00265694 | 7.00321 | 7.00055 |

Raw repetition CSVs and full logs are now available locally in raw/. The complete experiment, including compiled hosts and bitstreams, remains on HACC:

/pub/scratch/gsorrentino/DAIE/reruns/sparse_dense_20261006_224459/

Local per-test .log files are extracted input and MI evidence; full logs are remote.
