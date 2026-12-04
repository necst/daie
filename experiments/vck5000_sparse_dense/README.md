# Reproducible VCK5000 sparse/dense comparison

Run on HACC with XRT and the Vitis headers installed:

```sh
python3 run.py --output /pub/scratch/gsorrentino/DAIE/reruns/sparse_dense_NEW
```

The output directory must be new. Defaults: device 2, seed 42, sizes 512,
1024, 2048, 4096; 100 repetitions with the first five excluded from summaries.
Each test runs sequentially on the same device. Kernel latency includes the
host's kernel launch and wait calls; total latency additionally includes upload
and download. Bitstream loading and input generation are outside the timings.

Inputs use an explicitly specified xorshift32 generator (shifts 13, 17, 5),
taking the low eight bits after each update. All arithmetic uses uint32 wrap.
The reference image consumes the first `size*size` updates from seed 42.

- Sparse: copy the reference image to the second image. Only the 256 diagonal
  joint-histogram bins can be populated. Image pixel values still span 0–255.
- Dense: the second image consumes the next `size*size` updates from the same
  generator. The random joint histogram is nearly full at 512² and full at
  larger tested sizes; actual occupancy is recorded rather than assumed.

The runner verifies matching input fingerprints and histogram occupancy across
all successful variants for each case and size. Fingerprints use FNV-1a-64;
bitstreams and host binaries use SHA256. The input generator differs from the
earlier libc `rand()` experiments, so comparisons should use this balanced
matrix rather than combine rows from previous runs.

Seven `xclbins/1+*` application designs, HEPHAESTUS BRAM, URAM, and URAM v2,
and the archived `1+8-B` design are included. Accuracy-only function bitstreams
are outside this application benchmark. The HEPHAESTUS hosts preserve their
single-kernel interface; the hybrid host preserves its producer/sink interface.
Only isolated copies are modified and compiled; the original hosts and xclbins
are preserved. The older `scalar_1plus1` ablation is separate from the included
`1+1scalarmath` application design.

Each output contains patched host sources, binaries, input generator, runner,
compiler logs, per-test CSVs and logs, xclbin clock metadata, `manifest.json`,
`status.json`, and `summary.csv` with timing means and sample standard deviations.
Failures are recorded. A load failure skips the remaining sizes for that variant
and input mode; the other mode is attempted independently. Subsequent variants
continue. CPU and hardware MI values are printed in per-test logs; the supplied
hosts report the final repetition's output, not per-repetition accuracy checks.
