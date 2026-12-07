# Phoenix reproduction on Porthos

The hardware run used an AMD Ryzen 9 7940HS with an AIE-ML NPU1, Ubuntu
24.04, kernel 6.14.0-37-generic, and XRT 2.19.0. The comparison uses
Table VII and Figures 5–6 of `DAIE_HPCA (13).pdf`. Run the commands
below from `artifact/` after the [offline setup](../../../../AE.md).
Use a new directory for each output and reserve the NPU during timing.
On Porthos, wheelhouse setup took 21 seconds. The environment occupied
1.7 GiB. Each hardware length sweep retained about 600 MiB of traces
and the exhaustive accuracy run retained about 130 MiB.

## Figure 5

```sh
./runners/aieml.sh exec review-env \
  ./runners/aieml.sh exp-sweep archived fig5-archive
./runners/aieml.sh exp-sweep prebuilt fig5-prebuilt review-env
./runners/aieml.sh exp-sweep fresh fig5-fresh review-env
```

Archived replay regenerated the [reference CSV](../figure-5/reference.csv)
byte for byte. Both hardware runs swept all eight lengths and returned
480 samples per implementation and length, with at most 1 BF16 ULP on
these inputs. Each run reproduced 23 of 24 adjusted medians exactly.
At 256 elements the prebuilt unchecked DAIE median was 747.0 cycles
versus 747.5 in the reference. The rebuilt LUT median was 904.0 versus
903.0. The runners write `fig5-prebuilt/exp-sweep/summary.csv` and
`fig5-fresh/summary.csv`. The two Porthos summaries are archived here as
[prebuilt](figure5-prebuilt.csv) and [fresh](figure5-fresh.csv).

The original footprint measurement linked one exponential implementation
per 1,024-element graph. The archived [section listings](footprint/)
show 1,568 bytes of LUT code plus 4,096 bytes of static lookup data,
3,344 bytes of checked DAIE code and 1,744 bytes of unchecked DAIE code.
Both DAIE binaries have zero linked static data bytes. The three graphs
reserve the same stack. The measurement sums linked code and static data.

## Table VII

```sh
TEST=exhaustive WARMUP=0 REPEAT=1 \
  ./runners/aieml.sh primitives prebuilt accuracy review-env
TEST=exhaustive WARMUP=0 REPEAT=1 \
  ./runners/aieml.sh primitives fresh-paper accuracy-rebuild review-env
TEST=chained ./runners/aieml.sh primitives prebuilt chain review-env
./runners/aieml.sh cycles archived cycles-archive
./runners/aieml.sh cycles fresh cycles-fresh review-env
```

The accuracy command exercises all 65,536 BF16 encodings. Use
`accuracy/measurements/normal_ulp.csv` for normal inputs and normal
rounded libm reference outputs. This filter retains corresponding
nonnormal device outputs and counts them in a separate column. The
host also reports full-domain verification errors in
`math3_stdout.txt`.

The original image and `fresh-paper` rebuild reproduced the mean and
maximum ULP for all 16 rows at the paper's precision. The rebuild applies
the [archived degree-six exponential polynomials](../../../../source/experiments/aieml/ivoted/table-vii-polynomials.patch)
to its copied source tree with GNU Patch. Its output is
`accuracy-rebuild/ivoted/measurements/normal_ulp.csv`. The Table VII
cycle and Figure 5 sweeps use the current degree-two implementations.
With the current primitive source, all maxima match and three means
change. The same three means occur with both LLVM-AIE 22 from the
wheelhouse and LLVM-AIE 21 at the original image's compiler revision.
[LLVM-AIE revision `cb664e8c`](https://github.com/Xilinx/llvm-aie/commit/cb664e8cc3eb42a12e3ad3cee28729785ffa97a3)

| Function | Paper and original image mean ULP | Current-source mean ULP | Maximum ULP |
| --- | ---: | ---: | ---: |
| Unchecked natural exponential | 0.1215 | 0.1325 | 51 |
| Checked natural exponential | 0.1200 | 0.1310 | 2 |
| Checked base-10 exponential | 0.1147 | 0.1317 | 2 |

The chained result is the average launch-and-wait time divided by
1,000,000 dependent iterations in `chain/measurements/math3_results.csv`.
The default is one active tile, five warm-ups and 100 measured launches
for each host row. The full chained suite took 7 min 13 s. Using the
original image, all 16 reported latencies were within 0.16% of the paper.
For example, unchecked natural exponential took 0.201020 µs per vector
versus 0.2009 µs in the paper. See the [row-by-row comparison](table-vii.csv).
The sampled cycles use trace events around one 32-lane invocation,
with the empty interval subtracted. All four fresh cycle summaries were
byte-identical to the archives, reproducing all 16 Table VII cycle counts.

## Figure 6

```sh
WARMUP=5 REPEAT=100 \
  ./runners/aieml.sh applications fresh apps review-env
./runners/cpu.sh avx512 fp32 \
  applications cpu-apps --size 1048576
```

Read the host verification, elapsed time and throughput in the application
outputs. The NPU measurements use 1,024 BF16 vectors of length 4,096 per
launch. Figure 6 divides NPU elements per second by the Ryzen scalar libm
elements per second for the same operation. The scalar CPU rows use FP32
vectors of length 1,048,576. The LUT speedup divides LUT launch latency
by DAIE launch latency at the same NPU workload size.

All six fresh application presets passed host verification. Rebuilt
unchecked SoftMax took 6.664 ms versus 9.941 ms for LUT, reproducing
the reported 1.49× speedup. Its throughput was 2.094× the freshly measured
Ryzen scalar FP32 throughput, which rounds to the reported 2.1×. Checked
SoftMax took 9.246 ms. The historical
streaming preset took 6.612 ms and is the source of the unchecked
SoftMax bar in the archived figure. The checked and unchecked entropy
presets took 7.476 ms and 4.927 ms, or 1.84× and 2.79× the fresh scalar
throughput. The archived default entropy row took 7.655 ms and is the
source of the 1.8× DAIE AIE-ML entropy bar. Label that bar as the original
entropy preset if retaining the archived figure. The measured latencies
and CPU denominators are in [applications.csv](applications.csv).
