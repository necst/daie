# Sampled primitive latency ranges on first-generation AIE

Vitis 2022.2.2; VCK5000; --target=hw --xlopt=1; cycle-accurate AIE simulation.
FP32 inputs and arithmetic. 256 ordinary samples/function, seed 20261010.
DAIE calls process eight lanes (32 calls); scalar calls process one element
(256 calls) using precisely the same ordinary inputs. Vectors group consecutive
inputs from the deterministically shuffled list. Scalar is the supplied runtime
libm, not a scalar translation of DAIE's approximation.

## Ordinary-input sampled ranges

| Primitive | Safe CC range (8 el) | Safe CC/el range | Unsafe CC range (8 el) | Unsafe CC/el range | Scalar CC range (1 el) = CC/el |
| --- | ---: | ---: | ---: | ---: | ---: |
| log | 366–366 | 45.75–45.75 | 247–247 | 30.875–30.875 | 303–3505 |
| log2 | 356–356 | 44.5–44.5 | 237–237 | 29.625–29.625 | 311–3513 |
| log10 | 366–366 | 45.75–45.75 | 247–247 | 30.875–30.875 | 678–4127 |
| inv | 334–334 | 41.75–41.75 | 229–229 | 28.625–28.625 | 281–329 |
| exp | 233–233 | 29.125–29.125 | 126–126 | 15.75–15.75 | 296–3170 |
| exp2 | 200–295 | 25–36.875 | 100–100 | 12.5–12.5 | 304–3178 |
| exp10 | 252–252 | 31.5–31.5 | 129–129 | 16.125–16.125 | 304–3165 |

All counts subtract measured empty instrumentation overhead: 3
cycles/vector call and 3 cycles/scalar call. Raw counts are retained.
CC/el divides the invocation count by lane count; it is latency normalization,
not sustained throughput. Range endpoints are observed min/max, not guaranteed
worst-case bounds. Medians and P95 in summary.csv use nearest rank (observed
integer CC), not interpolation. Percentiles reflect this chosen sample set,
not an application workload distribution. DAIE vector ranges depend on lane
grouping because any lane can activate a checked wrapper's slow path.

Log and inverse ordinary inputs include powers of two, neighbors of one,
and FP32 exponent/mantissa samples with positive normal input; reciprocal
outputs are also normal. Ordinary exponential inputs combine anchors and
uniform x-domain samples in [-80,80] for exp, [-120,120] for exp2, and [-35,35]
for exp10; these stay within the unchecked normal-output domain. Zero and
tiny finite exponential arguments are included. Input bits and outputs for
every lane are in measurements.csv; exact input generation is in inputs.json.
The two ordinary exp2 vectors containing positive/negative minimum-subnormal
arguments activate its subnormal-input check (295 CC versus the 200 CC fast
path). Their exponential outputs are normal. The unsafe core stays at 100 CC.

## Scalar ordinary-input percentiles (one element/call)

| Primitive | Min CC | Median CC | P95 CC | Max CC |
| --- | ---: | ---: | ---: | ---: |
| log | 303 | 3119 | 3187 | 3505 |
| log2 | 311 | 3127 | 3177 | 3513 |
| log10 | 678 | 3396 | 3774 | 4127 |
| inv | 281 | 281 | 329 | 329 |
| exp | 296 | 3075 | 3128 | 3170 |
| exp2 | 304 | 3083 | 3130 | 3178 |
| exp10 | 304 | 3083 | 3130 | 3165 |

## Finite edge-case inputs (reported separately)

| Primitive | Safe CC range (8 el) | Scalar CC range (1 el) |
| --- | ---: | ---: |
| log | 408–408 | 120–3324 |
| log2 | 398–398 | 128–3332 |
| log10 | 408–408 | 124–3952 |
| inv | 334–392 | 82–403 |
| exp | 276–276 | 234–3382 |
| exp2 | 295–295 | 242–3342 |
| exp10 | 289–289 | 242–3390 |

32 edge inputs/function: log/inverse include signed zero, subnormal values,
negative arguments, and extreme magnitudes. Exponentials include FP32
neighbors of underflow/subnormal-output/high-exponent/overflow thresholds and
large positive/negative finite arguments. Unsafe variants are not evaluated
on this set. This set does not include NaN or infinity inputs, and its latency
ranges do not establish full exceptional-input coverage.

Input-window loads and output-stream writes are outside the counters. Internal
coefficient loads, spills/reloads, calls, and scalar base conversion remain
inside. Scalar calls load one scalar directly: no vector lane extraction.
Final instruction listings confirm input-load placement and the counter pair;
boundaries.csv contains instruction addresses, not cycle totals.
Ordinary outputs pass a numerical smoke check (relative 3e-5; absolute 2e-6
for logarithms near zero, zero absolute tolerance for inverse/exponentials).
Edge outputs are recorded but not used to assert accuracy. This is a performance
sample, not an accuracy sweep or physical-board measurement.

Simulators are stopped only after graph completion and all expected outputs
are present, to avoid post-completion idle simulation (matching the existing
scalar accuracy-sweep workflow). Artifacts are isolated under latency_ranges;
previous benchmark inputs/results and application xclbins are preserved.

Reproduce from primitive_cc:

```sh
python3 latency_ranges.py run --workers 3
python3 latency_ranges.py summarize
```

Completed builds/simulations are reused on resume. Each variant has build.log,
sim.log, Work, and sim/data/output.txt. Machine-readable summaries and all
per-input counts are in latency_ranges/summary.csv and measurements.csv.
