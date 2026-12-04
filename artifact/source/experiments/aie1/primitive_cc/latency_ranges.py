#!/usr/bin/env python3
"""Reproducible input-dependent AIEv1 latency samples, isolated from old runs."""
import argparse
import concurrent.futures
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "latency_ranges"
PLATFORM = "/opt/xilinx/platforms/xilinx_vck5000_gen4x8_qdma_2_202220_1/hw/xilinx_vck5000_gen4x8_qdma_2_202220_1.xsa"
FUNCTIONS = {"log": 3, "log2": 7, "log10": 4, "inv": 1, "exp": 2, "exp2": 5, "exp10": 6}
IMPLEMENTATIONS = {"safe": 0, "unsafe": 3, "scalar1": 4, "empty": 2, "empty1": 5}
SEED = 20261010
NORMAL = 256
EDGE = 32


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def from_bits(x):
    return struct.unpack("<f", struct.pack("<I", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def samples(function):
    rng = random.Random(SEED + FUNCTIONS[function])
    if function.startswith("log") or function == "inv":
        normal = [.125, .25, .5, .75, 1, 1.25, 1.5, 2,
                  from_bits(0x3f7fffff), from_bits(0x3f800001)]
        normal += [math.ldexp(1., e) for e in range(-126, 126, 8)]
        while len(normal) < NORMAL:
            # Positive normal input and normal reciprocal output.
            normal.append(from_bits((rng.randrange(1, 253) << 23) | rng.getrandbits(23)))
        edge = [0., -0., from_bits(1), from_bits(2), from_bits(0x007fffff),
                from_bits(0x00800000), from_bits(0x7e800000), from_bits(0x7f7fffff),
                -.125, -.25, -.5, -.75, -1., -1.25, -1.5, -2.]
        edge += [from_bits(rng.randrange(1, 0x00800000)) for _ in range(8)]
        edge += [-from_bits((rng.randrange(1, 253) << 23) | rng.getrandbits(23)) for _ in range(8)]
    else:
        width = {"exp": 80., "exp2": 120., "exp10": 35.}[function]
        normal = [.125, .25, .5, .75, 1., 1.25, 1.5, 2., 0., -0., -1., -2.,
                  -width, width, from_bits(1), -from_bits(1)]
        normal += [width * i/16 for i in range(-15, 16)]
        while len(normal) < NORMAL:
            normal.append(rng.uniform(-width, width))
        thresholds = {"exp": [-103.972077, -87.336545, 88.376266, 88.722839],
                      "exp2": [-150., -126., 127.5, 128.],
                      "exp10": [-45.154499, -37.929779, 38.381324, 38.531839]}[function]
        edge = []
        for threshold in thresholds:
            b = bits(fp32(threshold))
            edge += [from_bits(b-2), from_bits(b-1), from_bits(b), from_bits(b+1), from_bits(b+2)]
        edge += [-1000., 1000., -200., 200., -160., 160., -104., 104., -90., 90., -40., 40.]
    # Shuffle ordinary inputs reproducibly; vector lanes cover the same set as scalar calls.
    normal = [fp32(x) for x in normal[:NORMAL]]
    rng.shuffle(normal)
    return normal, [fp32(x) for x in edge[:EDGE]]


def prepare():
    OUT.mkdir(exist_ok=True)
    manifest = {"seed": SEED, "normal_count": NORMAL, "edge_count": EDGE, "functions": {}}
    for function in FUNCTIONS:
        normal, edge = samples(function)
        manifest["functions"][function] = {"normal": normal, "edge": edge}
        for group, values in (("all", normal+edge), ("normal", normal)):
            directory = OUT / "inputs" / function / group / "data"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "input.txt").write_text("".join(f"{x:.9g}\n" for x in values))
    (OUT / "inputs.json").write_text(json.dumps(manifest, indent=2))


def values(path):
    return [float(line.strip()) for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith(("T", "#"))]


def stop_simulator(process):
    # Vendor loaders may create their own process groups. Resolve descendants,
    # then stop only this simulator after complete outputs and graph completion.
    pairs = [tuple(map(int, line.split())) for line in
             subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True).splitlines()]
    descendants = [process.pid]
    for parent in descendants:
        descendants.extend(pid for pid, ppid in pairs if ppid == parent and pid not in descendants)
    for pid in reversed(descendants):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    process.wait(timeout=30)


def run_one(function, implementation):
    scalar = implementation in ("scalar1", "empty1")
    group = "normal" if implementation == "unsafe" else "all"
    count = NORMAL if group == "normal" else NORMAL+EDGE
    iterations = count if scalar else count//8
    expected = iterations * (2 if scalar else 9)
    directory = OUT / f"{function}_{implementation}"
    directory.mkdir(exist_ok=True)
    for name, target in (("src", ROOT / "src"), ("data", OUT / "inputs" / function / group / "data")):
        link = directory / name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    archive = directory / "libadf.a"
    if not archive.exists():
        print(f"Building {function}/{implementation}", flush=True)
        with (directory / "build.log").open("w") as log:
            subprocess.run(["aiecompiler", "--target=hw", f"--platform={PLATFORM}",
                f"--include={ROOT / 'src'}",
                f"--Xpreproc=-DBENCH_IMPL={IMPLEMENTATIONS[implementation]} -DBENCH_FUNC={FUNCTIONS[function]} -DBENCH_ITERATIONS={iterations}",
                "--workdir=Work", "--output-archive=libadf.a", "--stacksize=4096",
                "--heapsize=2048", "--xlopt=1", "--verbose", "src/graph.cpp"],
                cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
    simlog = directory / "sim.log"
    output = directory / "sim/data/output.txt"
    if not (output.exists() and len(values(output)) == expected and simlog.exists()
            and "core(s) are done executing" in simlog.read_text()):
        print(f"Simulating {function}/{implementation}: {iterations} calls", flush=True)
        with simlog.open("w") as log:
            process = subprocess.Popen(["aiesimulator", "--pkg-dir=Work", "--output-dir=sim",
                                       "--simulation-cycle-timeout=10000000"], cwd=directory,
                                       stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 3600
            while process.poll() is None:
                if ("core(s) are done executing" in simlog.read_text() and output.exists()
                        and len(values(output)) == expected):
                    stop_simulator(process)
                    break
                if time.monotonic() > deadline:
                    stop_simulator(process)
                    raise RuntimeError(f"Simulation deadline: {function}/{implementation}")
                time.sleep(3)
    if len(values(output)) != expected or "core(s) are done executing" not in simlog.read_text():
        raise RuntimeError(f"Incomplete simulation: {function}/{implementation}")
    print(f"Completed {function}/{implementation}", flush=True)


def percentile(xs, p):
    # Nearest rank: observed integer CC, no interpolated pseudo-measurement.
    return sorted(xs)[max(0, math.ceil(p*len(xs))-1)]


def reference(function, x):
    if function.startswith("log"):
        if x == 0:
            return -math.inf
        if x < 0:
            return math.nan
        return {"log": math.log, "log2": math.log2, "log10": math.log10}[function](x)
    if function == "inv":
        return math.copysign(math.inf, x) if x == 0 else 1/x
    try:
        return {"exp": math.exp, "exp2": lambda t: 2**t, "exp10": lambda t: 10**t}[function](x)
    except OverflowError:
        return math.inf


def summarize():
    manifest = json.loads((OUT / "inputs.json").read_text())
    baselines = {}
    boundaries, detailed, summary = [], [], []
    jobs = [("inv", "empty"), ("inv", "empty1")] + [(f, i) for f in FUNCTIONS for i in ("safe", "unsafe", "scalar1")]
    for function, implementation in jobs:
        directory = OUT / f"{function}_{implementation}"
        scalar = implementation in ("scalar1", "empty1")
        group = "normal" if implementation == "unsafe" else "all"
        inputs = manifest["functions"][function]["normal"] + ([] if group == "normal" else manifest["functions"][function]["edge"])
        width = 1 if scalar else 8
        output = values(directory / "sim/data/output.txt")
        assert len(output) == len(inputs)//width*(width+1)
        raw = output[width::width+1]
        assert all(math.isfinite(c) and c == int(c) and c > 0 for c in raw)
        listing = list((directory / "Work/aie").glob("*/Release/*.lst"))
        listing = [p for p in listing if p.name == p.parent.parent.name+".lst"]
        assert len(listing) == 1
        lines = listing[0].read_text().splitlines()
        counters = [j for j, line in enumerate(lines) if "MOV c0, cntr" in line]
        assert len(counters) == 2
        start, stop = counters
        pattern = r"\bLDA r\d+, \[p\d+\], m\d+, cyc0" if scalar else r"VLDA .*\[p\d+\].*cyc0"
        loads = [j for j in range(max(0, start-50), start) if re.search(pattern, lines[j])]
        assert len(loads) == 1
        boundaries.append((function, implementation, *(int(lines[j].split()[0]) for j in (loads[0], start, stop)), str(listing[0].relative_to(ROOT))))
        if implementation in ("empty", "empty1"):
            assert len(set(raw)) == 1
            assert [fp32(v) for j in range(0, len(output), width+1) for v in output[j:j+width]] == inputs
            baselines[width] = int(raw[0])
            continue
        counts = {"normal": [], "edge": []}
        smoke_failures = 0
        for invocation, c in enumerate(raw):
            xs = inputs[invocation*width:(invocation+1)*width]
            ys = output[invocation*(width+1):invocation*(width+1)+width]
            category = "normal" if invocation*width < NORMAL else "edge"
            cc = int(c)-baselines[width]
            counts[category].append(cc)
            for lane, (x, y) in enumerate(zip(xs, ys)):
                ref = reference(function, x)
                absolute = 0. if function == "inv" or function.startswith("exp") else 2e-6
                smoke = math.isclose(y, ref, rel_tol=3e-5, abs_tol=absolute)
                if category == "normal" and not smoke:
                    smoke_failures += 1
                detailed.append((function, implementation, category, invocation, lane, f"0x{bits(x):08x}", x, y, int(c), baselines[width], cc, cc/width, smoke if category == "normal" else "not_accuracy_checked"))
        if smoke_failures:
            raise ValueError(f"{function}/{implementation}: {smoke_failures} ordinary-output smoke failures")
        for category, cc in counts.items():
            if not cc:
                continue
            summary.append((function, implementation, category, width, len(cc), min(cc), percentile(cc, .5), percentile(cc, .95), max(cc), min(cc)/width, percentile(cc, .5)/width, percentile(cc, .95)/width, max(cc)/width))
    for filename, header, rows in (
        ("summary.csv", ("function", "implementation", "input_group", "elements_per_call", "calls", "min_cc", "median_cc", "p95_cc", "max_cc", "min_cc_per_element", "median_cc_per_element", "p95_cc_per_element", "max_cc_per_element"), summary),
        ("measurements.csv", ("function", "implementation", "input_group", "invocation", "lane", "input_bits", "input", "output", "raw_cc", "empty_cc", "adjusted_cc", "cc_per_element", "smoke_pass"), detailed),
        ("boundaries.csv", ("function", "implementation", "input_load_address", "start_counter_address", "stop_counter_address", "listing"), boundaries)):
        with (OUT / filename).open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(header)
            writer.writerows(rows)
    table = ["| Primitive | Safe CC range (8 el) | Safe CC/el range | Unsafe CC range (8 el) | Unsafe CC/el range | Scalar CC range (1 el) = CC/el |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for function in FUNCTIONS:
        row = {r[1]: r for r in summary if r[0] == function and r[2] == "normal"}
        cells = []
        for implementation in ("safe", "unsafe"):
            r = row[implementation]
            cells += [f"{r[5]}–{r[8]}", f"{r[9]:g}–{r[12]:g}"]
        r = row["scalar1"]
        table.append(f"| {function} | " + " | ".join(cells+[f"{r[5]}–{r[8]}"]) + " |")
    edge_table = ["| Primitive | Safe CC range (8 el) | Scalar CC range (1 el) |",
                  "| --- | ---: | ---: |"]
    for function in FUNCTIONS:
        row = {r[1]: r for r in summary if r[0] == function and r[2] == "edge"}
        edge_table.append(f"| {function} | {row['safe'][5]}–{row['safe'][8]} | {row['scalar1'][5]}–{row['scalar1'][8]} |")
    scalar_table = ["| Primitive | Min CC | Median CC | P95 CC | Max CC |",
                    "| --- | ---: | ---: | ---: | ---: |"]
    for function in FUNCTIONS:
        r = next(r for r in summary if r[0] == function and r[1] == "scalar1" and r[2] == "normal")
        scalar_table.append(f"| {function} | {r[5]} | {r[6]} | {r[7]} | {r[8]} |")
    report = f"""# Sampled primitive latency ranges on first-generation AIE

Vitis 2022.2.2; VCK5000; --target=hw --xlopt=1; cycle-accurate AIE simulation.
FP32 inputs and arithmetic. {NORMAL} ordinary samples/function, seed {SEED}.
DAIE calls process eight lanes (32 calls); scalar calls process one element
(256 calls) using precisely the same ordinary inputs. Vectors group consecutive
inputs from the deterministically shuffled list. Scalar is the supplied runtime
libm, not a scalar translation of DAIE's approximation.

## Ordinary-input sampled ranges

""" + "\n".join(table) + f"""

All counts subtract measured empty instrumentation overhead: {baselines[8]}
cycles/vector call and {baselines[1]} cycles/scalar call. Raw counts are retained.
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

""" + "\n".join(scalar_table) + """

## Finite edge-case inputs (reported separately)

""" + "\n".join(edge_table) + """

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
"""
    (ROOT / "LATENCY_RANGES.md").write_text(report)
    print("\n".join(table), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "summarize", "prepare"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.action == "summarize":
        summarize()
        return
    prepare()
    if args.action == "prepare":
        return
    jobs = [("inv", "empty"), ("inv", "empty1")] + [(f, i) for f in FUNCTIONS for i in ("safe", "unsafe", "scalar1")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, *job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    summarize()


if __name__ == "__main__":
    main()
