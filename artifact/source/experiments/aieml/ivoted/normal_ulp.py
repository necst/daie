"""Summarize math3 errors over normal BF16 inputs and reference outputs."""

import csv
import sys
from collections import defaultdict
from pathlib import Path


def is_normal(raw):
    exponent = (int(raw) >> 7) & 0xFF
    return 0 < exponent < 0xFF


output = Path(sys.argv[1])
stats = defaultdict(lambda: [0, 0, 0, 0])
with (output / "math3_error_details.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        if not (is_normal(row["input_raw"]) and is_normal(row["expected_raw"])):
            continue
        values = stats[row["impl"], row["op"], row["test"]]
        ulp = int(row["ulp"])
        values[0] += 1
        values[1] += ulp
        values[2] = max(values[2], ulp)
        values[3] += not is_normal(row["output_raw"])

with (output / "normal_ulp.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("impl", "op", "test", "count", "mean_ulp", "max_ulp", "non_normal_device_outputs"))
    for key, (count, total, maximum, non_normal) in sorted(stats.items()):
        writer.writerow((*key, count, total / count, maximum, non_normal))
