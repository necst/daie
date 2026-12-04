"""Compare one CPU column to the printed cells in DAIE_HPCA (11)."""
import csv
import sys
from decimal import Decimal

reference, host, prefix, *functions = sys.argv[1:]
isa = {"arm": "neon", "avx512": "avx512"}[host]


def measurements(filename):
    indexed = {}
    with open(prefix + filename, newline="") as source:
        for row in csv.DictReader(source):
            if row["precision"] != "fp32" or row["isa"] != isa:
                continue
            if int(row["total_values"]) != 2**32:
                continue
            key = (row["function"], row["library"], row["variant"])
            if key in indexed:
                raise ValueError(f"Duplicate measurement for {key} in {filename}")
            indexed[key] = row
    return indexed


accuracy = measurements("accuracy.csv")
timing = measurements("throughput.csv")
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow("row paper_mean_ULP measured_mean_ULP paper_max_ULP measured_max_ULP "
                "paper_ns_per_vec measured_ns_per_vec timing_delta_pct accuracy_status".split())
failed = False
with open(reference, newline="") as source:
    for cell in csv.DictReader(source):
        if cell["host"] != host or cell["function"] not in functions:
            continue
        key = (cell["function"], cell["library"], cell["variant"])
        mean = maximum = ns = delta = ""
        status = "MISSING"
        if key in accuracy and key in timing:
            mean = format(Decimal(accuracy[key]["mean_ulp_finite"]), ".4f")
            maximum = accuracy[key]["max_ulp"]
            measured = 1e9 / float(timing[key]["vectors_per_s"])
            ns = f"{measured:.2f}"
            delta = f"{100 * (measured / float(cell['ns']) - 1):+.2f}"
            status = "MATCH" if (mean, maximum) == (cell["mean"], cell["max"]) else "DIFF"
        failed |= status != "MATCH"
        output.writerow([cell["row"], cell["mean"], mean, cell["max"], maximum,
                         cell["ns"], ns, delta, status])
sys.exit(int(failed))
