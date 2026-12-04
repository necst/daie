#!/usr/bin/env python3
"""Convert math3_test CSVs to DAIE CPU accuracy-test style CSVs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import socket
import struct
from collections import defaultdict
from pathlib import Path


ACC_HEADER = [
    "machine",
    "isa",
    "precision",
    "vector_lanes",
    "function",
    "reference",
    "implementation",
    "library",
    "variant",
    "total_values",
    "finite_pairs",
    "exact_bit_matches",
    "exact_value_matches",
    "class_mismatches",
    "finite_unequal",
    "finite_sign_mismatches",
    "nan_payload_mismatches",
    "zero_sign_mismatches",
    "inf_sign_mismatches",
    "mean_ulp_finite",
    "max_ulp",
    "mean_bf16_ulp_finite",
    "max_bf16_ulp",
    "worst_input_bits",
    "worst_candidate_bits",
    "worst_reference_bits",
]

TPUT_HEADER = [
    "machine",
    "isa",
    "precision",
    "vector_lanes",
    "workload",
    "function",
    "implementation",
    "library",
    "variant",
    "total_values",
    "vectors",
    "seconds",
    "vectors_per_s",
    "elements_per_s",
    "checksum",
]

CLASS_NEG_INF = 0
CLASS_NEG_FINITE = 1
CLASS_NEG_ZERO = 2
CLASS_POS_ZERO = 3
CLASS_POS_FINITE = 4
CLASS_POS_INF = 5
CLASS_NAN = 6

IMPL_META = {
    "default": ("aie_api", "default"),
    "daie_unsafe": ("daie", "unsafe"),
    "daie": ("daie", "safe"),
}

IMPL_NAME = {
    ("default", "inv"): "aie::inv",
    ("default", "log2"): "default_log2_passthrough",
    ("default", "ln"): "default_ln_passthrough",
    ("default", "log10"): "default_log10_passthrough",
    ("default", "exp2"): "exp_default",
    ("default", "exp_e"): "exp_default_e",
    ("default", "exp10"): "exp10_default_composed",
    ("daie_unsafe", "inv"): "inv_aie2_bf16_unsafe",
    ("daie_unsafe", "log2"): "log2_aie2_bf16_unsafe",
    ("daie_unsafe", "ln"): "log2_aie2_bf16_unsafe*ln2",
    ("daie_unsafe", "log10"): "log2_aie2_bf16_unsafe*log10(2)",
    ("daie_unsafe", "exp2"): "exp2_aie2_bf16_unsafe",
    ("daie_unsafe", "exp_e"): "exp_aie2_bf16_unsafe",
    ("daie_unsafe", "exp10"): "exp2_aie2_bf16_unsafe(x*log2(10))",
    ("daie", "inv"): "inv_aie2_bf16",
    ("daie", "log2"): "log2_aie2_bf16",
    ("daie", "ln"): "ln_aie2_bf16",
    ("daie", "log10"): "log10_aie2_bf16",
    ("daie", "exp2"): "exp2_aie2_bf16",
    ("daie", "exp_e"): "exp_aie2_bf16",
    ("daie", "exp10"): "exp10_aie2_bf16",
}

REF_NAME = {
    "inv": "scalar 1.0f/x rounded to bf16",
    "log2": "scalar log2f rounded to bf16",
    "ln": "scalar logf rounded to bf16",
    "log10": "scalar log10f rounded to bf16",
    "exp2": "scalar exp2f rounded to bf16",
    "exp_e": "scalar expf rounded to bf16",
    "exp10": "scalar 10^x rounded to bf16",
}

DAIE_FUNCTION_NAME = {
    "ln": "log",
    "exp_e": "exp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate math3_test output into DAIE accuracy_test-style CSVs."
    )
    parser.add_argument("--math3-results", default="math3_results.csv")
    parser.add_argument("--math3-errors", default="math3_error_details.csv")
    parser.add_argument("--accuracy", default="aie_accuracy.csv")
    parser.add_argument("--throughput", default="aie_throughput.csv")
    parser.add_argument("--machine", default="")
    parser.add_argument("--test", default="", help="Only convert this math3 test name.")
    parser.add_argument("--isa", default="aie")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--vector-lanes", type=int, default=32)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSVs instead of appending like DAIE/test_cpu.sh.",
    )
    return parser.parse_args()


def resolve_machine(override: str) -> str:
    if override:
        return override
    env = os.environ.get("DAIE_MACHINE")
    if env:
        return env
    return socket.gethostname().split(".", 1)[0] or "unknown"


def open_csv_for_append(path: Path, header: list[str], overwrite: bool):
    mode = "w" if overwrite else "a"
    needs_header = overwrite or not path.exists() or path.stat().st_size == 0
    handle = path.open(mode, newline="")
    writer = csv.writer(handle)
    if needs_header:
        writer.writerow(header)
    return handle, writer


def bf16_to_float(raw: int) -> float:
    bits = (raw & 0xFFFF) << 16
    return struct.unpack(">f", bits.to_bytes(4, "big"))[0]


def classify_bf16(raw: int) -> int:
    raw &= 0xFFFF
    sign = raw & 0x8000
    exp = raw & 0x7F80
    mant = raw & 0x007F
    if exp == 0x7F80:
        if mant:
            return CLASS_NAN
        return CLASS_NEG_INF if sign else CLASS_POS_INF
    if (raw & 0x7FFF) == 0:
        return CLASS_NEG_ZERO if sign else CLASS_POS_ZERO
    return CLASS_NEG_FINITE if sign else CLASS_POS_FINITE


def float_to_ordered_uint_from_bits(bits: int) -> int:
    return (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits ^ 0x80000000)


def fp32_ulp_diff_from_bf16_raw(a_raw: int, b_raw: int) -> int:
    a_bits = (a_raw & 0xFFFF) << 16
    b_bits = (b_raw & 0xFFFF) << 16
    oa = float_to_ordered_uint_from_bits(a_bits)
    ob = float_to_ordered_uint_from_bits(b_bits)
    return abs(oa - ob)


def bf16_ordered(raw: int) -> int:
    raw &= 0xFFFF
    return (~raw & 0xFFFF) if (raw & 0x8000) else (raw ^ 0x8000)


def bf16_ulp_diff(a_raw: int, b_raw: int) -> int:
    return abs(bf16_ordered(a_raw) - bf16_ordered(b_raw))


def exact_value_match(cand_raw: int, ref_raw: int, cand_class: int, ref_class: int) -> bool:
    if cand_class == CLASS_NAN or ref_class == CLASS_NAN:
        return False
    if cand_raw == ref_raw:
        return True
    if cand_class in (CLASS_NEG_ZERO, CLASS_POS_ZERO) and ref_class in (
        CLASS_NEG_ZERO,
        CLASS_POS_ZERO,
    ):
        return True
    return bf16_to_float(cand_raw) == bf16_to_float(ref_raw)


class Stats:
    def __init__(self) -> None:
        self.total = 0
        self.finite_pairs = 0
        self.exact_bit_matches = 0
        self.exact_value_matches = 0
        self.class_mismatches = 0
        self.finite_unequal = 0
        self.nan_payload_mismatches = 0
        self.zero_sign_mismatches = 0
        self.inf_sign_mismatches = 0
        self.finite_sign_mismatches = 0
        self.ulp_sum = 0
        self.bf16_ulp_sum = 0
        self.max_ulp = 0
        self.max_bf16_ulp = 0
        self.worst_input_bits = 0
        self.worst_candidate_bits = 0
        self.worst_reference_bits = 0

    def update(self, input_raw: int, cand_raw: int, ref_raw: int) -> None:
        self.total += 1
        cand_class = classify_bf16(cand_raw)
        ref_class = classify_bf16(ref_raw)

        if cand_raw == ref_raw:
            self.exact_bit_matches += 1
        if exact_value_match(cand_raw, ref_raw, cand_class, ref_class):
            self.exact_value_matches += 1

        if cand_class != ref_class:
            self.class_mismatches += 1
            return

        if cand_class == CLASS_NAN:
            if cand_raw != ref_raw:
                self.nan_payload_mismatches += 1
            return

        if cand_class in (CLASS_NEG_ZERO, CLASS_POS_ZERO):
            return

        if cand_class in (CLASS_NEG_INF, CLASS_POS_INF):
            return

        self.finite_pairs += 1
        if cand_raw != ref_raw:
            self.finite_unequal += 1
        if (cand_raw & 0x8000) != (ref_raw & 0x8000):
            self.finite_sign_mismatches += 1

        ulp = fp32_ulp_diff_from_bf16_raw(cand_raw, ref_raw)
        self.ulp_sum += ulp
        if ulp > self.max_ulp:
            self.max_ulp = ulp
            self.worst_input_bits = input_raw
            self.worst_candidate_bits = (cand_raw & 0xFFFF) << 16
            self.worst_reference_bits = (ref_raw & 0xFFFF) << 16

        bf16_ulp = bf16_ulp_diff(cand_raw, ref_raw)
        self.bf16_ulp_sum += bf16_ulp
        if bf16_ulp > self.max_bf16_ulp:
            self.max_bf16_ulp = bf16_ulp

    def row(self, machine: str, isa: str, precision: str, lanes: int, impl: str, op: str) -> list:
        library, variant = IMPL_META.get(impl, ("unknown", impl))
        reference = REF_NAME[op]
        if impl == "default" and op in ("log2", "ln", "log10"):
            reference = f"input passthrough (default {op} test)"
        mean_ulp = self.ulp_sum / self.finite_pairs if self.finite_pairs else 0.0
        mean_bf16_ulp = (
            self.bf16_ulp_sum / self.finite_pairs if self.finite_pairs else 0.0
        )
        return [
            machine,
            isa,
            precision,
            lanes,
            DAIE_FUNCTION_NAME.get(op, op),
            reference,
            IMPL_NAME.get((impl, op), impl),
            library,
            variant,
            self.total,
            self.finite_pairs,
            self.exact_bit_matches,
            self.exact_value_matches,
            self.class_mismatches,
            self.finite_unequal,
            self.finite_sign_mismatches,
            self.nan_payload_mismatches,
            self.zero_sign_mismatches,
            self.inf_sign_mismatches,
            f"{mean_ulp:.6f}",
            self.max_ulp,
            f"{mean_bf16_ulp:.6f}",
            self.max_bf16_ulp,
            f"0x{self.worst_input_bits:08x}",
            f"0x{self.worst_candidate_bits:08x}",
            f"0x{self.worst_reference_bits:08x}",
        ]


def aggregate_accuracy(path: Path, only_test: str) -> dict[tuple[str, str, str], Stats]:
    stats: dict[tuple[str, str, str], Stats] = defaultdict(Stats)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            test = row["test"]
            if only_test and test != only_test:
                continue
            key = (row["impl"], row["op"], test)
            stats[key].update(
                int(row["input_raw"]),
                int(row["output_raw"]),
                int(row["expected_raw"]),
            )
    return stats


def write_accuracy(args: argparse.Namespace, stats: dict[tuple[str, str, str], Stats]) -> None:
    machine = resolve_machine(args.machine)
    handle, writer = open_csv_for_append(Path(args.accuracy), ACC_HEADER, args.overwrite)
    with handle:
        for impl, op, _test in sorted(stats):
            writer.writerow(
                stats[(impl, op, _test)].row(
                    machine, args.isa, args.precision, args.vector_lanes, impl, op
                )
            )


def total_values_from_result(row: dict[str, str]) -> int:
    finite = int(float(row.get("finite_samples") or 0))
    special = int(float(row.get("special_samples") or 0))
    if finite or special:
        return finite + special
    return 0


def throughput_row(
    args: argparse.Namespace,
    machine: str,
    op: str,
    implementation: str,
    library: str,
    variant: str,
    total_values: int,
    avg_us: float,
) -> list:
    seconds = avg_us * 1e-6
    vectors = math.ceil(total_values / args.vector_lanes) if total_values else 0
    vectors_per_s = vectors / seconds if seconds > 0.0 else 0.0
    elements_per_s = total_values / seconds if seconds > 0.0 else 0.0
    return [
        machine,
        args.isa,
        args.precision,
        args.vector_lanes,
        "accuracy",
        DAIE_FUNCTION_NAME.get(op, op),
        implementation,
        library,
        variant,
        total_values,
        vectors,
        f"{seconds:.6f}",
        f"{vectors_per_s:.3f}",
        f"{elements_per_s:.3f}",
        "0x00000000",
    ]


def write_throughput(args: argparse.Namespace) -> None:
    machine = resolve_machine(args.machine)
    out_handle, writer = open_csv_for_append(
        Path(args.throughput), TPUT_HEADER, args.overwrite
    )
    seen_refs: set[tuple[str, str]] = set()
    with out_handle, Path(args.math3_results).open(newline="") as in_handle:
        reader = csv.DictReader(in_handle)
        for row in reader:
            test = row["test"]
            if args.test and test != args.test:
                continue
            impl = row["impl"]
            op = row["op"]
            total_values = total_values_from_result(row)
            library, variant = IMPL_META.get(impl, ("unknown", impl))
            writer.writerow(
                throughput_row(
                    args,
                    machine,
                    op,
                    IMPL_NAME.get((impl, op), impl),
                    library,
                    variant,
                    total_values,
                    float(row["avg_aie_us"]),
                )
            )
            ref_key = (op, test)
            if ref_key not in seen_refs:
                seen_refs.add(ref_key)
                writer.writerow(
                    throughput_row(
                        args,
                        machine,
                        op,
                        REF_NAME.get(op, "scalar reference"),
                        "libm",
                        "reference",
                        total_values,
                        float(row["avg_cpu_us"]),
                    )
                )


def main() -> int:
    args = parse_args()
    stats = aggregate_accuracy(Path(args.math3_errors), args.test)
    write_accuracy(args, stats)
    write_throughput(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
