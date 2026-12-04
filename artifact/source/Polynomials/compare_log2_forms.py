#!/usr/bin/env python3
"""Compare log2 polynomial parameterizations without generating plot files."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


Array = np.ndarray
LOG2E = 1.0 / np.log(2.0)


def root_target(m: Array) -> Array:
    """Return log2(m) / (m - 1), using its analytic value at m = 1."""
    m = np.asarray(m, dtype=np.float64)
    result = np.empty_like(m)
    at_one = m == 1.0
    result[at_one] = LOG2E
    result[~at_one] = np.log2(m[~at_one]) / (m[~at_one] - 1.0)
    return result


def sleef_target(m: Array) -> Array:
    """Return log2(m) / r for r = (m - 1) / (m + 1)."""
    m = np.asarray(m, dtype=np.float64)
    r = sleef_r(m)
    result = np.empty_like(m)
    at_one = r == 0.0
    result[at_one] = 2.0 * LOG2E
    result[~at_one] = np.log2(m[~at_one]) / r[~at_one]
    return result


def sleef_r(m: Array) -> Array:
    return (m - 1.0) / (m + 1.0)


def naive_reconstruct(m: Array, polynomial: Array) -> Array:
    del m
    return polynomial


def root_reconstruct(m: Array, polynomial: Array) -> Array:
    return (m - 1.0) * polynomial


def sleef_reconstruct(m: Array, polynomial: Array) -> Array:
    return sleef_r(m) * polynomial


@dataclass(frozen=True)
class Form:
    name: str
    formula: str
    m_min: float
    m_max: float
    variable: Callable[[Array], Array]
    target: Callable[[Array], Array]
    reconstruct: Callable[[Array, Array], Array]


FORMS = (
    Form(
        name="naive",
        formula="log2(m) = P(m), m in [1, 2)",
        m_min=1.0,
        m_max=2.0,
        variable=lambda m: m,
        target=np.log2,
        reconstruct=naive_reconstruct,
    ),
    Form(
        name="root",
        formula="log2(m) = (m - 1) P(m), m in [1, 2)",
        m_min=1.0,
        m_max=2.0,
        variable=lambda m: m,
        target=root_target,
        reconstruct=root_reconstruct,
    ),
    Form(
        name="centered",
        formula="log2(m) = (m - 1) P(m - 1.125), m in [0.75, 1.5)",
        m_min=0.75,
        m_max=1.5,
        variable=lambda m: m - 1.125,
        target=root_target,
        reconstruct=root_reconstruct,
    ),
    Form(
        name="sleef",
        formula="log2(m) = r P(r^2), r = (m - 1) / (m + 1), m in [0.75, 1.5)",
        m_min=0.75,
        m_max=1.5,
        variable=lambda m: sleef_r(m) ** 2,
        target=sleef_target,
        reconstruct=sleef_reconstruct,
    ),
    Form(
        name="intel",
        formula="log2(m) = (m - 1) P(2m / 3 - 1), m in [0.75, 1.5)",
        m_min=0.75,
        m_max=1.5,
        variable=lambda m: (2.0 / 3.0) * m - 1.0,
        target=root_target,
        reconstruct=root_reconstruct,
    ),
)


def sample_domain(m_min: float, m_max: float, count: int) -> Array:
    """Create a uniform half-open grid and ensure the removable roots are sampled."""
    values = np.linspace(m_min, m_max, count, endpoint=False, dtype=np.float64)
    if m_min <= 1.0 < m_max:
        values[np.argmin(np.abs(values - 1.0))] = 1.0
    return values


def fit_polynomial(x: Array, y: Array, degree: int) -> Array:
    """Fit in a well-conditioned Chebyshev basis, then return power coefficients."""
    fit = np.polynomial.Chebyshev.fit(x, y, degree)
    return fit.convert(kind=np.polynomial.Polynomial).coef


def horner_fp32(x: Array, coefficients: Array) -> Array:
    x = np.asarray(x, dtype=np.float32)
    result = np.zeros_like(x)
    for coefficient in coefficients[::-1]:
        result = result * x + np.float32(coefficient)
    return result


def ordered_float_bits(values: Array) -> Array:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return np.where(bits & np.uint32(0x80000000), ~bits, bits | np.uint32(0x80000000)).astype(
        np.uint64
    )


def ulp_distance(a: Array, b: Array) -> Array:
    ordered_a = ordered_float_bits(a)
    ordered_b = ordered_float_bits(b)
    return np.maximum(ordered_a, ordered_b) - np.minimum(ordered_a, ordered_b)


def measure(form: Form, degree: int, train_m: Array, eval_m: Array) -> dict[str, float | int | str]:
    coefficients = fit_polynomial(form.variable(train_m), form.target(train_m), degree)

    target = form.target(eval_m)
    polynomial = np.polynomial.polynomial.polyval(form.variable(eval_m), coefficients)
    approximation = form.reconstruct(eval_m, polynomial)
    reference = np.log2(eval_m)

    m32 = eval_m.astype(np.float32)
    variable32 = form.variable(m32).astype(np.float32)
    polynomial32 = horner_fp32(variable32, coefficients)
    approximation32 = form.reconstruct(m32, polynomial32).astype(np.float32)
    reference32 = np.log2(m32).astype(np.float32)
    ulp_error = ulp_distance(approximation32, reference32)

    return {
        "form": form.name,
        "degree": degree,
        "max_target_abs_error": float(np.max(np.abs(polynomial - target))),
        "max_log2_abs_error": float(np.max(np.abs(approximation - reference))),
        "mean_log2_abs_error": float(np.mean(np.abs(approximation - reference))),
        "max_fp32_ulp": int(np.max(ulp_error)),
        "mean_fp32_ulp": float(np.mean(ulp_error)),
    }


def print_formulas() -> None:
    print("Forms")
    for form in FORMS:
        print(f"  {form.name:<8} {form.formula}")
    print()


def print_table(rows: list[dict[str, float | int | str]]) -> None:
    print(
        "form      degree  max target abs    max log2 abs      mean log2 abs"
        "     max fp32 ulp  mean fp32 ulp"
    )
    for row in rows:
        print(
            f"{row['form']:<8}  {row['degree']:>6}  "
            f"{row['max_target_abs_error']:>14.6e}  "
            f"{row['max_log2_abs_error']:>14.6e}  "
            f"{row['mean_log2_abs_error']:>17.6e}  "
            f"{row['max_fp32_ulp']:>12}  "
            f"{row['mean_fp32_ulp']:>13.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-degree", type=int, default=2)
    parser.add_argument("--max-degree", type=int, default=10)
    parser.add_argument("--train-samples", type=int, default=250_001)
    parser.add_argument("--eval-samples", type=int, default=1_000_001)
    parser.add_argument("--csv", type=Path, help="Write the comparison table to this CSV path.")
    args = parser.parse_args()
    if args.min_degree < 0 or args.max_degree < args.min_degree:
        parser.error("require 0 <= --min-degree <= --max-degree")
    if args.train_samples < 2 or args.eval_samples < 2:
        parser.error("--train-samples and --eval-samples must be at least 2")
    return args


def main() -> None:
    args = parse_args()
    print_formulas()

    rows: list[dict[str, float | int | str]] = []
    for form in FORMS:
        train_m = sample_domain(form.m_min, form.m_max, args.train_samples)
        eval_m = sample_domain(form.m_min, form.m_max, args.eval_samples)
        for degree in range(args.min_degree, args.max_degree + 1):
            rows.append(measure(form, degree, train_m, eval_m))

    print_table(rows)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
