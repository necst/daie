#!/usr/bin/env python3
import argparse
import numpy as np
from scipy.optimize import least_squares


def ulp_diff_c_style(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ai = np.asarray(a, dtype=np.float32).view(np.int32).astype(np.int64)
    bi = np.asarray(b, dtype=np.float32).view(np.int32).astype(np.int64)
    return np.abs(ai - bi)


def my_ulp(x: np.ndarray) -> np.ndarray:
    return np.spacing(np.asarray(x, dtype=np.float32)).astype(np.float64)


def poly_eval_power(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    return np.polynomial.polynomial.polyval(x, coeffs)


def horner_float32(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    c32 = np.asarray(coeffs, dtype=np.float32)
    y = np.full_like(x32, c32[-1], dtype=np.float32)
    for c in c32[-2::-1]:
        y = np.float32(y * x32 + c)
    return y


def fit_shifted_poly(degree: int, x_learn: np.ndarray, y_learn: np.ndarray) -> np.ndarray:
    z_learn = x_learn - 1.5

    def residuals(coeffs: np.ndarray, z: np.ndarray, y: np.ndarray) -> np.ndarray:
        y_hat = poly_eval_power(z, coeffs)
        return (y_hat - y) / my_ulp(y)

    res = least_squares(
        residuals,
        x0=np.zeros(degree + 1, dtype=np.float64),
        args=(z_learn, y_learn),
        method="trf",
    )
    return res.x


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit 1/x on [1,2) with centered variable z=x-1.5")
    parser.add_argument("--degree", type=int, default=10)
    parser.add_argument("--learn-points", type=int, default=20000)
    parser.add_argument("--eval-points", type=int, default=50000)
    args = parser.parse_args()

    x_learn = np.linspace(1.0, 2.0, args.learn_points, endpoint=False, dtype=np.float64)
    y_learn = 1.0 / x_learn

    coeffs_z = fit_shifted_poly(args.degree, x_learn, y_learn)

    x_eval = np.linspace(1.0, 2.0, args.eval_points, endpoint=False, dtype=np.float64)
    y_true_f32 = np.asarray(1.0 / x_eval, dtype=np.float32)
    z_eval = x_eval - 1.5

    y_fit64_cast = np.asarray(poly_eval_power(z_eval, coeffs_z), dtype=np.float32)
    y_fit32 = horner_float32(z_eval, coeffs_z)

    ulp64 = ulp_diff_c_style(y_fit64_cast, y_true_f32).astype(np.float64)
    ulp32 = ulp_diff_c_style(y_fit32, y_true_f32).astype(np.float64)
    abs64 = np.abs(y_fit64_cast - y_true_f32).astype(np.float64)
    abs32 = np.abs(y_fit32 - y_true_f32).astype(np.float64)

    print(f"Degree {args.degree} shifted fit (z = x - 1.5)")
    print("Shifted-basis coefficients (for z^i):")
    for i, c in enumerate(coeffs_z):
        print(f"  Coeff z^{i}: {c:.18g}")

    print("\nEval stats on [1,2):")
    print(
        "  Float64-eval->f32   mean ULP={:.6f}, max ULP={:.0f}, mean abs={:.6e}, max abs={:.6e}".format(
            np.mean(ulp64), np.max(ulp64), np.mean(abs64), np.max(abs64)
        )
    )
    print(
        "  Float32 Horner      mean ULP={:.6f}, max ULP={:.0f}, mean abs={:.6e}, max abs={:.6e}".format(
            np.mean(ulp32), np.max(ulp32), np.mean(abs32), np.max(abs32)
        )
    )


if __name__ == "__main__":
    main()
