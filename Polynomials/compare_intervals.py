"""Compare ULP bounds for log2 range reduction intervals:
   - Current notebook: [0.75, 1.5] (split at 1.5)
   - Literature:       [sqrt(2)/2, sqrt(2)] (split at sqrt(2))
"""
import numpy as np
import pandas as pd
from common import poly_eval, ulp_diff_c_style

SQRT2 = np.sqrt(2.0)
INV_SQRT2 = SQRT2 / 2.0

RANGE = range(2, 11)


def decompose_like_c(x):
    x = np.asarray(x, dtype=np.float32)
    sig, exp = np.frexp(x)
    m = sig * 2.0
    e = exp - 1
    return m, e


def fp32_values_1_to_2():
    mantissas = np.arange(0, 1 << 23, dtype=np.uint32)
    values = (mantissas | np.uint32(0x3F800000)).view(np.float32)
    return np.concatenate([values, np.array([np.float32(2.0)], dtype=np.float32)]).astype(np.float64)


def root_targets(x):
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    mask = x == 1.0
    y[mask] = 1.0 / np.log(2.0)
    y[~mask] = np.log2(x[~mask]) / (x[~mask] - 1.0)
    return y


def fit_l2_polynomial(x, y, deg, chunk_size=1_000_000):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lo = np.min(x)
    hi = np.max(x)
    center = 0.5 * (lo + hi)
    scale = 0.5 * (hi - lo)
    lhs = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    rhs = np.zeros(deg + 1, dtype=np.float64)
    for start in range(0, len(x), chunk_size):
        stop = min(start + chunk_size, len(x))
        t = (x[start:stop] - center) / scale
        vand = np.polynomial.chebyshev.chebvander(t, deg)
        lhs += vand.T @ vand
        rhs += vand.T @ y[start:stop]
    cheb_coeffs = np.linalg.solve(lhs, rhs)
    cheb_poly = np.polynomial.Chebyshev(cheb_coeffs)
    poly_t = cheb_poly.convert(kind=np.polynomial.Polynomial)
    t_of_x = np.polynomial.Polynomial([-center / scale, 1.0 / scale])
    coeffs = poly_t(t_of_x).coef
    cost = 0.0
    for start in range(0, len(x), chunk_size):
        stop = min(start + chunk_size, len(x))
        residual = poly_eval(x[start:stop], coeffs) - y[start:stop]
        cost += 0.5 * np.dot(residual, residual)
    return cost, coeffs


def make_training_set(split_threshold):
    """Generate (x_fit, y_fit, center) for the given split threshold.
    Polynomial is fit on (sig - center) for sig in reduced interval."""
    x_fp32 = fp32_values_1_to_2()
    sig = x_fp32.copy()
    mask = sig >= split_threshold
    sig[mask] *= 0.5
    lo, hi = np.min(sig), np.max(sig)
    center = 0.5 * (lo + hi)
    x_fit = sig - center
    y_fit = root_targets(sig)
    return x_fit, y_fit, center


def evaluator(coeffs, split_threshold, center):
    """Return callable that evaluates log2 via root+centered form."""
    def f(x):
        x = np.asarray(x, dtype=np.float32)
        sig, exp = decompose_like_c(x)
        mask = sig >= np.float32(split_threshold)
        if np.any(mask):
            sig = sig.copy()
            exp = exp.copy()
            sig[mask] *= 0.5
            exp[mask] += 1
        norm = sig - 1.0
        t = sig - center
        return (norm * poly_eval(t, coeffs)) + exp
    return f


def fit_all(split_threshold, label):
    x_fit, y_fit, center = make_training_set(split_threshold)
    print(f"\n[{label}] split={split_threshold:.6f}, center={center:.6f}, "
          f"sig range=[{np.min(x_fit)+center:.6f}, {np.max(x_fit)+center:.6f}]")
    fits = {}
    for deg in RANGE:
        cost, coeffs = fit_l2_polynomial(x_fit, y_fit, deg)
        fits[deg] = coeffs
    return fits, center


def evaluate(fits, split_threshold, center, label):
    x_eval = fp32_values_1_to_2()
    y_true = np.array(np.log2(np.array(x_eval, dtype=np.float32)), dtype=np.float32)
    rows = []
    for deg, coeffs in fits.items():
        f = evaluator(coeffs, split_threshold, center)
        y_hat = np.array(f(x_eval), dtype=np.float32)
        ulp = ulp_diff_c_style(y_hat, y_true).astype(np.float64)
        abs_err = np.abs(y_hat - y_true).astype(np.float64)
        rows.append({
            "interval": label,
            "degree": deg,
            "mean_ulp": float(np.mean(ulp)),
            "max_ulp": float(np.max(ulp)),
            "max_abs": float(np.max(abs_err)),
        })
    return pd.DataFrame(rows)


fits_15, center_15 = fit_all(1.5, "current  [0.75, 1.5]")
fits_lit, center_lit = fit_all(SQRT2, "literature [sqrt2/2, sqrt2]")

df_15 = evaluate(fits_15, 1.5, center_15, "current [0.75, 1.5]")
df_lit = evaluate(fits_lit, SQRT2, center_lit, "literature [sqrt2/2, sqrt2]")

print("\n=== ULP comparison on all fp32 values in [1, 2] ===\n")
merged = df_15.merge(df_lit, on="degree", suffixes=("_15", "_lit"))
out = merged[["degree",
              "mean_ulp_15", "mean_ulp_lit",
              "max_ulp_15", "max_ulp_lit",
              "max_abs_15", "max_abs_lit"]].copy()
out["mean_ulp_ratio (lit/cur)"] = out["mean_ulp_lit"] / out["mean_ulp_15"]
out["max_ulp_ratio (lit/cur)"] = out["max_ulp_lit"] / out["max_ulp_15"]
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(out.to_string(index=False))

print("\nLower max_ULP is better. Ratio < 1 means literature wins.")
