import matplotlib.pyplot as plt
import numpy as np
import math
import pandas as pd
from scipy.optimize import curve_fit, minimize, least_squares

# polynomial evaluation (power basis, coeffs[0] + coeffs[1] x + ...)
def poly_eval(x, coeffs):
    return np.polynomial.polynomial.polyval(x, coeffs)

def ulp_np(x):
    return np.spacing(np.array(x, dtype=np.float32))

def ulp_diff_c_style(y_hat, y):
    a = np.asarray(y_hat, dtype=np.float32)
    b = np.asarray(y, dtype=np.float32)
    ai = a.view(np.int32).astype(np.int64)
    bi = b.view(np.int32).astype(np.int64)
    return np.abs(ai - bi)

def my_ulp(x):
    sig, exp = np.frexp(x)
    exp -= 127
    return 2.0 ** exp

def residuals_ulp(coeffs, x, y):
    y_hat = poly_eval(x, coeffs)
    return (y_hat - y) / my_ulp(y)

def check_nan_inf(x):
    assert np.sum(np.isnan(x) == True) == 0
    assert np.sum(np.abs(x) == np.inf) == 0