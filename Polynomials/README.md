# Polynomial Comparisons

Run the log2 form comparison from the repository root:

```sh
python3 Polynomials/compare_log2_forms.py
```

The script fits degrees 2 through 10 on uniform half-open grids and reports the
target approximation error, reconstructed `log2` error, and float32 ULP error.
It writes no artifacts unless `--csv PATH` is supplied.

The forms are:

- `naive`: `log2(m) = P(m)` for `m` in `[1, 2)`.
- `root`: `log2(m) = (m - 1) P(m)` for `m` in `[1, 2)`.
- `centered`: `log2(m) = (m - 1) P(m - 1.125)` for `m` in `[0.75, 1.5)`.
- `sleef`: `log2(m) = r P(r^2)`, where `r = (m - 1) / (m + 1)`, for `m` in
  `[0.75, 1.5)`.
- `intel`: `log2(m) = (m - 1) P(2m / 3 - 1)` for `m` in `[0.75, 1.5)`.

`intel` treats the requested `* 2 / 3 - 1` expression as the polynomial input,
while retaining `log2(m) / (m - 1)` as the fitted target.

`centered` and `intel` have equivalent approximation power in real arithmetic:
their inputs differ only by an affine transformation. Their float32 ULP results
can still differ because Horner evaluation rounds after every operation. The
`sleef` form instead uses the odd symmetry of the logarithm in its rational
coordinate, so it typically reaches a given error target at a lower degree.
