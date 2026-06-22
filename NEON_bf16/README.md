# NEON BF16 prototype

This folder is a narrow Arm NEON BF16 prototype. It does not replace the
existing `NEON_fp32` implementation.

The public kernels take BF16 vectors, run BF16 bit-mask classification for the
safe variants, convert the normal computation path to FP32, evaluate a degree-2
DAIE polynomial, and round the final vector back to BF16.

The polynomial coefficients are the first three coefficients from the
`AIEML_bf16` Horner implementations for `inv`, `log2`, and `exp2`.

Build smoke test on an Arm target with BF16:

```sh
clang -O3 -Wall -Wextra -march=armv8.6-a+bf16 \
  NEON_bf16/test_neon_bf16.c NEON_bf16/DAIE.c \
  -o NEON_bf16/test_neon_bf16 -lm
./NEON_bf16/test_neon_bf16
```
