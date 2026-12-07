# DAIE

DAIE is a vector math library with SIMD approximations for reciprocal,
logarithms, exponentials and related functions. This guide covers choosing a
backend, compiling it into a C program and using the vector API.

The reusable kernel headers and sources are in [`library/`](library/). The
[`artifact/`](artifact/) directory contains benchmark harnesses, paper
measurements and reproduction instructions; use its
[artifact README](artifact/README.md) for running the CPU test harnesses and
[AE guide](artifact/AE.md) to reproduce paper figures and tables.

## Choose a backend

Each backend is a separate implementation. Include the `DAIE.h` from the
backend you compile, and compile its matching `DAIE.c`; do not mix headers and
sources from different backends.

| Backend | Target and vector width | Status |
| --- | --- | --- |
| [`NEON_fp32`](library/NEON_fp32/) | Arm NEON FP32, 4 lanes | General Arm CPU backend |
| [`AVX512_fp32`](library/AVX512_fp32/) | x86 AVX-512 FP32, 16 lanes | x86 CPU backend; requires AVX-512F and FMA |
| [`NEON_bf16`](library/NEON_bf16/) | Arm NEON BF16, 4 lanes | Limited prototype: reciprocal, `log2` and `exp2` |
| [`AIE_fp32`](library/AIE_fp32/) | AMD/Xilinx AIE FP32, 8 lanes | Accelerator kernel; requires the AIE toolchain |
| [`AIEML_bf16`](library/AIEML_bf16/) | AMD/Xilinx AIE-ML BF16, 32 lanes | Accelerator kernel; requires the AIE-ML toolchain |
| [`AVX512_bf16`](library/AVX512_bf16/) | x86 AVX-512 BF16 | Placeholder; not implemented |

For regular CPU use, start with `NEON_fp32` on Arm or `AVX512_fp32` on a
compatible x86 host. The AIE backends are device kernels rather than drop-in
CPU implementations. Their build and execution setup is covered by the
[artifact guide](artifact/AE.md).

## Build and link

There is no install or package-manager step: compile the selected backend's
source and include its directory when building your application. For example,
on an Arm system:

```sh
cc -O3 -std=c11 -march=native \
  -Ilibrary/NEON_fp32 \
  -c library/NEON_fp32/DAIE.c -o DAIE.o
```

Or on an x86 system with AVX-512F and FMA:

```sh
cc -O3 -std=c11 -mavx512f -mfma \
  -Ilibrary/AVX512_fp32 \
  -c library/AVX512_fp32/DAIE.c -o DAIE.o
```

Compile the application with the same target flags and include directory, then
link it with `DAIE.o` (or compile `DAIE.c` and your application in one command).
The selected backend must match the processor and enabled compiler target
features. A compiler flag does not make unsupported hardware instructions
available on the host.

## Use the FP32 vector API

The FP32 backends expose the same main operations through `DAIE.h`. For
example, a program can process a full vector of positive values with `log2`:

```c
#include "DAIE.h"

void log2_block(const float *input, float *output) {
    daie_vec_f32 x = _mm512_loadu_ps(input);
    daie_vec_f32 y = daie_log2(x);
    _mm512_storeu_ps(output, y);
}
```

`daie_vec_f32` is the backend's native vector type. The load/store helpers
shown here are available in both FP32 headers; on NEON they map to NEON
operations despite the compatibility-style helper names. The vector width is
available as `DAIE_VECTOR_SIZE`. Handle any elements left over after processing
full vectors in your application.

The API includes rounding (`daie_floor`, `daie_ceil`, `daie_round`),
reciprocal/division (`daie_inv`, `daie_div`), logarithms (`daie_log2`,
`daie_ln`, `daie_log10`), exponentials (`daie_exp2`, `daie_exp`, `daie_exp10`),
and `daie_pow`. See the selected backend's `DAIE.h` for exact declarations;
for example, the [NEON FP32 header](library/NEON_fp32/DAIE.h) and
[AVX-512 FP32 header](library/AVX512_fp32/DAIE.h).

Prefer the safe variants such as `daie_log2` and `daie_exp2` when inputs may
include special values. The corresponding `_unsafe` variants skip some of
that handling and are intended only when your input domain satisfies their
preconditions. Check the backend implementation and validate the chosen
variant against your application's input range.

## BF16 and accelerator backends

BF16 and AIE interfaces are not interchangeable with the FP32 CPU API. They
use backend-specific vector types and function names. In particular,
`NEON_bf16` is a limited prototype, `AIEML_bf16` is for AIE-ML kernels, and
`AVX512_bf16` is not implemented. Check the relevant header and backend notes
before integrating one of these.

## Testing and paper reproduction

To run the repository's accuracy, throughput and softmax/entropy test
harnesses, see [artifact/README.md](artifact/README.md). Those scripts measure
the implementations; they are not required to build the library into your
own application. For the step-by-step reproduction of the paper's main
figures and tables, use [artifact/AE.md](artifact/AE.md).

## License and citation

DAIE is available under the [MIT License](LICENSE). Bundled third-party code
is covered by the license notices included with it.

If you use this work, please cite:

```bibtex
@inproceedings{daie2027brunetta,
  title = {DAIE: A Vectorized Math Library for XDNA},
  author = {Brunetta, Giacomo and Sorrentino, Giuseppe and Santambrogio, Francesco and Conficconi, Davide},
  booktitle = {2027 IEEE International Symposium on High Performance Computer Architecture (HPCA)},
  pages = {1-12},
  year = {2027},
  organization = {IEEE}
}
```
