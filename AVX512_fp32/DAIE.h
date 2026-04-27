#ifndef DAIE_H
#define DAIE_H

#include <immintrin.h>

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

__m512 floor_avx512(__m512 x);
__m512 ceil_avx512(__m512 x);
__m512 round_avx512(__m512 x);

__m512 inv_avx512(__m512 x);
__m512 inv_avx512_unsafe(__m512 x);
__m512 div_avx512_unsafe(__m512 a, __m512 b);
__m512 div_avx512(__m512 a, __m512 b);

__m512 log2_avx512_unsafe(__m512 x);
__m512 log2_avx512(__m512 x);
__m512 ln_avx512(__m512 x);
__m512 log10_avx512(__m512 x);

__m512 exp2_finite_core_avx512(__m512 x);
__m512 exp2_avx512_unsafe(__m512 x);
__m512 exp2_avx512(__m512 x);
__m512 exp_avx512_unsafe(__m512 x);
__m512 exp_avx512(__m512 x);
__m512 exp10_avx512(__m512 x);
__m512 pow_avx512(__m512 base, __m512 exp);

__m512 sigmoid_avx512_unsafe(__m512 x);
__m512 softplus_avx512_unsafe(__m512 x);
__m512 elu_avx512_unsafe(__m512 x);
__m512 selu_avx512_unsafe(__m512 x);

/* Backward-compatible AVX prototypes kept for existing call sites. */
__m512 vector_inv_avx512(__m512 x);
__m512 vector_div_avx512(__m512 a, __m512 b);
__m512 vector_log2_avx512(__m512 x);
__m512 vector_ln_avx512(__m512 x);
__m512 vector_log10_avx512(__m512 x);
__m512 vector_exp2_avx512(__m512 x);
__m512 vector_exp_avx512(__m512 x);
__m512 vector_exp10_avx512(__m512 x);
__m512 vector_pow_avx512(__m512 base, __m512 exp);

#endif
