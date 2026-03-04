// CONSTANTS
#ifndef DAIE_H
#define DAIE_H

#include <immintrin.h>

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

// INVERSE AND DIVISION APPROXIMATION USING POLYNOMIALS

__m512 vector_inv_avx512(__m512 x);

__m512 vector_div_avx512(__m512 a, __m512 b);

// LOGARITHM APPROXIMATION USING POLYNOMIALS

__m512 vector_log2_avx512(__m512 x);

__m512 vector_ln_avx512(__m512 x);

__m512 vector_log10_avx512(__m512 x);

// EXPONENTIAL APPROXIMATION USING POLYNOMIALS
__m512 vector_exp2_avx512(__m512 x);

__m512 vector_exp_avx512(__m512 x);

__m512 vector_exp10_avx512(__m512 x);

__m512 vector_pow_avx512(__m512 base, __m512 exp);

#endif
