#ifndef DAIE_H
#define DAIE_H

#include <immintrin.h>

#define DAIE_VECTOR_SIZE 16u

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

__m512 daie_floor(__m512 x);
__m512 daie_ceil(__m512 x);
__m512 daie_round(__m512 x);

__m512 daie_inv(__m512 x);
__m512 daie_inv_unsafe(__m512 x);
__m512 daie_div_unsafe(__m512 a, __m512 b);
__m512 daie_div(__m512 a, __m512 b);

__m512 daie_log2_unsafe(__m512 x);
__m512 daie_log2(__m512 x);
__m512 daie_ln(__m512 x);
__m512 daie_log10(__m512 x);

__m512 daie_exp2_finite_core(__m512 x);
__m512 daie_exp2_unsafe(__m512 x);
__m512 daie_exp2(__m512 x);
__m512 daie_exp_unsafe(__m512 x);
__m512 daie_exp(__m512 x);
__m512 daie_exp10(__m512 x);
__m512 daie_pow(__m512 base, __m512 exp);

__m512 daie_sigmoid_unsafe(__m512 x);
__m512 daie_softplus_unsafe(__m512 x);
__m512 daie_elu_unsafe(__m512 x);
__m512 sdaie_elu_unsafe(__m512 x);

#endif
