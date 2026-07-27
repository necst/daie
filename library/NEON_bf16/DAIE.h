#ifndef DAIE_NEON_BF16_H
#define DAIE_NEON_BF16_H

#include <arm_neon.h>
#include <stdint.h>

#define DAIE_BF16_VECTOR_SIZE 4u
#define DAIE_VECTOR_SIZE DAIE_BF16_VECTOR_SIZE
#define DAIE_PRECISION_BF16 1
#define DAIE_PRECISION_NAME "bf16"

typedef bfloat16x4_t __m512;

#define DAIE_BF16_SIGN_MASK ((uint16_t)0x8000u)
#define DAIE_BF16_EXP_MASK  ((uint16_t)0x7F80u)
#define DAIE_BF16_MANT_MASK ((uint16_t)0x007Fu)
#define DAIE_BF16_INF       ((uint16_t)0x7F80u)
#define DAIE_BF16_NEG_INF   ((uint16_t)0xFF80u)
#define DAIE_BF16_NAN       ((uint16_t)0x7FC0u)

bfloat16x4_t daie_bf16_load_f32(const float *p);
void daie_bf16_store_f32(float *p, bfloat16x4_t x);
void daie_bf16_store_bits(uint16_t *p, bfloat16x4_t x);

static inline __m512 _mm512_loadu_ps(const float *p) {
    return daie_bf16_load_f32(p);
}

static inline void _mm512_storeu_ps(float *p, __m512 x) {
    daie_bf16_store_f32(p, x);
}

bfloat16x4_t inv_neon_bf16_unsafe(bfloat16x4_t x);
bfloat16x4_t log2_neon_bf16_unsafe(bfloat16x4_t x);
bfloat16x4_t exp2_neon_bf16_unsafe(bfloat16x4_t x);

__m512 inv_avx512(__m512 x);
__m512 inv_avx512_unsafe(__m512 x);
__m512 log2_avx512(__m512 x);
__m512 log2_avx512_unsafe(__m512 x);
__m512 exp2_avx512(__m512 x);
__m512 exp2_avx512_unsafe(__m512 x);
__m512 exp_avx512(__m512 x);
__m512 exp_avx512_unsafe(__m512 x);

#endif
