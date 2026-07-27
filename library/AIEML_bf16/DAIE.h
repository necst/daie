#ifndef DAIE_AIEML_BF16_H
#define DAIE_AIEML_BF16_H

#include <aie_api/aie.hpp>

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

// Bfloat16 MASKS
#define SIGN_MASK_BF16 ((int16_t)0x8000)
#define EXP_MASK_BF16 ((int16_t)0x7F80)
#define MANT_MASK_BF16 ((int16_t)0x007F)
#define ABS_MASK_BF16    ((int16_t)0x7FFF) 

// Bfloat16 Special Values (16-bit)
#define INF_BF16         ((int16_t)0x7F80)
#define NEG_INF_BF16     ((int16_t)0xFF80)
#define NAN_BF16         ((int16_t)0x7FC0)
#define MAX_BF16         ((int16_t)0x7F7F)
#define MIN_BF16         ((int16_t)0x0080)
#define MAX_NEG_BF16     ((int16_t)0xFF7F)

#define EXP_MASK_VEC  aie::broadcast<int16_t, 32>(EXP_MASK_BF16)
#define MANT_MASK_VEC aie::broadcast<int16_t, 32>(MANT_MASK_BF16)
#define SIGN_MASK_VEC aie::broadcast<int16_t, 32>(SIGN_MASK_BF16)
#define ABS_MASK_VEC  aie::broadcast<int16_t, 32>(ABS_MASK_BF16)

#define ZERO_VEC    aie::broadcast<int16_t, 32>((int16_t)0)
#define INF_VEC     aie::broadcast<int16_t, 32>(INF_BF16)
#define NEG_INF_VEC aie::broadcast<int16_t, 32>(NEG_INF_BF16)
#define MAX_VEC     aie::broadcast<int16_t, 32>(MAX_BF16)
#define MAX_NEG_VEC aie::broadcast<int16_t, 32>(MAX_NEG_BF16)
#define MIN_VEC     aie::broadcast<int16_t, 32>(MIN_BF16)

// Floor, Ceil, Round
inline aie::vector<bfloat16, 32> floor_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> ceil_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> round_aie2_bf16(aie::vector<bfloat16, 32> x);

// Inverse and divisiion
inline aie::vector<bfloat16, 32> inv_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> inv_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> div_aie2_bf16_unsafe(aie::vector<bfloat16, 32> a,
                                                       aie::vector<bfloat16, 32> b);
inline aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a,
                                                aie::vector<bfloat16, 32> b);

// Logarithms
inline aie::vector<bfloat16, 32> log2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> ln_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> log10_aie2_bf16(aie::vector<bfloat16, 32> x);

// Exponentials and Powers
inline aie::vector<bfloat16, 32> exp2_finite_core_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp2_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp10_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> pow_aie2_bf16(aie::vector<bfloat16, 32> base,
                                                aie::vector<bfloat16, 32> exp);

// ML
inline aie::vector<bfloat16, 32> sigmoid_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> softplus_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> elu_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> selu_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);

#endif
