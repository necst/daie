#ifndef DAIE_AIE_FP32_H
#define DAIE_AIE_FP32_H

#include <aie_api/aie.hpp>

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

// API names are kept for compatibility with the existing callers even though
// this backend now operates on fp32 vectors.

// FP32 masks.
#define SIGN_MASK_FP32 ((int32_t)0x80000000u)
#define EXP_MASK_FP32 ((int32_t)0x7F800000u)
#define MANT_MASK_FP32 ((int32_t)0x007FFFFFu)
#define ABS_MASK_FP32 ((int32_t)0x7FFFFFFFu)

// FP32 special values.
#define INF_FP32 ((int32_t)0x7F800000u)
#define NEG_INF_FP32 ((int32_t)0xFF800000u)
#define NAN_FP32 ((int32_t)0x7FC00000u)
#define MAX_FP32 ((int32_t)0x7F7FFFFFu)
#define MIN_NORM_FP32 ((int32_t)0x00800000u)
#define MAX_NEG_FP32 ((int32_t)0xFF7FFFFFu)

#define EXP_MASK_VEC aie::broadcast<int32_t, 8>(EXP_MASK_FP32)
#define MANT_MASK_VEC aie::broadcast<int32_t, 8>(MANT_MASK_FP32)
#define SIGN_MASK_VEC aie::broadcast<int32_t, 8>(SIGN_MASK_FP32)
#define ABS_MASK_VEC aie::broadcast<int32_t, 8>(ABS_MASK_FP32)

#define ZERO_VEC aie::broadcast<int32_t, 8>((int32_t)0)
#define INF_VEC aie::broadcast<int32_t, 8>(INF_FP32)
#define NEG_INF_VEC aie::broadcast<int32_t, 8>(NEG_INF_FP32)
#define MAX_VEC aie::broadcast<int32_t, 8>(MAX_FP32)
#define MAX_NEG_VEC aie::broadcast<int32_t, 8>(MAX_NEG_FP32)
#define MIN_VEC aie::broadcast<int32_t, 8>(MIN_NORM_FP32)

inline aie::mask<8> underflow(aie::vector<float, 8> x);
inline aie::mask<8> overflow(aie::vector<float, 8> x);

inline aie::vector<float, 8> inv_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> inv_aie2_bf16_unsafe(aie::vector<float, 8> x);
inline aie::vector<float, 8> div_aie2_bf16(aie::vector<float, 8> a,
                                           aie::vector<float, 8> b);

inline aie::vector<float, 8> log2_aie2_bf16_unsafe(aie::vector<float, 8> x);
inline aie::vector<float, 8> log2_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> ln_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> log10_aie2_bf16(aie::vector<float, 8> x);

inline aie::vector<float, 8> floor_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> ceil_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> round_aie2_bf16(aie::vector<float, 8> x);

inline aie::vector<float, 8> exp2_finite_core_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> exp2_aie2_bf16_unsafe(aie::vector<float, 8> x);
inline aie::vector<float, 8> exp2_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> exp_aie2_bf16_unsafe(aie::vector<float, 8> x);
inline aie::vector<float, 8> exp_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> exp10_aie2_bf16(aie::vector<float, 8> x);

inline aie::vector<float, 8> pow_aie2_bf16(aie::vector<float, 8> base,
                                           aie::vector<float, 8> exp);

#endif
