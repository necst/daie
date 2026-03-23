#ifndef DAIE_AIEML_BF16_H
#define DAIE_AIEML_BF16_H

#include <aie_api/aie.hpp>

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

// Bfloat16 MASKS
#define SIGN_MASK_BF16 0x8000
#define EXP_MASK_BF16 0x7F80
#define MANT_MASK_BF16 0x007F

// Bfloat16 Special Values (16-bit)
#define INF_BF16         0x7F80
#define NEG_INF_BF16     0xFF80
#define NAN_BF16         0x7FC0
#define MAX_BF16         0x7F7F
#define MIN_BF16         0x0080
#define MAX_NEG_BF16     0xFF7F

struct Bf16Classify32 {
    aie::mask<32> nan_mask;
    aie::mask<32> pos_inf_mask;
    aie::mask<32> neg_inf_mask;
    aie::mask<32> neg_mask;
    aie::mask<32> zero_mask;
    aie::mask<32> subnormal_mask;
    aie::vector<int16_t, 32> bits;
    aie::vector<int16_t, 32> abs_bits;
};

inline Bf16Classify32 classify_bf16(aie::vector<bfloat16, 32> x);
inline aie::mask<32> is_nan(aie::vector<bfloat16, 32> x);
inline aie::mask<32> is_inf(aie::vector<bfloat16, 32> x);
inline aie::mask<32> is_inf_neg(aie::vector<bfloat16, 32> x);
inline aie::mask<32> is_positive(aie::vector<bfloat16, 32> x);
inline aie::mask<32> underflow(aie::vector<bfloat16, 32> x);
inline aie::mask<32> overflow(aie::vector<bfloat16, 32> x);

inline aie::vector<bfloat16, 32> inv_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> inv_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a,
                                                aie::vector<bfloat16, 32> b);

inline aie::vector<bfloat16, 32> log2_finite_core_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> ln_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> log10_aie2_bf16(aie::vector<bfloat16, 32> x);

inline aie::vector<bfloat16, 32> floor_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> ceil_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> round_aie2_bf16(aie::vector<bfloat16, 32> x);

inline aie::vector<bfloat16, 32> exp2_finite_core_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp2_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp_aie2_bf16(aie::vector<bfloat16, 32> x);
inline aie::vector<bfloat16, 32> exp10_aie2_bf16(aie::vector<bfloat16, 32> x);

inline aie::vector<bfloat16, 32> pow_aie2_bf16(aie::vector<bfloat16, 32> base,
                                                aie::vector<bfloat16, 32> exp);

#endif
