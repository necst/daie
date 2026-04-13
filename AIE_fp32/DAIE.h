#include <aie_api/aie.hpp>

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

//TODO UPDATE ALL TO FP32

// Bfloat16 MASKS
#define SIGN_MASK_BF16 ((int16_t)0x8000)
#define EXP_MASK_BF16 ((int16_t)0x7F80)
#define MANT_MASK_BF16 ((int16_t)0x007F)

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
#define ABS_MASK_VEC  aie::broadcast<int16_t, 32>((int16_t)0x7FFF)

#define ZERO_VEC    aie::broadcast<int16_t, 32>((int16_t)0)
#define INF_VEC     aie::broadcast<int16_t, 32>(INF_BF16)
#define NEG_INF_VEC aie::broadcast<int16_t, 32>(NEG_INF_BF16)
#define MAX_VEC     aie::broadcast<int16_t, 32>(MAX_BF16)
#define MAX_NEG_VEC aie::broadcast<int16_t, 32>(MAX_NEG_BF16)
#define MIN_VEC     aie::broadcast<int16_t, 32>(MIN_BF16)

inline aie::mask<32> underflow(aie::vector<float, 8> x);
inline aie::mask<32> overflow(aie::vector<float, 8> x);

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
inline aie::vector<float, 8> exp_aie2_bf16(aie::vector<float, 8> x);
inline aie::vector<float, 8> exp10_aie2_bf16(aie::vector<float, 8> x);

inline aie::vector<float, 8> pow_aie2_bf16(aie::vector<float, 8> base,
                                                aie::vector<float, 8> exp);

#endif
