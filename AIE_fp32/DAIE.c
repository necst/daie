#include "DAIE.h"

// ============================================================
// HELPERS
// ============================================================

template<typename T>
inline int32_t scalar_as_int32(T v) {
    static_assert(sizeof(T) == sizeof(int32_t));
    return __builtin_bit_cast(int32_t, v);
}

template<typename T>
inline aie::vector<int32_t, 8> as_int32(aie::vector<T, 8> v) {
    if constexpr (std::is_same_v<T, int32_t>) {
        return v;
    } else {
        return aie::vector_cast<int32_t>(v);
    }
}

// ============================================================
// FAST BIT OPS (INT DOMAIN ONLY)
// ============================================================

inline aie::vector<int32_t, 8> get_exp_bits_i(aie::vector<int32_t,8> xi) {
    return aie::downshift(aie::bit_and(xi, EXP_MASK_VEC), 7);
}

inline aie::vector<int32_t, 8> get_exp_i(aie::vector<int32_t,8> xi) {
    return aie::sub(get_exp_bits_i(xi), (int32_t)127);
}

inline aie::vector<int32_t, 8> get_mant_i(aie::vector<int32_t,8> xi) {
    aie::vector<int32_t,8> x_0exp = aie::bit_and(xi, MANT_MASK_VEC); //0.m
    return x_0exp;
}

inline aie::vector<bfloat16, 8> get_mant(aie::vector<int32_t,8> xi) {
    aie::vector<int32_t,8> x_0exp = aie::bit_and(xi, MANT_MASK_VEC); //0.m
    aie::vector<int32_t,8> x_1exp = aie::bit_or(x_0exp, aie::broadcast<int32_t,8>(0x3F800000)); //1.m
    return aie::vector_cast<bfloat16>(x_1exp);
}

inline aie::vector<int32_t, 8> get_sign_i(aie::vector<int32_t,8> xi) {
    return aie::bit_and(xi, SIGN_MASK_VEC);
}

inline aie::vector<int32_t, 8> get_abs_i(aie::vector<int32_t,8> xi) {
    return aie::bit_and(xi, ABS_MASK_VEC);
}

// ============================================================
// MASKS
// ============================================================

inline aie::mask<8> is_zero_i(aie::vector<int32_t,8> xi) {
    return aie::eq(get_abs_i(xi), ZERO_VEC);
}

inline aie::mask<8> is_nan_i(aie::vector<int32_t,8> xi) {
    auto exp_mask  = aie::eq(get_exp_bits_i(xi), (int32_t)0x00FFFFFF);
    auto mant_mask = aie::gt(get_mant_i(xi), ZERO_VEC);
    return exp_mask & mant_mask;
}

inline aie::mask<8> is_inf_i(aie::vector<int32_t,8> xi) {
    return aie::eq(get_abs_i(xi), INF_VEC);
}

inline aie::mask<8> is_inf_neg_i(aie::vector<int32_t,8> xi) {
    return aie::eq(xi, NEG_INF_VEC);
}

inline aie::mask<8> is_subnormal_i(aie::vector<int32_t,8> xi) {
    return aie::eq(get_exp_bits_i(xi), ZERO_VEC) &
           aie::gt(get_mant_i(xi), ZERO_VEC);
}

// ============================================================
// BF16 HELPERS
// ============================================================

inline aie::vector<bfloat16, 8>
flush_subnormal_to_zero(aie::vector<bfloat16, 8> x) {
    auto xi = as_int32(x);
    return aie::select(x, (bfloat16)0.0f, is_subnormal_i(xi));
}

inline aie::vector<bfloat16, 8> bf16_vec_from_bits(int32_t bits) {
    return aie::vector_cast<bfloat16>(
        aie::broadcast<int32_t, 8>(bits));
}

template<typename T>
inline aie::vector<bfloat16, 8>
int_to_bfloat16(aie::vector<T, 8> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<bfloat16>();
}

template <int N>
inline aie::vector<bfloat16, 8>
horner_bf16(aie::vector<bfloat16, 8> x,
            const aie::vector<bfloat16, 8> (&coeffs)[N]) {
    static_assert(N > 0);
    aie::vector<bfloat16, 8> y = coeffs[N - 1];
    aie::accum<accfloat, 8> acc_add;
    for (int i = N - 2; i >= 0; --i) {
        acc_add.from_vector(coeffs[i]);
        acc_add = aie::mac(acc_add, y, x);
        y = acc_add.to_vector<bfloat16>();
    }
    return y;
}

#ifndef DAIE_INV_POLY_GRADE
#define DAIE_INV_POLY_GRADE 2
#endif

#ifndef DAIE_LOG2_POLY_GRADE
#define DAIE_LOG2_POLY_GRADE 2
#endif

#ifndef DAIE_EXP2_POLY_GRADE
#define DAIE_EXP2_POLY_GRADE 2
#endif

// ============================================================
// FAST COMPARISONS (OPTIMIZED)
// ============================================================

inline aie::mask<8> aie_eq_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);
    return aie::eq(xi, c_bits);
}

inline aie::mask<8> aie_gt_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);

    auto naive = aie::gt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int32_t)0);

    return (c_bits & 0x80000000) ? (naive | v_pos)
                             : (naive & v_pos);
}

inline aie::mask<8> aie_lt_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);

    auto naive = aie::lt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int32_t)0);
    auto v_neg = ~v_pos;

    return (c_bits & 0x80000000) ? (naive & v_neg)
                             : (naive | v_neg);
}

inline aie::mask<8> aie_ge_fast_const(auto vec, auto c) {
    return ~aie_lt_fast_const(vec, c);
}

inline aie::mask<8> aie_le_fast_const(auto vec, auto c) {
    return ~aie_gt_fast_const(vec, c);
}

inline aie::mask<8> aie_eq_fast(auto v1, auto v2) {
    return aie::eq(as_int32(v1), as_int32(v2));
}

inline aie::mask<8> aie_gt_fast(auto v1, auto v2) {
    auto x1 = as_int32(v1);
    auto x2 = as_int32(v2);

    auto naive = aie::gt(x1, x2);
    auto p1 = aie::ge(x1, 0);
    auto p2 = aie::ge(x2, 0);
    auto same = ~(p1 ^ p2);

    return (naive & same) | (p1 & ~p2);
}

inline aie::mask<8> aie_lt_fast(auto v1, auto v2) {
    auto x1 = as_int32(v1);
    auto x2 = as_int32(v2);

    auto naive = aie::lt(x1, x2);
    auto p1 = aie::ge(x1, 0);
    auto p2 = aie::ge(x2, 0);
    auto same = ~(p1 ^ p2);

    return (naive & same) | (~p1 & p2);
}

// ============================================================
// ROUNDING
// ============================================================

inline aie::vector<bfloat16, 8>
round_aie2_bf16(aie::vector<bfloat16, 8> x) {
    auto vec_f32 = aie::to_float(aie::to_fixed<int32_t>(x), 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 8>
floor_aie2_bf16(aie::vector<bfloat16, 8> x) {
    return round_aie2_bf16(aie::sub(x, (bfloat16)0.5f));
}

inline aie::vector<bfloat16, 8>
ceil_aie2_bf16(aie::vector<bfloat16, 8> x) {
    return round_aie2_bf16(aie::add(x, (bfloat16)0.5f));
}

// ============================================================
// INVERSE (CORE)
// ============================================================

inline aie::vector<bfloat16, 8>
inv_aie2_bf16_unsafe(aie::vector<bfloat16, 8> x)
{
#if DAIE_INV_POLY_GRADE == 2
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.6658637219540282f),
        aie::broadcast<bfloat16, 8>(-0.4766467947025388f),
        aie::broadcast<bfloat16, 8>(0.3274022264247434f),
    };
#elif DAIE_INV_POLY_GRADE == 3
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.6658639327816301f),
        aie::broadcast<bfloat16, 8>(-0.44292918530645303f),
        aie::broadcast<bfloat16, 8>(0.3273980099493981f),
        aie::broadcast<bfloat16, 8>(-0.22480092254896963f),
    };
#elif DAIE_INV_POLY_GRADE == 4
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.6666905559823577f),
        aie::broadcast<bfloat16, 8>(-0.44292959888503936f),
        aie::broadcast<bfloat16, 8>(0.29433060174446574f),
        aie::broadcast<bfloat16, 8>(-0.22479706221853601f),
        aie::broadcast<bfloat16, 8>(0.15432614603353006f),
    };
#elif DAIE_INV_POLY_GRADE == 5
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.666690546119475f),
        aie::broadcast<bfloat16, 8>(-0.4445057797315143f),
        aie::broadcast<bfloat16, 8>(0.294331154047702f),
        aie::broadcast<bfloat16, 8>(-0.19537281304207305f),
        aie::broadcast<bfloat16, 8>(0.154322832270335f),
        aie::broadcast<bfloat16, 8>(-0.1059352419176332f),
    };
#elif DAIE_INV_POLY_GRADE == 6
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.6666659595783044f),
        aie::broadcast<bfloat16, 8>(-0.44450575387527086f),
        aie::broadcast<bfloat16, 8>(0.29639657841129835f),
        aie::broadcast<bfloat16, 8>(-0.19537343359308681f),
        aie::broadcast<bfloat16, 8>(0.12953588092719862f),
        aie::broadcast<bfloat16, 8>(-0.10593251148922293f),
        aie::broadcast<bfloat16, 8>(0.07271384403738797f),
    };
#else
#error "Unsupported DAIE_INV_POLY_GRADE"
#endif

    aie::vector<int32_t, 8> xi = as_int32(x);             // type punning to int32 for bit ops

    // Handle subnormals by normalizing them into the regular mantissa range.
    const auto subnormal_mask = is_subnormal_i(xi);
    const aie::vector<bfloat16, 8> x_subnormal_scaled =
        aie::to_vector<bfloat16>(aie::mul(x, (bfloat16)256.0f));
    const aie::vector<bfloat16, 8> x_scaled = aie::select(
        x,
        x_subnormal_scaled,
        subnormal_mask);
    aie::vector<int32_t, 8> exp_adjust = aie::select(
        aie::broadcast<int32_t, 8>(0),
        aie::broadcast<int32_t, 8>(8),
        subnormal_mask);

    xi = as_int32(x_scaled);

    aie::vector< int32_t, 8> sign = get_sign_i(xi);       // get sign
    aie::vector< int32_t, 8> exp  = get_exp_bits_i(xi);   // get exponent bits
    aie::vector<bfloat16, 8> mant = get_mant(xi);         // get mantissa with implicit leading 1 (1.m)

    // Inverse of 2^exp: e_inv + 127 = 127 - (exp - 127) = 254 - exp
    aie::vector<int32_t, 8> recip_exp = aie::sub(
        aie::broadcast<int32_t, 8>(254),
        exp);
    recip_exp = aie::sub(recip_exp, exp_adjust);
    aie::vector<int32_t, 8> recip_scale_i = aie::upshift(recip_exp, 7); // Shift back to exponent position
    recip_scale_i = aie::bit_xor(recip_scale_i, sign);                   // Set sign bit
    aie::vector<bfloat16, 8> recip_scale = aie::vector_cast<bfloat16>(recip_scale_i);

    // Horner Poly approximation of 1/m on [1,2)
    aie::vector<bfloat16, 8> z = aie::sub(mant, (bfloat16)1.5f); // Change input range from [1,2) to [-0.5,0.5)
    aie::vector<bfloat16, 8> y = horner_bf16(z, coeffs);

    aie::vector<bfloat16, 8> result = aie::mul(y, recip_scale);
    return result;
}

inline aie::vector<bfloat16, 8>
inv_aie2_bf16(aie::vector<bfloat16, 8> x)
{
    auto xi = as_int32(x);

    auto nan_mask  = is_nan_i(xi);        // Check for NaN
    auto zero_mask = is_zero_i(xi);       // Check for zero
    auto inf_mask  = is_inf_i(xi);        // Check for infinity

    auto sign_mask = aie::lt(xi, (int32_t)0);

    auto result = inv_aie2_bf16_unsafe(x);

    auto inf_i  = aie::select(INF_VEC, NEG_INF_VEC, sign_mask);
    auto zero_i = aie::select(ZERO_VEC,
                             aie::broadcast<int32_t,8>((int32_t)0x80000000),
                             sign_mask);

    auto inf_bf16  = aie::vector_cast<bfloat16>(inf_i);
    auto zero_bf16 = aie::vector_cast<bfloat16>(zero_i);
    auto nan_bf16  = bf16_vec_from_bits(NAN_BF16);

    result = aie::select(result, nan_bf16,  nan_mask);
    result = aie::select(result, inf_bf16,  zero_mask);
    result = aie::select(result, zero_bf16, inf_mask);

    return result;
}

inline aie::vector<bfloat16, 8> div_aie2_bf16(aie::vector<bfloat16, 8> a, aie::vector<bfloat16, 8> b){
    auto a_bits = as_int32(a);
    auto b_bits = as_int32(b);

    // --- base masks (vector domain)
    auto a_nan_mask  = is_nan_i(a_bits);
    auto b_nan_mask  = is_nan_i(b_bits);
    auto a_inf_mask  = is_inf_i(a_bits);
    auto b_inf_mask  = is_inf_i(b_bits);
    auto a_zero_mask = is_zero_i(a_bits);
    auto b_zero_mask = is_zero_i(b_bits);

    auto nan_mask        = a_nan_mask | b_nan_mask;
    auto both_zero_mask  = a_zero_mask & b_zero_mask;
    auto both_inf_mask   = a_inf_mask  & b_inf_mask;

    auto div_by_zero_mask = (~a_zero_mask) & b_zero_mask;

    auto raw_zero_result_mask =
        (a_zero_mask & ~b_zero_mask) |
        (~a_inf_mask & b_inf_mask);

    auto raw_inf_result_mask =
        (a_inf_mask & ~b_inf_mask) |
        div_by_zero_mask;

    auto invalid_mask =
        nan_mask | both_zero_mask | both_inf_mask;

    auto zero_result_mask =
        raw_zero_result_mask & ~invalid_mask;

    auto inf_result_mask =
        raw_inf_result_mask & ~invalid_mask;

    auto special_mask =
        invalid_mask | zero_result_mask | inf_result_mask;

    // --- sign handling (vector)
    auto sign_mask = aie::lt(aie::bit_xor(a_bits, b_bits), (int32_t)0);

    auto signed_inf_i = aie::select(
        aie::broadcast<int32_t,8>(INF_BF16),
        aie::broadcast<int32_t,8>(NEG_INF_BF16),
        sign_mask);

    auto signed_zero_i = aie::select(
        aie::broadcast<int32_t,8>(0x0),
        aie::broadcast<int32_t,8>((int32_t)0x80000000),
        sign_mask);

    // --- core computation (fully pipelinable)
    aie::vector<bfloat16, 8> result =
        aie::mul(a, inv_aie2_bf16(b));

    // --- predicated exception handling (NO branching)
    result = aie::select(result,
        bf16_vec_from_bits(NAN_BF16),
        invalid_mask);

    result = aie::select(result,
        aie::vector_cast<bfloat16>(signed_zero_i),
        zero_result_mask);

    result = aie::select(result,
        aie::vector_cast<bfloat16>(signed_inf_i),
        inf_result_mask);

    return result;
}

// LOG

inline aie::vector<bfloat16, 8> log2_aie2_bf16_unsafe(aie::vector<bfloat16, 8> x) {
#if DAIE_LOG2_POLY_GRADE == 2
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.3590718198320086f),
        aie::broadcast<bfloat16, 8>(-0.6380878342213919f),
        aie::broadcast<bfloat16, 8>(0.39146008641910357f),
    };
#elif DAIE_LOG2_POLY_GRADE == 3
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.359071819844235f),
        aie::broadcast<bfloat16, 8>(-0.6153453696517361f),
        aie::broadcast<bfloat16, 8>(0.39146008573193486f),
        aie::broadcast<bfloat16, 8>(-0.269504383727987f),
    };
#elif DAIE_LOG2_POLY_GRADE == 4
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.3594069872502623f),
        aie::broadcast<bfloat16, 8>(-0.6153453696172336f),
        aie::broadcast<bfloat16, 8>(0.3676291362743268f),
        aie::broadcast<bfloat16, 8>(-0.2695043841328889f),
        aie::broadcast<bfloat16, 8>(0.19768226120338245f),
    };
#elif DAIE_LOG2_POLY_GRADE == 5
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.3594069872508152f),
        aie::broadcast<bfloat16, 8>(-0.6160562829624497f),
        aie::broadcast<bfloat16, 8>(0.36762913623440024f),
        aie::broadcast<bfloat16, 8>(-0.24591573772393652f),
        aie::broadcast<bfloat16, 8>(0.19768226153660173f),
        aie::broadcast<bfloat16, 8>(-0.15094721337594114f),
    };
#elif DAIE_LOG2_POLY_GRADE == 6
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.359399850950656f),
        aie::broadcast<bfloat16, 8>(-0.6160562829555977f),
        aie::broadcast<bfloat16, 8>(0.3686946816910517f),
        aie::broadcast<bfloat16, 8>(-0.24591573793525393f),
        aie::broadcast<bfloat16, 8>(0.17495365482521577f),
        aie::broadcast<bfloat16, 8>(-0.15094721208036577f),
        aie::broadcast<bfloat16, 8>(0.11850967727744842f),
    };
#else
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif
    auto xi = as_int32(x);

    // Handle subnormals
    const auto subnormal_mask = is_subnormal_i(xi);
    const aie::vector<bfloat16, 8> x_subnormal_scaled =
        aie::to_vector<bfloat16>(aie::mul(x, (bfloat16)256.0f));
    const aie::vector<bfloat16, 8> x_scaled = aie::select(
        x,
        x_subnormal_scaled,
        subnormal_mask);
    aie::vector<int32_t, 8> exp_adjust = aie::select(
        aie::broadcast<int32_t, 8>(0),
        aie::broadcast<int32_t, 8>(-8),
        subnormal_mask);

    // Core implementation
    xi = as_int32(x_scaled);
    aie::vector<int32_t, 8> exp_int = aie::add(get_exp_i(xi), exp_adjust);

    aie::vector<int32_t, 8> m_int = aie::bit_or(
        get_mant_i(xi),
        aie::broadcast<int32_t, 8>(0x3F800000));
    aie::vector<bfloat16, 8> m = get_mant(xi);

    // Range adjustment
    auto mask = aie_ge_fast_const(m, (bfloat16)1.5f);

    aie::vector<bfloat16, 8> m_half = aie::mul(m, (bfloat16)0.5f);
    aie::vector<int32_t, 8> m_int_scaled = aie::select(
        m_int,
        aie::vector_cast<int32_t>(m_half),
        mask);
    m = aie::vector_cast<bfloat16>(m_int_scaled);

    exp_int = aie::select(exp_int, aie::add(exp_int, (int32_t)1), mask);

    // Degree-4 Horner form for the centered-root fit from log_fit.ipynb.
    aie::vector<bfloat16, 8> m1 = aie::sub(m, (bfloat16)1.125f);
    aie::vector<bfloat16, 8> m2 = aie::sub(m, (bfloat16)1.0f);
    aie::vector<bfloat16, 8> y = horner_bf16(m1, coeffs);

    aie::vector<bfloat16, 8> poly_part = aie::mul(m2, y);

    aie::vector<bfloat16, 8> exp_bf16 = int_to_bfloat16(exp_int);

    return aie::add(exp_bf16, poly_part);
}

inline aie::vector<bfloat16, 8> log2_aie2_bf16(aie::vector<bfloat16, 8> x) {
    auto xi = as_int32(x);

    // --- base masks (vector domain)
    auto nan_mask     = is_nan_i(xi);
    auto zero_mask    = is_zero_i(xi);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int32_t)INF_BF16);

    // strictly negative (exclude zero)
    auto neg_mask = aie::lt(xi, (int32_t)0) & ~zero_mask;

    // --- exception classification (mask algebra only)
    auto invalid_mask   = nan_mask | neg_mask | neg_inf_mask;
    auto exception_mask = invalid_mask | zero_mask | pos_inf_mask;

    // --- safe input (vector select, no scalar)
    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,8>((bfloat16)1.0f),
        exception_mask);

    // --- core computation
    aie::vector<bfloat16,8> result =
        log2_aie2_bf16_unsafe(x_safe);

    // --- predicated fixes (NO branching)
    result = aie::select(result,
        bf16_vec_from_bits(NAN_BF16),
        invalid_mask);

    result = aie::select(result,
        bf16_vec_from_bits(NEG_INF_BF16),
        zero_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        pos_inf_mask);

    return result;
}

inline aie::vector<bfloat16, 8> ln_aie2_bf16(aie::vector<bfloat16, 8> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)0.6931471805599453f);
}

inline aie::vector<bfloat16, 8> log10_aie2_bf16(aie::vector<bfloat16, 8> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)0.3010299956639812f);
}

// EXP AND POW

inline aie::mask<8> underflow(aie::vector<bfloat16, 8> x) {
    return aie::le(x, (bfloat16)-134.0f);
}

inline aie::mask<8> overflow(aie::vector<bfloat16, 8> x) {
    return aie::ge(x, (bfloat16)128.0f);
}

inline aie::vector<bfloat16, 8> exp2_aie2_bf16_unsafe(aie::vector<bfloat16, 8> x) {
#if DAIE_EXP2_POLY_GRADE == 2
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.0006739745875293f),
        aie::broadcast<bfloat16, 8>(0.701378106168668f),
        aie::broadcast<bfloat16, 8>(0.23586168895234902f),
    };
#elif DAIE_EXP2_POLY_GRADE == 3
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.9999622608129144f),
        aie::broadcast<bfloat16, 8>(0.6932980372825723f),
        aie::broadcast<bfloat16, 8>(0.2421947726220062f),
        aie::broadcast<bfloat16, 8>(0.054824553041235576f),
    };
#elif DAIE_EXP2_POLY_GRADE == 4
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(0.9999988165201655f),
        aie::broadcast<bfloat16, 8>(0.6931280776144213f),
        aie::broadcast<bfloat16, 8>(0.24025716076692322f),
        aie::broadcast<bfloat16, 8>(0.05587078363999088f),
        aie::broadcast<bfloat16, 8>(0.009522702946646021f),
    };
#elif DAIE_EXP2_POLY_GRADE == 5
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.0000000347068512f),
        aie::broadcast<bfloat16, 8>(0.6931468989263261f),
        aie::broadcast<bfloat16, 8>(0.24022248432191232f),
        aie::broadcast<bfloat16, 8>(0.05550843490674643f),
        aie::broadcast<bfloat16, 8>(0.0096693766271542f),
        aie::broadcast<bfloat16, 8>(0.0013223963925124997f),
    };
#elif DAIE_EXP2_POLY_GRADE == 6
    const aie::vector<bfloat16, 8> coeffs[] = {
        aie::broadcast<bfloat16, 8>(1.0000000009205865f),
        aie::broadcast<bfloat16, 8>(0.6931471987867075f),
        aie::broadcast<bfloat16, 8>(0.24022645473517548f),
        aie::broadcast<bfloat16, 8>(0.055503426375678275f),
        aie::broadcast<bfloat16, 8>(0.009618644332619244f),
        aie::broadcast<bfloat16, 8>(0.0013394642556782783f),
        aie::broadcast<bfloat16, 8>(0.00015298072866746782f),
    };
#else
#error "Unsupported DAIE_EXP2_POLY_GRADE"
#endif

    x = flush_subnormal_to_zero(x);

    // The kernel runs with floor rounding enabled, so build nearest-integer
    // decomposition explicitly to keep f close to [-0.5, 0.5].
    aie::vector<bfloat16, 8> x_shifted = aie::add(x, (bfloat16)0.5f);
    aie::vector<int32_t, 8> n_i = aie::to_fixed<int32_t>(x_shifted);
    aie::vector<bfloat16, 8> n_f = int_to_bfloat16(n_i);
    aie::vector<bfloat16, 8> f = aie::sub(x, n_f);
    auto zero_mask = aie::le(x, (bfloat16)-134.0f);
    auto inf_mask = aie::ge(x, (bfloat16)128.0f);
    auto subnorm_mask = aie::lt(x, (bfloat16)-126.0f) & ~zero_mask;
    auto high_boundary_mask =
        aie::eq(n_i, (int32_t)128) & ~inf_mask;
    aie::vector<bfloat16, 8> y = horner_bf16(f, coeffs);

    aie::vector<int32_t, 8> n_clamped = aie::select(
        n_i,
        aie::broadcast<int32_t, 8>(-126),
        subnorm_mask);
    n_clamped = aie::select(
        n_clamped,
        aie::broadcast<int32_t, 8>(127),
        high_boundary_mask | inf_mask);
    aie::vector<int32_t, 8> exp_bits =
        aie::upshift(aie::add(n_clamped, (int32_t)127), 7);
    aie::vector<bfloat16, 8> two_to_n = aie::vector_cast<bfloat16>(exp_bits);
    aie::accum<accfloat, 8> result_acc = aie::mul(two_to_n, y);
    aie::vector<bfloat16, 8> result = result_acc.to_vector<bfloat16>();

    auto min_norm = bf16_vec_from_bits(MIN_BF16);
    aie::vector<int32_t, 8> subnorm_extra =
        aie::add(n_i, (int32_t)126);
    aie::vector<int32_t, 8> subnorm_exp_bits =
        aie::upshift(aie::add(subnorm_extra, (int32_t)127), 7);
    aie::vector<bfloat16, 8> subnorm_scale =
        aie::vector_cast<bfloat16>(subnorm_exp_bits);
    aie::vector<bfloat16, 8> subnorm_scaled_y =
        aie::mul(subnorm_scale, y).to_vector<bfloat16>();
    aie::vector<bfloat16, 8> subnorm_result =
        aie::mul(min_norm, subnorm_scaled_y).to_vector<bfloat16>();

    auto two_to_127 = bf16_vec_from_bits((int32_t)0x7F000000);
    aie::vector<bfloat16, 8> high_scaled_y =
        aie::mul(y, (bfloat16)2.0f).to_vector<bfloat16>();
    aie::vector<bfloat16, 8> high_boundary_result =
        aie::mul(two_to_127, high_scaled_y).to_vector<bfloat16>();

    result = aie::select(result, subnorm_result, subnorm_mask);
    result = aie::select(result, high_boundary_result, high_boundary_mask);
    result = aie::select(result,
        aie::broadcast<bfloat16, 8>((bfloat16)0.0f),
        zero_mask);
    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        inf_mask);
    return result;
}

inline aie::vector<bfloat16, 8> exp_aie2_bf16_unsafe(aie::vector<bfloat16, 8> x) {
    return exp2_aie2_bf16_unsafe(x);
}

inline aie::vector<bfloat16, 8>
exp2_aie2_bf16(aie::vector<bfloat16, 8> x)
{
    auto xi = as_int32(x);

    auto nan_mask     = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int32_t)INF_BF16);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask      = underflow(x);
    auto of_mask      = overflow(x);

    auto special_mask =
        uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;

    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,8>((bfloat16)0.0f),
        special_mask);

    auto result = exp2_aie2_bf16_unsafe(x_safe);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)0x0),
        uf_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        of_mask);

    result = aie::select(result, x, nan_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        pos_inf_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)0x0),
        neg_inf_mask);

    return result;
}

inline aie::vector<bfloat16, 8>
exp_aie2_bf16(aie::vector<bfloat16, 8> x)
{
    return exp2_aie2_bf16(x);
}

inline aie::vector<bfloat16, 8>
exp10_aie2_bf16(aie::vector<bfloat16, 8> x)
{
    auto xi = as_int32(x);

    auto zero_mask    = is_zero_i(xi);
    auto nan_mask     = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int32_t)INF_BF16);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask      = aie_lt_fast_const(x, (bfloat16)-37.9296875f);
    auto of_mask      = aie_gt_fast_const(x, (bfloat16)38.53125f);

    auto special_mask =
        uf_mask | of_mask | zero_mask |
        nan_mask | pos_inf_mask | neg_inf_mask;

    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,8>((bfloat16)0.0f),
        special_mask);

    aie::accum<accfloat, 8> scaled_acc =
        aie::mul(x_safe, (bfloat16)LOG2_10);

    auto result =
        exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());

    result = aie::select(result, x, nan_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)0x0),
        uf_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        of_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)1.0f),
        zero_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        pos_inf_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)0x0),
        neg_inf_mask);

    return result;
}

inline aie::vector<bfloat16, 8>
pow_aie2_bf16(aie::vector<bfloat16, 8> base,
              aie::vector<bfloat16, 8> exp)
{
    auto base_i = as_int32(base);
    auto exp_i  = as_int32(exp);

    auto base_pos_inf_mask = aie::eq(base_i, (int32_t)INF_BF16);
    auto exp_pos_inf_mask  = aie::eq(exp_i, (int32_t)INF_BF16);
    auto exp_neg_inf_mask  = is_inf_neg_i(exp_i);

    auto nan_mask = is_nan_i(base_i) | is_nan_i(exp_i);

    auto zero_base_mask = is_zero_i(base_i);
    auto zero_exp_mask  = is_zero_i(exp_i);

    auto neg_base_mask = aie::lt(base_i, (int32_t)0) & ~zero_base_mask;

    auto pos_exp_mask = aie_gt_fast_const(exp, (bfloat16)0.0f);
    auto neg_exp_mask = aie_lt_fast_const(exp, (bfloat16)0.0f);

    auto one_base_mask = aie_eq_fast_const(base, (bfloat16)1.0f);
    auto gt_one_base_mask = aie_gt_fast_const(base, (bfloat16)1.0f);

    auto between_zero_one_mask =
        aie_gt_fast_const(base, (bfloat16)0.0f) &
        aie_lt_fast_const(base, (bfloat16)1.0f);

    auto invalid_mask = nan_mask | neg_base_mask;

    auto zero_result_mask =
        (zero_base_mask & pos_exp_mask) |
        (base_pos_inf_mask & neg_exp_mask) |
        (exp_pos_inf_mask & between_zero_one_mask) |
        (exp_neg_inf_mask & gt_one_base_mask);

    auto inf_result_mask =
        (zero_base_mask & neg_exp_mask) |
        (base_pos_inf_mask & pos_exp_mask) |
        (exp_pos_inf_mask & gt_one_base_mask) |
        (exp_neg_inf_mask & between_zero_one_mask);

    auto exp_inf_mask = exp_pos_inf_mask | exp_neg_inf_mask;

    auto one_result_mask =
        zero_exp_mask |
        one_base_mask |
        (exp_inf_mask & one_base_mask);

    auto special_mask =
        invalid_mask | zero_result_mask |
        inf_result_mask | one_result_mask;

    auto base_safe = aie::select(
        base,
        aie::broadcast<bfloat16,8>((bfloat16)1.0f),
        special_mask);

    auto exp_safe = aie::select(
        exp,
        aie::broadcast<bfloat16,8>((bfloat16)0.0f),
        special_mask);

    aie::accum<accfloat, 8> scaled_acc =
        aie::mul(exp_safe, log2_aie2_bf16_unsafe(base_safe));

    auto result =
        exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());

    result = aie::select(result,
        bf16_vec_from_bits(NAN_BF16),
        invalid_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)0x0),
        zero_result_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        inf_result_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,8>((bfloat16)1.0f),
        one_result_mask);

    return result;
}
