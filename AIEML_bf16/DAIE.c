#include "DAIE.h"

// ============================================================
// HELPERS
// ============================================================

template<typename T>
inline int16_t scalar_as_int16(T v) {
    static_assert(sizeof(T) == sizeof(int16_t));
    return __builtin_bit_cast(int16_t, v);
}

template<typename T>
inline aie::vector<int16_t, 32> as_int16(aie::vector<T, 32> v) {
    if constexpr (std::is_same_v<T, int16_t>) {
        return v;
    } else {
        return aie::vector_cast<int16_t>(v);
    }
}

// ============================================================
// FAST BIT OPS (INT DOMAIN ONLY)
// ============================================================

inline aie::vector<int16_t, 32> get_exp_bits_i(aie::vector<int16_t,32> xi) {
    return aie::downshift(aie::bit_and(xi, EXP_MASK_VEC), 7);
}

inline aie::vector<int16_t, 32> get_exp_i(aie::vector<int16_t,32> xi) {
    return aie::sub(get_exp_bits_i(xi), (int16_t)127);
}

inline aie::vector<int16_t, 32> get_mant_i(aie::vector<int16_t,32> xi) {
    aie::vector<int16_t,32> x_0exp = aie::bit_and(xi, MANT_MASK_VEC); //0.m
    return x_0exp;
}

inline aie::vector<bfloat16, 32> get_mant(aie::vector<int16_t,32> xi) {
    aie::vector<int16_t,32> x_0exp = aie::bit_and(xi, MANT_MASK_VEC); //0.m
    aie::vector<int16_t,32> x_1exp = aie::bit_or(x_0exp, aie::broadcast<int16_t,32>(0x3F80)); //1.m
    return aie::vector_cast<bfloat16>(x_1exp);
}

inline aie::vector<int16_t, 32> get_sign_i(aie::vector<int16_t,32> xi) {
    return aie::bit_and(xi, SIGN_MASK_VEC);
}

inline aie::vector<int16_t, 32> get_abs_i(aie::vector<int16_t,32> xi) {
    return aie::bit_and(xi, ABS_MASK_VEC);
}

// ============================================================
// MASKS
// ============================================================

inline aie::mask<32> is_zero_i(aie::vector<int16_t,32> xi) {
    return aie::eq(get_abs_i(xi), ZERO_VEC);
}

inline aie::mask<32> is_nan_i(aie::vector<int16_t,32> xi) {
    auto exp_mask  = aie::eq(get_exp_bits_i(xi), (int16_t)0x00FF);
    auto mant_mask = aie::gt(get_mant_i(xi), ZERO_VEC);
    return exp_mask & mant_mask;
}

inline aie::mask<32> is_inf_i(aie::vector<int16_t,32> xi) {
    return aie::eq(get_abs_i(xi), INF_VEC);
}

inline aie::mask<32> is_inf_neg_i(aie::vector<int16_t,32> xi) {
    return aie::eq(xi, NEG_INF_VEC);
}

inline aie::mask<32> is_subnormal_i(aie::vector<int16_t,32> xi) {
    return aie::eq(get_exp_bits_i(xi), ZERO_VEC) &
           aie::gt(get_mant_i(xi), ZERO_VEC);
}

// ============================================================
// BF16 HELPERS
// ============================================================

inline aie::vector<bfloat16, 32>
flush_subnormal_to_zero(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    return aie::select(x, (bfloat16)0.0f, is_subnormal_i(xi));
}

inline aie::vector<bfloat16, 32> bf16_vec_from_bits(int16_t bits) {
    return aie::vector_cast<bfloat16>(
        aie::broadcast<int16_t, 32>(bits));
}

template<typename T>
inline aie::vector<bfloat16, 32>
int_to_bfloat16(aie::vector<T, 32> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 32> acc(vec_f32);
    return acc.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32>
scale_down_2p8_to_bf16_bits(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    auto exp = get_exp_bits_i(xi);
    auto mant = aie::bit_or(get_mant_i(xi),
                            aie::broadcast<int16_t, 32>((int16_t)0x0080));

    auto raw_abs = aie::downshift(mant, 8);
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 7), aie::eq(exp, (int16_t)2));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 6), aie::eq(exp, (int16_t)3));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 5), aie::eq(exp, (int16_t)4));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 4), aie::eq(exp, (int16_t)5));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 3), aie::eq(exp, (int16_t)6));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 2), aie::eq(exp, (int16_t)7));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 1), aie::eq(exp, (int16_t)8));
    raw_abs = aie::select(raw_abs, mant, aie::eq(exp, (int16_t)9));

    auto raw = aie::bit_or(raw_abs, get_sign_i(xi));
    return aie::vector_cast<bfloat16>(raw);
}

// ============================================================
// FAST COMPARISONS (OPTIMIZED)
// ============================================================

inline aie::mask<32> aie_eq_fast_scalar(auto vec, auto c) {
    auto xi = as_int16(vec);
    int16_t c_bits = scalar_as_int16(c);
    return aie::eq(xi, c_bits);
}

inline aie::mask<32> aie_gt_fast_scalar(auto vec, auto c) {
    auto xi = as_int16(vec);
    int16_t c_bits = scalar_as_int16(c);

    auto naive = aie::gt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int16_t)0);

    return (c_bits & 0x8000) ? (naive | v_pos)
                             : (naive & v_pos);
}

inline aie::mask<32> aie_lt_fast_scalar(auto vec, auto c) {
    auto xi = as_int16(vec);
    int16_t c_bits = scalar_as_int16(c);

    auto naive = aie::lt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int16_t)0);
    auto v_neg = ~v_pos;

    return (c_bits & 0x8000) ? (naive & v_neg)
                             : (naive | v_neg);
}

inline aie::mask<32> aie_ge_fast_scalar(auto vec, auto c) {
    return ~aie_lt_fast_scalar(vec, c);
}

inline aie::mask<32> aie_le_fast_scalar(auto vec, auto c) {
    return ~aie_gt_fast_scalar(vec, c);
}

inline aie::mask<32> aie_eq_fast(auto v1, auto v2) {
    return aie::eq(as_int16(v1), as_int16(v2));
}

inline aie::mask<32> aie_gt_fast(auto v1, auto v2) {
    auto x1 = as_int16(v1);
    auto x2 = as_int16(v2);

    auto naive = aie::gt(x1, x2);
    auto p1 = aie::ge(x1, 0);
    auto p2 = aie::ge(x2, 0);
    auto same = ~(p1 ^ p2);

    return (naive & same) | (p1 & ~p2);
}

inline aie::mask<32> aie_lt_fast(auto v1, auto v2) {
    auto x1 = as_int16(v1);
    auto x2 = as_int16(v2);

    auto naive = aie::lt(x1, x2);
    auto p1 = aie::ge(x1, 0);
    auto p2 = aie::ge(x2, 0);
    auto same = ~(p1 ^ p2);

    return (naive & same) | (~p1 & p2);
}

// ============================================================
// ROUNDING
// ============================================================

inline aie::vector<bfloat16, 32>
round_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto vec_f32 = aie::to_float(aie::to_fixed<int16_t>(x), 0);
    aie::accum<accfloat, 32> acc(vec_f32);
    return acc.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32>
floor_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return round_aie2_bf16(aie::sub(x, (bfloat16)0.5f));
}

inline aie::vector<bfloat16, 32>
ceil_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return round_aie2_bf16(aie::add(x, (bfloat16)0.5f));
}

// ============================================================
// INVERSE (CORE)
// ============================================================


inline aie::vector<bfloat16, 32>
inv_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x)
{
    const auto c0 = aie::broadcast<bfloat16, 32>((bfloat16)0.6642146345163362f);
    const auto c1 = aie::broadcast<bfloat16, 32>((bfloat16)-0.4852723651554719f);
    const auto c2 = aie::broadcast<bfloat16, 32>((bfloat16)0.34313509114629925f);

    aie::vector<int16_t, 32> xi = as_int16(x);             // type punning to int16 for bit ops

    aie::vector< int16_t, 32> sign = get_sign_i(xi);       // get sign
    aie::vector< int16_t, 32> exp  = get_exp_bits_i(xi);   // get exponent bits
    aie::vector<bfloat16, 32> mant = get_mant(xi);         // get mantissa with implicit leading 1 (1.m)

    // Inverse of 2^exp: e_inv + 127 = 127 - (exp - 127) = 254 - exp
    aie::vector<int16_t, 32> recip_exp = aie::sub(
        aie::broadcast<int16_t, 32>(254),
        exp);
    aie::vector<int16_t, 32> recip_scale_i = aie::upshift(recip_exp, 7); // Shift back to exponent position
    recip_scale_i = aie::bit_xor(recip_scale_i, sign);                   // Set sign bit
    aie::vector<bfloat16, 32> recip_scale = aie::vector_cast<bfloat16>(recip_scale_i);

    aie::vector<bfloat16, 32> z = aie::sub(mant, (bfloat16)1.5f);
    aie::accum<accfloat, 32> acc;
    acc.from_vector(c1);
    acc = aie::mac(acc, c2, z);
    auto y = acc.to_vector<bfloat16>();
    acc.from_vector(c0);
    acc = aie::mac(acc, y, z);
    y = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> result = aie::mul(y, recip_scale);
    return result;
}


inline aie::vector<bfloat16, 32>
inv_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    auto xi = as_int16(x);

    auto nan_mask  = is_nan_i(xi);        // Check for NaN
    auto zero_mask = is_zero_i(xi);       // Check for zero
    auto inf_mask  = is_inf_i(xi);        // Check for infinity
    auto subnormal_input_mask = is_subnormal_i(xi);
    auto subnormal_output_mask =
        aie::ge(get_abs_i(xi), (int16_t)0x7E80);

    auto sign_mask = aie::lt(xi, (int16_t)0);

    auto x_adjusted = aie::select(
        x,
        aie::mul(x, (bfloat16)0.00390625f).to_vector<bfloat16>(),
        subnormal_output_mask);
    x_adjusted = aie::select(
        x_adjusted,
        aie::mul(x, (bfloat16)256.0f).to_vector<bfloat16>(),
        subnormal_input_mask);

    auto result = inv_aie2_bf16_unsafe(x_adjusted);
    result = aie::select(
        result,
        scale_down_2p8_to_bf16_bits(result),
        subnormal_output_mask);
    result = aie::select(
        result,
        aie::mul(result, (bfloat16)256.0f).to_vector<bfloat16>(),
        subnormal_input_mask);

    auto inf_i  = aie::select(INF_VEC, NEG_INF_VEC, sign_mask);
    auto zero_i = aie::select(ZERO_VEC,
                             aie::broadcast<int16_t,32>((int16_t)0x8000),
                             sign_mask);

    auto inf_bf16  = aie::vector_cast<bfloat16>(inf_i);
    auto zero_bf16 = aie::vector_cast<bfloat16>(zero_i);
    auto nan_bf16  = bf16_vec_from_bits(NAN_BF16);

    result = aie::select(result, nan_bf16,  nan_mask);
    result = aie::select(result, inf_bf16,  zero_mask);
    result = aie::select(result, zero_bf16, inf_mask);

    return result;
}

inline aie::vector<bfloat16, 32>
div_aie2_bf16_unsafe(aie::vector<bfloat16, 32> a,
                     aie::vector<bfloat16, 32> b) {
    return aie::mul(a, inv_aie2_bf16_unsafe(b)).to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a, aie::vector<bfloat16, 32> b){
    auto a_bits = as_int16(a);
    auto b_bits = as_int16(b);

    auto a_nan_mask  = is_nan_i(a_bits);
    auto b_nan_mask  = is_nan_i(b_bits);
    auto a_inf_mask  = is_inf_i(a_bits);
    auto b_inf_mask  = is_inf_i(b_bits);
    auto a_zero_mask = is_zero_i(a_bits);
    auto b_zero_mask = is_zero_i(b_bits);

    aie::vector<bfloat16, 32> result =
        aie::mul(a, inv_aie2_bf16(b));

    // Explicitly fix only invalid forms that mul(inv(.)) does not resolve.
    auto invalid_mask =
        a_nan_mask | b_nan_mask |
        (a_zero_mask & b_zero_mask) |
        (a_inf_mask & b_inf_mask);

    result = aie::select(result, bf16_vec_from_bits(NAN_BF16), invalid_mask);

    return result;
}

// LOG

inline aie::vector<bfloat16, 32> log2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    const auto c0 = aie::broadcast<bfloat16, 32>((bfloat16)1.3584114154453202f);
    const auto c1 = aie::broadcast<bfloat16, 32>((bfloat16)-0.6438678101774133f);
    const auto c2 = aie::broadcast<bfloat16, 32>((bfloat16)0.40267437392727523f);

    auto xi = as_int16(x);

    // Core implementation
    aie::vector<int16_t, 32> exp_int = get_exp_i(xi);

    aie::vector<int16_t, 32> m_int = aie::bit_or(
        get_mant_i(xi),
        aie::broadcast<int16_t, 32>(0x3F80));
    aie::vector<bfloat16, 32> m = get_mant(xi);

    // Range adjustment
    auto mask = aie_ge_fast_scalar(m, (bfloat16)1.5f);

    aie::vector<bfloat16, 32> m_half = aie::mul(m, (bfloat16)0.5f);
    aie::vector<int16_t, 32> m_int_scaled = aie::select(
        m_int,
        aie::vector_cast<int16_t>(m_half),
        mask);
    m = aie::vector_cast<bfloat16>(m_int_scaled);

    exp_int = aie::select(exp_int, aie::add(exp_int, (int16_t)1), mask);

    aie::vector<bfloat16, 32> m1 = aie::sub(m, (bfloat16)1.125f);
    aie::vector<bfloat16, 32> m2 = aie::sub(m, (bfloat16)1.0f);
    aie::accum<accfloat, 32> acc;
    acc.from_vector(c1);
    acc = aie::mac(acc, c2, m1);
    auto y = acc.to_vector<bfloat16>();
    acc.from_vector(c0);
    acc = aie::mac(acc, y, m1);
    y = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> poly_part = aie::mul(m2, y);

    aie::vector<bfloat16, 32> exp_bf16 = int_to_bfloat16(exp_int);

    return aie::add(exp_bf16, poly_part);
}

inline aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);

    // --- base masks (vector domain)
    auto nan_mask     = is_nan_i(xi);
    auto zero_mask    = is_zero_i(xi);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    auto subnormal_input_mask = is_subnormal_i(xi);

    // strictly negative (exclude zero)
    auto neg_mask = aie::lt(xi, (int16_t)0) & ~zero_mask;

    // --- exception classification (mask algebra only)
    auto invalid_mask   = nan_mask | neg_mask | neg_inf_mask;
    auto exception_mask = invalid_mask | zero_mask | pos_inf_mask;
    auto valid_subnormal_input_mask = subnormal_input_mask & ~exception_mask;

    // --- safe input (vector select, no scalar)
    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,32>((bfloat16)1.0f),
        exception_mask);
    x_safe = aie::select(
        x_safe,
        aie::mul(x, (bfloat16)256.0f).to_vector<bfloat16>(),
        valid_subnormal_input_mask);

    // --- core computation
    aie::vector<bfloat16,32> result =
        log2_aie2_bf16_unsafe(x_safe);
    result = aie::select(
        result,
        aie::sub(result, (bfloat16)8.0f),
        valid_subnormal_input_mask);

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

inline aie::vector<bfloat16, 32> ln_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)0.6931471805599453f);
}

inline aie::vector<bfloat16, 32> log10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)0.3010299956639812f);
}

// EXP AND POW

inline aie::mask<32> underflow(aie::vector<bfloat16, 32> x) {
    return aie::le(x, (bfloat16)-134.0f);
}

inline aie::mask<32> overflow(aie::vector<bfloat16, 32> x) {
    return aie::ge(x, (bfloat16)128.0f);
}

inline aie::vector<bfloat16, 32> exp2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    const auto c0 = aie::broadcast<bfloat16, 32>((bfloat16)1.000836353724743f);
    const auto c1 = aie::broadcast<bfloat16, 32>((bfloat16)0.7035694388244741f);
    const auto c2 = aie::broadcast<bfloat16, 32>((bfloat16)0.23693439403334715f);


    // The kernel runs with floor rounding enabled, so build nearest-integer
    // decomposition explicitly to keep f close to [-0.5, 0.5].
    aie::vector<bfloat16, 32> x_shifted = aie::add(x, (bfloat16)0.5f);
    aie::vector<int16_t, 32> n_i = aie::to_fixed<int16_t>(x_shifted);
    aie::vector<bfloat16, 32> n_f = int_to_bfloat16(n_i);
    aie::vector<bfloat16, 32> f = aie::sub(x, n_f);
    aie::accum<accfloat, 32> acc;
    acc.from_vector(c1);
    acc = aie::mac(acc, c2, f);
    auto y = acc.to_vector<bfloat16>();
    acc.from_vector(c0);
    acc = aie::mac(acc, y, f);
    y = acc.to_vector<bfloat16>();

    aie::vector<int16_t, 32> exp_bits =
        aie::upshift(aie::add(n_i, (int16_t)127), 7);
    aie::vector<bfloat16, 32> two_to_n = aie::vector_cast<bfloat16>(exp_bits);
    aie::accum<accfloat, 32> result_acc = aie::mul(two_to_n, y);
    aie::vector<bfloat16, 32> result = result_acc.to_vector<bfloat16>();
    return result;
}

inline aie::vector<bfloat16, 32> exp_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(x, (bfloat16)LOG2_E);
    return exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());
}

inline aie::vector<bfloat16, 32>
exp2_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    auto xi = as_int16(x);

    auto nan_mask     = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto subnormal_input_mask = is_subnormal_i(xi);
    auto uf_mask      = underflow(x);
    auto of_mask      = overflow(x);
    auto subnormal_output_mask =
        aie::lt(x, (bfloat16)-126.0f) & ~uf_mask;

    auto special_mask =
        uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;

    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,32>((bfloat16)0.0f),
        special_mask | subnormal_input_mask);
    auto high_boundary_mask =
        aie::eq(aie::to_fixed<int16_t>(aie::add(x_safe, (bfloat16)0.5f)),
                (int16_t)128);
    x_safe = aie::select(
        x_safe,
        aie::add(x_safe, (bfloat16)8.0f),
        subnormal_output_mask);
    x_safe = aie::select(
        x_safe,
        aie::sub(x_safe, (bfloat16)1.0f),
        high_boundary_mask);

    auto result = exp2_aie2_bf16_unsafe(x_safe);
    result = aie::select(
        result,
        scale_down_2p8_to_bf16_bits(result),
        subnormal_output_mask);
    result = aie::select(
        result,
        aie::mul(result, (bfloat16)2.0f).to_vector<bfloat16>(),
        high_boundary_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)0x0000),
        uf_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        of_mask);

    result = aie::select(result, x, nan_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        pos_inf_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)0x0000),
        neg_inf_mask);

    return result;
}

inline aie::vector<bfloat16, 32>
exp_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(x, (bfloat16)LOG2_E);
    return exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());
}

inline aie::vector<bfloat16, 32>
exp10_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    auto xi = as_int16(x);

    auto zero_mask    = is_zero_i(xi);
    auto nan_mask     = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask      = aie_lt_fast_scalar(x, (bfloat16)-37.9296875f);
    auto of_mask      = aie_gt_fast_scalar(x, (bfloat16)38.53125f);

    auto special_mask =
        uf_mask | of_mask | zero_mask |
        nan_mask | pos_inf_mask | neg_inf_mask;

    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,32>((bfloat16)0.0f),
        special_mask);

    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(x_safe, (bfloat16)LOG2_10);

    auto result =
        exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());

    result = aie::select(result, x, nan_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)0x0000),
        uf_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        of_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)1.0f),
        zero_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        pos_inf_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)0x0000),
        neg_inf_mask);

    return result;
}

inline aie::vector<bfloat16, 32>
pow_aie2_bf16(aie::vector<bfloat16, 32> base,
              aie::vector<bfloat16, 32> exp)
{
    auto base_i = as_int16(base);
    auto exp_i  = as_int16(exp);

    auto base_pos_inf_mask = aie::eq(base_i, (int16_t)INF_BF16);
    auto exp_pos_inf_mask  = aie::eq(exp_i, (int16_t)INF_BF16);
    auto exp_neg_inf_mask  = is_inf_neg_i(exp_i);

    auto nan_mask = is_nan_i(base_i) | is_nan_i(exp_i);

    auto zero_base_mask = is_zero_i(base_i);
    auto zero_exp_mask  = is_zero_i(exp_i);

    auto neg_base_mask = aie::lt(base_i, (int16_t)0) & ~zero_base_mask;

    auto pos_exp_mask = aie_gt_fast_scalar(exp, (bfloat16)0.0f);
    auto neg_exp_mask = aie_lt_fast_scalar(exp, (bfloat16)0.0f);

    auto one_base_mask = aie_eq_fast_scalar(base, (bfloat16)1.0f);
    auto gt_one_base_mask = aie_gt_fast_scalar(base, (bfloat16)1.0f);

    auto between_zero_one_mask =
        aie_gt_fast_scalar(base, (bfloat16)0.0f) &
        aie_lt_fast_scalar(base, (bfloat16)1.0f);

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
        aie::broadcast<bfloat16,32>((bfloat16)1.0f),
        special_mask);

    auto exp_safe = aie::select(
        exp,
        aie::broadcast<bfloat16,32>((bfloat16)0.0f),
        special_mask);

    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(exp_safe, log2_aie2_bf16(base_safe));

    auto result =
        exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());

    result = aie::select(result,
        bf16_vec_from_bits(NAN_BF16),
        invalid_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)0x0000),
        zero_result_mask);

    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16),
        inf_result_mask);

    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)1.0f),
        one_result_mask);

    return result;
}
