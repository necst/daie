#include "DAIE.h"

#ifndef DAIE_ALWAYS_INLINE
#define DAIE_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

// ============================================================
// HELPERS
// ============================================================

template<typename T>
DAIE_ALWAYS_INLINE int16_t scalar_as_int16(T v) {
    static_assert(sizeof(T) == sizeof(int16_t));
    return __builtin_bit_cast(int16_t, v);
}

template<typename T>
DAIE_ALWAYS_INLINE aie::vector<int16_t, 32> as_int16(aie::vector<T, 32> v) {
    if constexpr (std::is_same_v<T, int16_t>) {
        return v;
    } else {
        return aie::vector_cast<int16_t>(v);
    }
}

// ============================================================
// FAST BIT OPS (INT DOMAIN ONLY)
// ============================================================

DAIE_ALWAYS_INLINE aie::vector<int16_t, 32> get_exp_bits_i(aie::vector<int16_t,32> xi) {
    return aie::downshift(aie::bit_and(xi, EXP_MASK_VEC), 7);
}

DAIE_ALWAYS_INLINE aie::vector<int16_t, 32> get_exp_i(aie::vector<int16_t,32> xi) {
    return aie::sub(get_exp_bits_i(xi), (int16_t)127);
}

DAIE_ALWAYS_INLINE aie::vector<int16_t, 32> get_mant_i(aie::vector<int16_t,32> xi) {
    aie::vector<int16_t,32> x_0exp = aie::bit_and(xi, MANT_MASK_VEC); //0.m
    return x_0exp;
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> get_mant(aie::vector<int16_t,32> xi) {
    aie::vector<int16_t,32> x_0exp = aie::bit_and(xi, MANT_MASK_VEC); //0.m
    aie::vector<int16_t,32> x_1exp = aie::bit_or(x_0exp, aie::broadcast<int16_t,32>(0x3F80)); //1.m
    return aie::vector_cast<bfloat16>(x_1exp);
}

DAIE_ALWAYS_INLINE aie::vector<int16_t, 32> get_sign_i(aie::vector<int16_t,32> xi) {
    return aie::bit_and(xi, SIGN_MASK_VEC);
}

DAIE_ALWAYS_INLINE aie::vector<int16_t, 32> get_abs_i(aie::vector<int16_t,32> xi) {
    return aie::bit_and(xi, ABS_MASK_VEC);
}

// ============================================================
// MASKS
// ============================================================

DAIE_ALWAYS_INLINE aie::mask<32> is_zero_i(aie::vector<int16_t,32> xi) {
    return aie::eq(get_abs_i(xi), ZERO_VEC);
}

DAIE_ALWAYS_INLINE aie::mask<32> is_nan_i(aie::vector<int16_t,32> xi) {
    auto exp_mask  = aie::eq(get_exp_bits_i(xi), (int16_t)0x00FF);
    auto mant_mask = aie::gt(get_mant_i(xi), ZERO_VEC);
    return exp_mask & mant_mask;
}

DAIE_ALWAYS_INLINE aie::mask<32> is_inf_i(aie::vector<int16_t,32> xi) {
    return aie::eq(get_abs_i(xi), INF_VEC);
}

DAIE_ALWAYS_INLINE aie::mask<32> is_inf_neg_i(aie::vector<int16_t,32> xi) {
    return aie::eq(xi, NEG_INF_VEC);
}

DAIE_ALWAYS_INLINE aie::mask<32> is_subnormal_i(aie::vector<int16_t,32> xi) {
    return aie::eq(get_exp_bits_i(xi), ZERO_VEC) &
           aie::gt(get_mant_i(xi), ZERO_VEC);
}

// ============================================================
// BF16 HELPERS
// ============================================================

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
flush_subnormal_to_zero(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    return aie::select(x, (bfloat16)0.0f, is_subnormal_i(xi));
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> bf16_vec_from_bits(int16_t bits) {
    return aie::vector_cast<bfloat16>(
        aie::broadcast<int16_t, 32>(bits));
}

template<typename T>
DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
int_to_bfloat16(aie::vector<T, 32> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 32> acc(vec_f32);
    return acc.to_vector<bfloat16>();
}

// ============================================================
// FAST COMPARISONS (OPTIMIZED)
// ============================================================

DAIE_ALWAYS_INLINE aie::mask<32> aie_eq_fast_scalar(auto vec, auto c) {
    auto xi = as_int16(vec);
    int16_t c_bits = scalar_as_int16(c);
    return aie::eq(xi, c_bits);
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_gt_fast_scalar(auto vec, auto c) {
    auto xi = as_int16(vec);
    int16_t c_bits = scalar_as_int16(c);

    auto naive = aie::gt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int16_t)0);

    return (c_bits & 0x8000) ? (naive | v_pos)
                             : (naive & v_pos);
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_lt_fast_scalar(auto vec, auto c) {
    auto xi = as_int16(vec);
    int16_t c_bits = scalar_as_int16(c);

    auto naive = aie::lt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int16_t)0);
    auto v_neg = ~v_pos;

    return (c_bits & 0x8000) ? (naive & v_neg)
                             : (naive | v_neg);
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_ge_fast_scalar(auto vec, auto c) {
    return ~aie_lt_fast_scalar(vec, c);
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_le_fast_scalar(auto vec, auto c) {
    return ~aie_gt_fast_scalar(vec, c);
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_eq_fast(auto v1, auto v2) {
    return aie::eq(as_int16(v1), as_int16(v2));
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_gt_fast(auto v1, auto v2) {
    auto x1 = as_int16(v1);
    auto x2 = as_int16(v2);

    auto naive = aie::gt(x1, x2);
    auto p1 = aie::ge(x1, 0);
    auto p2 = aie::ge(x2, 0);
    auto same = ~(p1 ^ p2);

    return (naive & same) | (p1 & ~p2);
}

DAIE_ALWAYS_INLINE aie::mask<32> aie_lt_fast(auto v1, auto v2) {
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

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
round_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto vec_f32 = aie::to_float(aie::to_fixed<int16_t>(x), 0);
    aie::accum<accfloat, 32> acc(vec_f32);
    return acc.to_vector<bfloat16>();
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
floor_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return round_aie2_bf16(aie::sub(x, (bfloat16)0.5f));
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
ceil_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return round_aie2_bf16(aie::add(x, (bfloat16)0.5f));
}

// ============================================================
// INVERSE (CORE)
// ============================================================


DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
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


DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
inv_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    auto xi = as_int16(x);

    auto zero_mask = is_zero_i(xi);       // Check for zero
    auto subnormal_input_mask = is_subnormal_i(xi);
    auto subnormal_output_mask =
        aie::ge(get_abs_i(xi), (int16_t)0x7E80);

    // Early-out: subnormal_output_mask already covers inf and nan
    // (abs >= 0x7E80 includes 0x7F80 = +Inf and the nan range above).
    auto slow_mask = zero_mask | subnormal_input_mask | subnormal_output_mask;
    if (slow_mask.empty()) {
        return inv_aie2_bf16_unsafe(x);
    }

    // Build one per-lane 2^k scale, reuse for input and output corrections.
    // Exception lanes are allowed to produce garbage in the unsafe core because
    // the final selects overwrite them.
    auto scale = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
    scale = aie::select(scale,
        aie::broadcast<bfloat16, 32>((bfloat16)0.00390625f),
        subnormal_output_mask);
    scale = aie::select(scale,
        aie::broadcast<bfloat16, 32>((bfloat16)256.0f),
        subnormal_input_mask);

    auto x_adjusted = aie::mul(x, scale).to_vector<bfloat16>();
    auto result = inv_aie2_bf16_unsafe(x_adjusted);
    result = aie::mul(result, scale).to_vector<bfloat16>();

    auto nan_mask = is_nan_i(xi);
    auto inf_mask = is_inf_i(xi);
    auto sign_mask = aie::lt(xi, (int16_t)0);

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

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
div_aie2_bf16_unsafe(aie::vector<bfloat16, 32> a,
                     aie::vector<bfloat16, 32> b) {
    return aie::mul(a, inv_aie2_bf16_unsafe(b)).to_vector<bfloat16>();
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a, aie::vector<bfloat16, 32> b){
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

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> log2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    const auto c0 = aie::broadcast<bfloat16, 32>((bfloat16)1.3584114154453202f);
    const auto c1 = aie::broadcast<bfloat16, 32>((bfloat16)-0.6438678101774133f);
    const auto c2 = aie::broadcast<bfloat16, 32>((bfloat16)0.40267437392727523f);

    auto xi = as_int16(x);

    /* Highway-style bit-trick range reduction onto [0.75, 1.5).
     * For bf16: add 0x0040 (= bits(1.0) - bits(0.75)) so the top
     * mantissa bit carries into the exponent field exactly when the
     * unreduced mantissa is in [1.5, 2.0); reattach with bits(0.75)
     * = 0x3F40 (additive). Replaces compare + select + bf16 multiply. */
    aie::vector<int16_t, 32> m_int = aie::bit_or(
        get_mant_i(xi),
        aie::broadcast<int16_t, 32>(0x3F80));
    aie::vector<int16_t, 32> m_shifted = aie::add(m_int, (int16_t)0x0040);
    aie::vector<int16_t, 32> exp_int = aie::add(
        get_exp_i(xi),
        aie::sub(aie::downshift(m_shifted, 7), (int16_t)127));
    aie::vector<int16_t, 32> m_int_scaled = aie::add(
        aie::bit_and(m_shifted, aie::broadcast<int16_t, 32>(0x007F)),
        aie::broadcast<int16_t, 32>(0x3F40));
    aie::vector<bfloat16, 32> m = aie::vector_cast<bfloat16>(m_int_scaled);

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

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);

    // --- base masks (vector domain)
    auto nan_mask     = is_nan_i(xi);
    auto zero_mask    = is_zero_i(xi);
    auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    auto subnormal_input_mask = is_subnormal_i(xi);

    // strictly negative (exclude zero)
    auto neg_mask = aie::lt(xi, (int16_t)0) & ~zero_mask;

    // --- exception classification (mask algebra only)
    // neg_inf is a subset of neg_mask, so neg_inf_mask isn't built at all.
    auto invalid_mask   = nan_mask | neg_mask;
    auto exception_mask = invalid_mask | zero_mask | pos_inf_mask;

    // Early-out: slow_mask = exception | subnormal_input.
    auto slow_mask = exception_mask | subnormal_input_mask;
    if (slow_mask.empty()) {
        return log2_aie2_bf16_unsafe(x);
    }

    auto valid_subnormal_input_mask = subnormal_input_mask & ~exception_mask;

    // Exception lanes may feed garbage through the unsafe core; final selects
    // overwrite them. Only valid subnormal inputs need scaling for correctness.
    auto x_safe = aie::select(
        x,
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

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> ln_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)0.6931471805599453f);
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> log10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)0.3010299956639812f);
}

// EXP AND POW

DAIE_ALWAYS_INLINE aie::mask<32> underflow(aie::vector<bfloat16, 32> x) {
    return aie::le(x, (bfloat16)-134.0f);
}

DAIE_ALWAYS_INLINE aie::mask<32> overflow(aie::vector<bfloat16, 32> x) {
    return aie::ge(x, (bfloat16)128.0f);
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> exp2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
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

/* Direct range reduction for e^x and 10^x, mirroring NEON_fp32/DAIE.c. The old
 * path routed through exp2(x*log2(base)); reducing in the original domain --
 * 2^k * base^r, k = round(x*log2(base)), r = x - k*ln(base) with a two-part
 * (hi/lo) constant, the reduction accumulated in fp32 (accfloat) -- keeps the
 * internal value accurate before the final round to bfloat16. k_bias is added
 * into the exponent (exact) so the wrapper steers subnormal/overflow outputs
 * without perturbing r. (bfloat16's 7-bit mantissa is the ultimate precision
 * floor, so this matches the other back-ends for consistency more than for
 * measurable bf16 accuracy.) Coeffs from Polynomials/exp_fit.ipynb (base-e /
 * base-10 direct fit, degree 6). */
#define DAIE_LN2_HI       0.693359375f              /* 9 trailing zero mantissa bits */
#define DAIE_LN2_LO       (-2.1219444005469057e-04f)
#define DAIE_LOG10_2_HI   0.301025390625f           /* 13 trailing zero mantissa bits */
#define DAIE_LOG10_2_LO   4.6050389811952976e-06f

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
exp_e_finite_core(aie::vector<bfloat16, 32> x, aie::vector<int16_t, 32> k_bias) {
    const auto c0 = aie::broadcast<bfloat16, 32>((bfloat16)1.0000000009203065f);
    const auto c1 = aie::broadcast<bfloat16, 32>((bfloat16)1.000000026303844f);
    const auto c2 = aie::broadcast<bfloat16, 32>((bfloat16)0.49999989139419376f);
    const auto c3 = aie::broadcast<bfloat16, 32>((bfloat16)0.1666646175061993f);
    const auto c4 = aie::broadcast<bfloat16, 32>((bfloat16)0.04166889555438921f);
    const auto c5 = aie::broadcast<bfloat16, 32>((bfloat16)0.00837151401165137f);
    const auto c6 = aie::broadcast<bfloat16, 32>((bfloat16)0.0013794039464323738f);

    // k = round(x*log2e); floor rounding is enabled, so add 0.5 first.
    aie::vector<bfloat16, 32> xm = aie::mul(x, (bfloat16)LOG2_E).to_vector<bfloat16>();
    aie::vector<int16_t, 32> k_i = aie::to_fixed<int16_t>(aie::add(xm, (bfloat16)0.5f));
    aie::vector<bfloat16, 32> k_f = int_to_bfloat16(k_i);

    // r = x - k*ln2_hi - k*ln2_lo, accumulated in fp32 (accfloat).
    aie::accum<accfloat, 32> r_acc;
    r_acc.from_vector(x);
    r_acc = aie::mac(r_acc, k_f, aie::broadcast<bfloat16, 32>((bfloat16)(-DAIE_LN2_HI)));
    r_acc = aie::mac(r_acc, k_f, aie::broadcast<bfloat16, 32>((bfloat16)(-DAIE_LN2_LO)));
    aie::vector<bfloat16, 32> r = r_acc.to_vector<bfloat16>();

    aie::accum<accfloat, 32> acc;
    aie::vector<bfloat16, 32> y = c6;
    acc.from_vector(c5); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c4); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c3); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c2); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c1); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c0); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();

    aie::vector<int16_t, 32> exp_bits =
        aie::upshift(aie::add(aie::add(k_i, k_bias), (int16_t)127), 7);
    aie::vector<bfloat16, 32> two_to_k = aie::vector_cast<bfloat16>(exp_bits);
    return aie::mul(two_to_k, y).to_vector<bfloat16>();
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
exp10_finite_core(aie::vector<bfloat16, 32> x, aie::vector<int16_t, 32> k_bias) {
    const auto c0 = aie::broadcast<bfloat16, 32>((bfloat16)1.000000000920275f);
    const auto c1 = aie::broadcast<bfloat16, 32>((bfloat16)2.3025851535617226f);
    const auto c2 = aie::broadcast<bfloat16, 32>((bfloat16)2.6509484794618423f);
    const auto c3 = aie::broadcast<bfloat16, 32>((bfloat16)2.034653575843588f);
    const auto c4 = aie::broadcast<bfloat16, 32>((bfloat16)1.1713177976927929f);
    const auto c5 = aie::broadcast<bfloat16, 32>((bfloat16)0.5418542156088305f);
    const auto c6 = aie::broadcast<bfloat16, 32>((bfloat16)0.20558242430158302f);

    aie::vector<bfloat16, 32> xm = aie::mul(x, (bfloat16)LOG2_10).to_vector<bfloat16>();
    aie::vector<int16_t, 32> k_i = aie::to_fixed<int16_t>(aie::add(xm, (bfloat16)0.5f));
    aie::vector<bfloat16, 32> k_f = int_to_bfloat16(k_i);

    aie::accum<accfloat, 32> r_acc;
    r_acc.from_vector(x);
    r_acc = aie::mac(r_acc, k_f, aie::broadcast<bfloat16, 32>((bfloat16)(-DAIE_LOG10_2_HI)));
    r_acc = aie::mac(r_acc, k_f, aie::broadcast<bfloat16, 32>((bfloat16)(-DAIE_LOG10_2_LO)));
    aie::vector<bfloat16, 32> r = r_acc.to_vector<bfloat16>();

    aie::accum<accfloat, 32> acc;
    aie::vector<bfloat16, 32> y = c6;
    acc.from_vector(c5); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c4); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c3); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c2); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c1); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();
    acc.from_vector(c0); acc = aie::mac(acc, y, r); y = acc.to_vector<bfloat16>();

    aie::vector<int16_t, 32> exp_bits =
        aie::upshift(aie::add(aie::add(k_i, k_bias), (int16_t)127), 7);
    aie::vector<bfloat16, 32> two_to_k = aie::vector_cast<bfloat16>(exp_bits);
    return aie::mul(two_to_k, y).to_vector<bfloat16>();
}

/* Wrap a finite core with the special-case machinery from exp2_aie2_bf16: NaN
 * propagation, underflow to +0, overflow to +Inf, and correction paths for
 * subnormal outputs (k += 8, out *= 2^-8) and the top boundary (k -= 1, out *=
 * 2). Thresholds are the base-2 ones (-134,128,-126,127.5) mapped into the
 * base's own x-domain by multiplying by log(base)/log(2). Templated on the core
 * so it inlines with no runtime function pointer. */
template <aie::vector<bfloat16, 32> (*Core)(aie::vector<bfloat16, 32>,
                                            aie::vector<int16_t, 32>)>
DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
exp_base_aie2_bf16(aie::vector<bfloat16, 32> x,
                   float uf_thr, float of_thr, float sub_thr, float high_thr) {
    auto xi = as_int16(x);
    auto nan_mask = is_nan_i(xi);
    auto uf_mask = aie::le(x, (bfloat16)uf_thr);
    auto of_mask = aie::ge(x, (bfloat16)of_thr);
    auto subnormal_output_mask = aie::lt(x, (bfloat16)sub_thr) & ~uf_mask;
    auto high_boundary_mask = aie_ge_fast_scalar(x, (bfloat16)high_thr) & ~of_mask;
    auto special_mask = uf_mask | of_mask | nan_mask;

    auto slow_mask = special_mask | subnormal_output_mask | high_boundary_mask;
    if (slow_mask.empty()) {
        return Core(x, aie::broadcast<int16_t, 32>(0));
    }

    // Zero special lanes so the core never rounds Inf/NaN; overwritten below.
    auto x_safe = aie::select(x, aie::broadcast<bfloat16, 32>((bfloat16)0.0f),
                              special_mask);

    aie::vector<int16_t, 32> k_bias = aie::broadcast<int16_t, 32>(0);
    k_bias = aie::select(k_bias, aie::broadcast<int16_t, 32>((int16_t)8),
                         subnormal_output_mask);
    k_bias = aie::select(k_bias, aie::broadcast<int16_t, 32>((int16_t)-1),
                         high_boundary_mask);

    auto result = Core(x_safe, k_bias);

    auto output_scale = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
    output_scale = aie::select(output_scale,
        aie::broadcast<bfloat16, 32>((bfloat16)0.00390625f), subnormal_output_mask);
    output_scale = aie::select(output_scale,
        aie::broadcast<bfloat16, 32>((bfloat16)2.0f), high_boundary_mask);
    result = aie::mul(result, output_scale).to_vector<bfloat16>();

    result = aie::select(result,
        aie::broadcast<bfloat16, 32>((bfloat16)0x0000), uf_mask);
    result = aie::select(result, bf16_vec_from_bits(INF_BF16), of_mask);
    result = aie::select(result, x, nan_mask);
    return result;
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32> exp_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    return exp_e_finite_core(x, aie::broadcast<int16_t, 32>(0));
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
exp2_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    auto xi = as_int16(x);

    auto nan_mask     = is_nan_i(xi);
    auto subnormal_input_mask = is_subnormal_i(xi);
    auto uf_mask      = underflow(x);
    auto of_mask      = overflow(x);
    auto subnormal_output_mask =
        aie::lt(x, (bfloat16)-126.0f) & ~uf_mask;

    // pos_inf is subsumed by of_mask (cmp_ge(+Inf, 128) true);
    // neg_inf is subsumed by uf_mask (cmp_le(-Inf, -134) true). Drop both.
    auto special_mask = uf_mask | of_mask | nan_mask;

    // Early-out: include a high_boundary_candidate (x in [127.5, 128)) detected
    // on the raw input — the bf16 rounding step in unsafe maps such inputs to
    // n_i=128, which would build a +Inf exponent prematurely.
    auto high_boundary_candidate = aie_ge_fast_scalar(x, (bfloat16)127.5f) & ~of_mask;
    auto slow_mask = special_mask | subnormal_input_mask |
                     subnormal_output_mask | high_boundary_candidate;
    if (slow_mask.empty()) {
        return exp2_aie2_bf16_unsafe(x);
    }

    // Special lanes may feed garbage through the unsafe core; final selects
    // overwrite them. Subnormal inputs still need a finite near-zero surrogate.
    auto x_safe = aie::select(
        x,
        aie::broadcast<bfloat16,32>((bfloat16)0.0f),
        subnormal_input_mask);
    auto high_boundary_mask =
        aie::eq(aie::to_fixed<int16_t>(aie::add(x_safe, (bfloat16)0.5f)),
                (int16_t)128);

    // Group the two disjoint-mask input shifts into one add.
    auto input_shift = aie::broadcast<bfloat16, 32>((bfloat16)0.0f);
    input_shift = aie::select(input_shift,
        aie::broadcast<bfloat16, 32>((bfloat16)8.0f), subnormal_output_mask);
    input_shift = aie::select(input_shift,
        aie::broadcast<bfloat16, 32>((bfloat16)-1.0f), high_boundary_mask);
    x_safe = aie::add(x_safe, input_shift);

    auto result = exp2_aie2_bf16_unsafe(x_safe);

    // Group the two disjoint-mask output 2^k scales into one mul.
    auto output_scale = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
    output_scale = aie::select(output_scale,
        aie::broadcast<bfloat16, 32>((bfloat16)0.00390625f), subnormal_output_mask);
    output_scale = aie::select(output_scale,
        aie::broadcast<bfloat16, 32>((bfloat16)2.0f), high_boundary_mask);
    result = aie::mul(result, output_scale).to_vector<bfloat16>();

    // uf already covers neg_inf; of already covers pos_inf — dropped the trailing
    // pos_inf/neg_inf selects (they were re-writing the same constants).
    result = aie::select(result,
        aie::broadcast<bfloat16,32>((bfloat16)0x0000), uf_mask);
    result = aie::select(result,
        bf16_vec_from_bits(INF_BF16), of_mask);
    result = aie::select(result, x, nan_mask);

    return result;
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
exp_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    // bf16 thresholds: uf = -134*ln2, of/sub/high map the base-2 output limits
    // into the e^x domain.
    return exp_base_aie2_bf16<exp_e_finite_core>(
        x, -92.881722f, 88.722839f, -87.336545f, 88.376266f);
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
exp10_aie2_bf16(aie::vector<bfloat16, 32> x)
{
    // bf16 thresholds: uf = -134*log10(2), the rest map the base-2 output
    // limits into the 10^x domain.
    return exp_base_aie2_bf16<exp10_finite_core>(
        x, -40.338019f, 38.531839f, -37.929779f, 38.381324f);
}

DAIE_ALWAYS_INLINE aie::vector<bfloat16, 32>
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

    // (exp_inf_mask & one_base_mask) is a subset of one_base_mask. Dropped.
    auto one_result_mask = zero_exp_mask | one_base_mask;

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
