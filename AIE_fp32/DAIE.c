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

inline aie::vector<float, 8> float_vec_from_bits(int32_t bits) {
    return aie::vector_cast<float>(aie::broadcast<int32_t, 8>(bits));
}

template<typename T>
inline aie::vector<float, 8> int_to_float(aie::vector<T, 8> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<float>();
}

template <int N>
inline aie::vector<float, 8>
horner_fp32(aie::vector<float, 8> x,
            const aie::vector<float, 8> (&coeffs)[N]) {
    static_assert(N > 0);
    aie::vector<float, 8> y = coeffs[N - 1];
    aie::accum<accfloat, 8> acc_add;
    for (int i = N - 2; i >= 0; --i) {
        acc_add.from_vector(coeffs[i]);
        acc_add = aie::mac(acc_add, y, x);
        y = acc_add.to_vector<float>();
    }
    return y;
}

#ifndef DAIE_INV_POLY_GRADE
#define DAIE_INV_POLY_GRADE 11
#endif

#ifndef DAIE_LOG2_POLY_GRADE
#define DAIE_LOG2_POLY_GRADE 8
#endif

#ifndef DAIE_EXP2_POLY_GRADE
#define DAIE_EXP2_POLY_GRADE 6
#endif

// ============================================================
// FAST BIT OPS (INT DOMAIN ONLY)
// ============================================================

inline aie::vector<int32_t, 8> get_exp_bits_i(aie::vector<int32_t, 8> xi) {
    return aie::downshift(aie::bit_and(xi, EXP_MASK_VEC), 23);
}

inline aie::vector<int32_t, 8> get_exp_i(aie::vector<int32_t, 8> xi) {
    return aie::sub(get_exp_bits_i(xi), (int32_t)127);
}

inline aie::vector<int32_t, 8> get_mant_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, MANT_MASK_VEC);
}

inline aie::vector<float, 8> get_mant(aie::vector<int32_t, 8> xi) {
    aie::vector<int32_t, 8> x_0exp = aie::bit_and(xi, MANT_MASK_VEC);
    aie::vector<int32_t, 8> x_1exp =
        aie::bit_or(x_0exp, aie::broadcast<int32_t, 8>(0x3F800000));
    return aie::vector_cast<float>(x_1exp);
}

inline aie::vector<int32_t, 8> get_sign_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, SIGN_MASK_VEC);
}

inline aie::vector<int32_t, 8> get_abs_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, ABS_MASK_VEC);
}

// ============================================================
// MASKS
// ============================================================

inline aie::mask<8> is_zero_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(get_abs_i(xi), ZERO_VEC);
}

inline aie::mask<8> is_nan_i(aie::vector<int32_t, 8> xi) {
    auto exp_mask = aie::eq(aie::bit_and(xi, EXP_MASK_VEC), INF_VEC);
    auto mant_mask = aie::gt(get_mant_i(xi), ZERO_VEC);
    return exp_mask & mant_mask;
}

inline aie::mask<8> is_inf_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(get_abs_i(xi), INF_VEC);
}

inline aie::mask<8> is_inf_neg_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(xi, NEG_INF_VEC);
}

inline aie::mask<8> is_subnormal_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(aie::bit_and(xi, EXP_MASK_VEC), ZERO_VEC) &
           aie::gt(get_mant_i(xi), ZERO_VEC);
}

inline aie::vector<float, 8> flush_subnormal_to_zero(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    return aie::select(x, 0.0f, is_subnormal_i(xi));
}

// ============================================================
// FAST COMPARISONS
// ============================================================

inline aie::mask<8> aie_eq_fast_const(auto vec, auto c) {
    return aie::eq(as_int32(vec), scalar_as_int32(c));
}

inline aie::mask<8> aie_gt_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);
    auto naive = aie::gt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int32_t)0);
    return (c_bits & SIGN_MASK_FP32) ? (naive | v_pos) : (naive & v_pos);
}

inline aie::mask<8> aie_lt_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);
    auto naive = aie::lt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int32_t)0);
    auto v_neg = ~v_pos;
    return (c_bits & SIGN_MASK_FP32) ? (naive & v_neg) : (naive | v_neg);
}

inline aie::mask<8> aie_gt_fast(auto v1, auto v2) {
    auto x1 = as_int32(v1);
    auto x2 = as_int32(v2);
    auto naive = aie::gt(x1, x2);
    auto p1 = aie::ge(x1, (int32_t)0);
    auto p2 = aie::ge(x2, (int32_t)0);
    auto same = ~(p1 ^ p2);
    return (naive & same) | (p1 & ~p2);
}

inline aie::mask<8> aie_lt_fast(auto v1, auto v2) {
    auto x1 = as_int32(v1);
    auto x2 = as_int32(v2);
    auto naive = aie::lt(x1, x2);
    auto p1 = aie::ge(x1, (int32_t)0);
    auto p2 = aie::ge(x2, (int32_t)0);
    auto same = ~(p1 ^ p2);
    return (naive & same) | (~p1 & p2);
}

// ============================================================
// ROUNDING
// ============================================================

inline aie::vector<float, 8> round_aie2_bf16(aie::vector<float, 8> x) {
    auto vec_f32 = aie::to_float(aie::to_fixed<int32_t>(x), 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<float>();
}

inline aie::vector<float, 8> floor_aie2_bf16(aie::vector<float, 8> x) {
    return round_aie2_bf16(aie::sub(x, 0.5f));
}

inline aie::vector<float, 8> ceil_aie2_bf16(aie::vector<float, 8> x) {
    return round_aie2_bf16(aie::add(x, 0.5f));
}

// ============================================================
// INVERSE
// ============================================================

inline aie::vector<float, 8> inv_aie2_bf16_unsafe(aie::vector<float, 8> x) {
#if DAIE_INV_POLY_GRADE == 11
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6666666660510323f),
        aie::broadcast<float, 8>(-0.4444444415975372f),
        aie::broadcast<float, 8>(0.29629648649158374f),
        aie::broadcast<float, 8>(-0.19753120220631673f),
        aie::broadcast<float, 8>(0.13167786271017856f),
        aie::broadcast<float, 8>(-0.08778017153381379f),
        aie::broadcast<float, 8>(0.05869430665632221f),
        aie::broadcast<float, 8>(-0.039178803302227234f),
        aie::broadcast<float, 8>(0.02470066621040798f),
        aie::broadcast<float, 8>(-0.016259052660005616f),
        aie::broadcast<float, 8>(0.016135657605282863f),
        aie::broadcast<float, 8>(-0.011074939861120285f),
    };
#else
#error "Unsupported DAIE_INV_POLY_GRADE"
#endif

    auto xi = as_int32(x);
    const auto subnormal_mask = is_subnormal_i(xi);
    const aie::vector<float, 8> x_subnormal_scaled =
        aie::mul(x, 8388608.0f).to_vector<float>();
    const aie::vector<float, 8> x_scaled =
        aie::select(x, x_subnormal_scaled, subnormal_mask);
    aie::vector<int32_t, 8> exp_adjust = aie::select(
        aie::broadcast<int32_t, 8>(0),
        aie::broadcast<int32_t, 8>(23),
        subnormal_mask);

    xi = as_int32(x_scaled);
    auto sign = get_sign_i(xi);
    auto exp = get_exp_bits_i(xi);
    auto mant = get_mant(xi);

    aie::vector<int32_t, 8> recip_exp =
        aie::sub(aie::broadcast<int32_t, 8>(254), exp);
    recip_exp = aie::sub(recip_exp, exp_adjust);
    aie::vector<int32_t, 8> recip_scale_i = aie::upshift(recip_exp, 23);
    recip_scale_i = aie::bit_xor(recip_scale_i, sign);
    auto recip_scale = aie::vector_cast<float>(recip_scale_i);

    auto z = aie::sub(mant, 1.5f);
    auto y = horner_fp32(z, coeffs);
    return aie::mul(y, recip_scale).to_vector<float>();
}

inline aie::vector<float, 8> inv_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto zero_mask = is_zero_i(xi);
    auto inf_mask = is_inf_i(xi);
    auto sign_mask = aie::lt(xi, (int32_t)0);

    auto result = inv_aie2_bf16_unsafe(x);
    auto inf_i = aie::select(INF_VEC, NEG_INF_VEC, sign_mask);
    auto zero_i = aie::select(ZERO_VEC,
                              aie::broadcast<int32_t, 8>((int32_t)0x80000000u),
                              sign_mask);

    result = aie::select(result, float_vec_from_bits(NAN_FP32), nan_mask);
    result = aie::select(result, aie::vector_cast<float>(inf_i), zero_mask);
    result = aie::select(result, aie::vector_cast<float>(zero_i), inf_mask);
    return result;
}

inline aie::vector<float, 8> div_aie2_bf16(aie::vector<float, 8> a,
                                           aie::vector<float, 8> b) {
    auto a_bits = as_int32(a);
    auto b_bits = as_int32(b);

    auto a_nan_mask = is_nan_i(a_bits);
    auto b_nan_mask = is_nan_i(b_bits);
    auto a_inf_mask = is_inf_i(a_bits);
    auto b_inf_mask = is_inf_i(b_bits);
    auto a_zero_mask = is_zero_i(a_bits);
    auto b_zero_mask = is_zero_i(b_bits);

    auto nan_mask = a_nan_mask | b_nan_mask;
    auto both_zero_mask = a_zero_mask & b_zero_mask;
    auto both_inf_mask = a_inf_mask & b_inf_mask;
    auto invalid_mask = nan_mask | both_zero_mask | both_inf_mask;

    auto result = aie::mul(a, inv_aie2_bf16(b)).to_vector<float>();
    return aie::select(result, float_vec_from_bits(NAN_FP32), invalid_mask);
}

// ============================================================
// LOG2
// ============================================================

inline aie::vector<float, 8> log2_aie2_bf16_unsafe(aie::vector<float, 8> x) {
#if DAIE_LOG2_POLY_GRADE == 8
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3594000154191375f),
        aie::broadcast<float, 8>(-0.6160347301047957f),
        aie::broadcast<float, 8>(0.36865258341573437f),
        aie::broadcast<float, 8>(-0.24729493646558984f),
        aie::broadcast<float, 8>(0.1765999446581687f),
        aie::broadcast<float, 8>(-0.1293732937214226f),
        aie::broadcast<float, 8>(0.09822034383247866f),
        aie::broadcast<float, 8>(-0.0949582401640494f),
        aie::broadcast<float, 8>(0.07728237402407921f),
    };
#else
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif

    auto xi = as_int32(x);
    const auto subnormal_mask = is_subnormal_i(xi);
    const aie::vector<float, 8> x_subnormal_scaled =
        aie::mul(x, 8388608.0f).to_vector<float>();
    const aie::vector<float, 8> x_scaled =
        aie::select(x, x_subnormal_scaled, subnormal_mask);
    aie::vector<int32_t, 8> exp_adjust = aie::select(
        aie::broadcast<int32_t, 8>(0),
        aie::broadcast<int32_t, 8>(-23),
        subnormal_mask);

    xi = as_int32(x_scaled);
    aie::vector<int32_t, 8> exp_int = aie::add(get_exp_i(xi), exp_adjust);
    auto m = get_mant(xi);

    auto range_mask = aie::ge(m, 1.5f);
    auto m_half = aie::mul(m, 0.5f).to_vector<float>();
    m = aie::select(m, m_half, range_mask);
    exp_int = aie::select(exp_int, aie::add(exp_int, (int32_t)1), range_mask);

    auto m1 = aie::sub(m, 1.125f);
    auto m2 = aie::sub(m, 1.0f);
    auto y = horner_fp32(m1, coeffs);
    auto poly_part = aie::mul(m2, y).to_vector<float>();
    auto exp_f = int_to_float(exp_int);
    return aie::add(exp_f, poly_part);
}

inline aie::vector<float, 8> log2_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto zero_mask = is_zero_i(xi);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto pos_inf_mask = aie::eq(xi, INF_VEC);
    auto neg_mask = aie::lt(xi, (int32_t)0) & ~zero_mask;

    auto invalid_mask = nan_mask | neg_mask | neg_inf_mask;
    auto exception_mask = invalid_mask | zero_mask | pos_inf_mask;
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(1.0f), exception_mask);

    auto result = log2_aie2_bf16_unsafe(x_safe);
    result = aie::select(result, float_vec_from_bits(NAN_FP32), invalid_mask);
    result = aie::select(result, float_vec_from_bits(NEG_INF_FP32), zero_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), pos_inf_mask);
    return result;
}

inline aie::vector<float, 8> ln_aie2_bf16(aie::vector<float, 8> x) {
    return aie::mul(log2_aie2_bf16(x), 0.6931471805599453f).to_vector<float>();
}

inline aie::vector<float, 8> log10_aie2_bf16(aie::vector<float, 8> x) {
    return aie::mul(log2_aie2_bf16(x), 0.3010299956639812f).to_vector<float>();
}

// ============================================================
// EXP2 / EXP / EXP10 / POW
// ============================================================

inline aie::mask<8> underflow(aie::vector<float, 8> x) {
    return aie::le(x, -150.0f);
}

inline aie::mask<8> overflow(aie::vector<float, 8> x) {
    return aie::ge(x, 128.0f);
}

inline aie::vector<float, 8> exp2_finite_core_bf16(aie::vector<float, 8> x) {
#if DAIE_EXP2_POLY_GRADE == 6
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.0000000009205865f),
        aie::broadcast<float, 8>(0.6931471987867075f),
        aie::broadcast<float, 8>(0.24022645473517548f),
        aie::broadcast<float, 8>(0.055503426375678275f),
        aie::broadcast<float, 8>(0.009618644332619244f),
        aie::broadcast<float, 8>(0.0013394642556782783f),
        aie::broadcast<float, 8>(0.00015298072866746782f),
    };
#else
#error "Unsupported DAIE_EXP2_POLY_GRADE"
#endif

    x = flush_subnormal_to_zero(x);

    auto x_shifted = aie::add(x, 0.5f);
    aie::vector<int32_t, 8> n_i = aie::to_fixed<int32_t>(x_shifted);
    auto n_f = int_to_float(n_i);
    auto f = aie::sub(x, n_f);

    auto zero_mask = aie::le(x, -150.0f);
    auto inf_mask = aie::ge(x, 128.0f);
    auto subnorm_mask = aie::lt(x, -126.0f) & ~zero_mask;
    auto high_boundary_mask = aie::eq(n_i, (int32_t)128) & ~inf_mask;

    auto y = horner_fp32(f, coeffs);

    aie::vector<int32_t, 8> n_clamped = aie::select(
        n_i,
        aie::broadcast<int32_t, 8>(-126),
        subnorm_mask);
    n_clamped = aie::select(
        n_clamped,
        aie::broadcast<int32_t, 8>(127),
        high_boundary_mask | inf_mask);

    aie::vector<int32_t, 8> exp_bits =
        aie::upshift(aie::add(n_clamped, (int32_t)127), 23);
    auto two_to_n = aie::vector_cast<float>(exp_bits);
    auto result = aie::mul(two_to_n, y).to_vector<float>();

    auto min_norm = float_vec_from_bits(MIN_NORM_FP32);
    aie::vector<int32_t, 8> subnorm_extra = aie::add(n_i, (int32_t)126);
    aie::vector<int32_t, 8> subnorm_exp_bits =
        aie::upshift(aie::add(subnorm_extra, (int32_t)127), 23);
    auto subnorm_scale = aie::vector_cast<float>(subnorm_exp_bits);
    auto subnorm_result =
        aie::mul(min_norm, aie::mul(subnorm_scale, y).to_vector<float>()).to_vector<float>();

    auto two_to_127 = float_vec_from_bits(0x7F000000u);
    auto high_boundary_result =
        aie::mul(two_to_127, aie::mul(y, 2.0f).to_vector<float>()).to_vector<float>();

    result = aie::select(result, subnorm_result, subnorm_mask);
    result = aie::select(result, high_boundary_result, high_boundary_mask);
    result = aie::select(result, 0.0f, zero_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), inf_mask);
    return result;
}

inline aie::vector<float, 8> exp2_aie2_bf16_unsafe(aie::vector<float, 8> x) {
    return exp2_finite_core_bf16(x);
}

inline aie::vector<float, 8> exp_aie2_bf16_unsafe(aie::vector<float, 8> x) {
    return exp2_aie2_bf16_unsafe(aie::mul(x, LOG2_E).to_vector<float>());
}

inline aie::vector<float, 8> exp2_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, INF_VEC);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask = underflow(x);
    auto of_mask = overflow(x);

    auto special_mask = uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(0.0f), special_mask);
    auto result = exp2_aie2_bf16_unsafe(x_safe);

    result = aie::select(result, 0.0f, uf_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), of_mask);
    result = aie::select(result, x, nan_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), pos_inf_mask);
    result = aie::select(result, 0.0f, neg_inf_mask);
    return result;
}

inline aie::vector<float, 8> exp_aie2_bf16(aie::vector<float, 8> x) {
    return exp2_aie2_bf16(aie::mul(x, LOG2_E).to_vector<float>());
}

inline aie::vector<float, 8> exp10_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto zero_mask = is_zero_i(xi);
    auto nan_mask = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, INF_VEC);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask = aie_lt_fast_const(x, -45.15449934959718f);
    auto of_mask = aie_gt_fast_const(x, 38.531839419103626f);

    auto special_mask =
        uf_mask | of_mask | zero_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(0.0f), special_mask);
    auto result = exp2_aie2_bf16(aie::mul(x_safe, LOG2_10).to_vector<float>());

    result = aie::select(result, x, nan_mask);
    result = aie::select(result, 0.0f, uf_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), of_mask);
    result = aie::select(result, 1.0f, zero_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), pos_inf_mask);
    result = aie::select(result, 0.0f, neg_inf_mask);
    return result;
}

inline aie::vector<float, 8> pow_aie2_bf16(aie::vector<float, 8> base,
                                           aie::vector<float, 8> exp) {
    auto base_i = as_int32(base);
    auto exp_i = as_int32(exp);

    auto base_pos_inf_mask = aie::eq(base_i, INF_VEC);
    auto exp_pos_inf_mask = aie::eq(exp_i, INF_VEC);
    auto exp_neg_inf_mask = is_inf_neg_i(exp_i);

    auto nan_mask = is_nan_i(base_i) | is_nan_i(exp_i);
    auto zero_base_mask = is_zero_i(base_i);
    auto zero_exp_mask = is_zero_i(exp_i);
    auto neg_base_mask = aie::lt(base_i, (int32_t)0) & ~zero_base_mask;

    auto pos_exp_mask = aie_gt_fast_const(exp, 0.0f);
    auto neg_exp_mask = aie_lt_fast_const(exp, 0.0f);
    auto one_base_mask = aie_eq_fast_const(base, 1.0f);
    auto gt_one_base_mask = aie_gt_fast_const(base, 1.0f);
    auto between_zero_one_mask =
        aie_gt_fast_const(base, 0.0f) & aie_lt_fast_const(base, 1.0f);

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
    auto one_result_mask = zero_exp_mask | one_base_mask | (exp_inf_mask & one_base_mask);

    auto special_mask =
        invalid_mask | zero_result_mask | inf_result_mask | one_result_mask;
    auto base_safe = aie::select(base, aie::broadcast<float, 8>(1.0f), special_mask);
    auto exp_safe = aie::select(exp, aie::broadcast<float, 8>(0.0f), special_mask);

    auto scaled = aie::mul(exp_safe, log2_aie2_bf16_unsafe(base_safe)).to_vector<float>();
    auto result = exp2_aie2_bf16_unsafe(scaled);

    result = aie::select(result, float_vec_from_bits(NAN_FP32), invalid_mask);
    result = aie::select(result, 0.0f, zero_result_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), inf_result_mask);
    result = aie::select(result, 1.0f, one_result_mask);
    return result;
}
