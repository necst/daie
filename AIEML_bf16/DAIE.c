#include "DAIE.h"

// HELPERS

static inline bool any_lane(aie::mask<32> mask) {
    return mask.to_uint32() != 0;
}

template<typename T>
inline aie::vector<int16_t, 32> as_int16(aie::vector<T, 32> v) {
    if constexpr (std::is_same_v<T, int16_t>) {
        return v;
    } else {
        return aie::vector_cast<int16_t>(v);
    }
}

// Generic extractor
template<int16_t MASK, int SHIFT = 0, typename T>
inline aie::vector<int16_t, 32> extract(aie::vector<T, 32> v) {
    auto xi = as_int16(v);
    xi = aie::bit_and(xi, aie::broadcast<int16_t, 32>(MASK));
    if constexpr (SHIFT != 0) {
        xi = aie::downshift(xi, SHIFT);
    }
    return xi;
}

// Decompose floats

inline aie::vector<int16_t, 32> get_exp_bits(auto vec) {
    return extract<EXP_MASK_BF16, 7>(vec);
}

inline aie::vector<int16_t, 32> get_exp(auto vec) {
    return aie::sub(get_exp_bits(vec), (int16_t)127);
}

inline aie::vector<int16_t, 32> get_mant(auto vec) {
    return extract<MANT_MASK_BF16>(vec);
}

inline aie::vector<int16_t, 32> get_sign(auto vec) {
    return extract<SIGN_MASK_BF16>(vec);
}

inline aie::vector<int16_t, 32> get_abs(auto vec) {
    return aie::bit_and(as_int16(vec), aie::broadcast<int16_t, 32>(~SIGN_MASK_BF16));
}

inline aie::mask<32> is_zero(auto vec) {
    auto xi = as_int16(vec);
    return aie::eq(get_abs(xi), (int16_t)0);
}

inline aie::mask<32> is_nan(auto vec) {
    auto xi = as_int16(vec);
    auto exp_mask = aie::eq(get_exp_bits(xi), (int16_t)0x00FF);
    auto mant_mask = aie::gt(get_mant(xi), (int16_t)0);
    return aie::mask<32>::from_uint32(exp_mask.to_uint32() & mant_mask.to_uint32());
}

inline aie::mask<32> is_inf(auto vec) {
    auto xi = as_int16(vec);
    return aie::eq(get_abs(xi), (int16_t)INF_BF16);
}

inline aie::mask<32> is_inf_neg(auto vec) {
    auto xi = as_int16(vec);
    return aie::eq(xi, (int16_t)NEG_INF_BF16);
}

inline aie::mask<32> is_positive(auto vec) {
    auto xi = as_int16(vec);
    return aie::ge(get_sign(xi), (int16_t)0);
}

inline aie::mask<32> is_subnormal(auto vec) {
    auto xi = as_int16(vec);
    return aie::mask<32>::from_uint32(
        aie::eq(get_exp_bits(xi), (int16_t)0).to_uint32() &
        aie::gt(get_mant(xi), (int16_t)0).to_uint32());
}

inline aie::vector<bfloat16, 32> flush_subnormal_to_zero(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    auto subnormal_mask = is_subnormal(xi);
    return aie::select(x, (bfloat16)0.0f, subnormal_mask);
}

template<typename T>
inline aie::vector<bfloat16, 32> int_to_bfloat16(aie::vector<T, 32> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    return acc_f32.to_vector<bfloat16>();
}

inline aie::mask<32> positive(auto vec) {
    return is_positive(vec);
}

// Fast comparisons, work everywhere exept for nan

inline aie::mask<32> aie_eq_fast_const(auto vec, auto c) {
    int16_t c_bits = c.as_type<uint16_t>();
    return aie::eq(as_int16(vec), c_bits);
}

inline aie::mask<32> aie_gt_fast_const(auto vec, auto c) {
    int16_t c_bits = c.as_type<int16_t>();

    uint32_t naive_gt = aie::gt(as_int16(vec), c_bits).to_uint32();
    uint32_t v_pos = positive(vec).to_uint32();

    uint32_t c_sign = (c_bits & 0x8000) ? 0xFFFFFFFF : 0x00000000;

    uint32_t v_neg = ~v_pos;
    uint32_t c_pos = ~c_sign;
    uint32_t c_neg = c_sign;

    uint32_t same_sign = ~(v_pos ^ c_pos);

    uint32_t result =
        (naive_gt & same_sign) |   // same sign → normal compare
        (v_pos & c_neg);           // + > - → always true

    return aie::mask<32>::from_uint32(result);
}

inline aie::mask<32> aie_lt_fast_const(auto vec, auto c) {
    int16_t c_bits = c.as_type<int16_t>();

    uint32_t naive_lt = aie::lt(as_int16(vec), c_bits).to_uint32();
    uint32_t v_pos = positive(vec).to_uint32();

    uint32_t c_sign = (c_bits & 0x8000) ? 0xFFFFFFFF : 0x00000000;

    uint32_t v_neg = ~v_pos;
    uint32_t c_pos = ~c_sign;
    uint32_t c_neg = c_sign;

    uint32_t same_sign = ~(v_pos ^ c_pos);

    uint32_t result =
        (naive_lt & same_sign) |   // same sign → normal compare
        (v_neg & c_pos);           // - < + → always true

    return aie::mask<32>::from_uint32(result);
}

inline aie::mask<32> aie_ge_fast_const(auto vec, auto c) {
    return aie::mask<32>::from_uint32(~aie_lt_fast_const(vec, c).to_uint32());
}

inline aie::mask<32> aie_le_fast_const(auto vec, auto c) {
    return aie::mask<32>::from_uint32(~aie_gt_fast_const(vec, c).to_uint32());
}

inline aie::mask<32> aie_eq_fast(auto v1, auto v2) {
    return aie::eq(as_int16(v1), as_int16(v2));
}

inline aie::mask<32> aie_gt_fast(auto v1, auto v2) {
    auto v1_i = as_int16(v1);
    auto v2_i = as_int16(v2);

    uint32_t naive_gt = aie::gt(v1_i, v2_i).to_uint32();

    uint32_t v1_pos = positive(v1).to_uint32();
    uint32_t v2_pos = positive(v2).to_uint32();

    uint32_t v1_neg = ~v1_pos;
    uint32_t v2_neg = ~v2_pos;

    uint32_t same_sign = ~(v1_pos ^ v2_pos);

    uint32_t result =
        (naive_gt & same_sign) |   // same sign → normal compare
        (v1_pos & v2_neg);         // + > - → always true

    return aie::mask<32>::from_uint32(result);
}

inline aie::mask<32> aie_lt_fast(auto v1, auto v2) {
    auto v1_i = as_int16(v1);
    auto v2_i = as_int16(v2);

    uint32_t naive_lt = aie::lt(v1_i, v2_i).to_uint32();

    uint32_t v1_pos = positive(v1).to_uint32();
    uint32_t v2_pos = positive(v2).to_uint32();

    uint32_t v1_neg = ~v1_pos;
    uint32_t v2_neg = ~v2_pos;

    uint32_t same_sign = ~(v1_pos ^ v2_pos);

    uint32_t result =
        (naive_lt & same_sign) |   // same sign → normal compare
        (v1_neg & v2_pos);         // - < + → always true

    return aie::mask<32>::from_uint32(result);
}

// FLOOR, CEIL, ROUND

inline aie::vector<bfloat16, 32> round_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto vec_f32 = aie::to_float(aie::to_fixed<int16_t>(x), 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    return acc_f32.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32> floor_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return round_aie2_bf16(aie::sub(x, (bfloat16)0.5f));
}

inline aie::vector<bfloat16, 32> ceil_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return round_aie2_bf16(aie::add(x, (bfloat16)0.5f));
}

// INVERSE AND DIVISION

inline aie::vector<bfloat16, 32> inv_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> c1 = aie::broadcast<bfloat16, 32>(-0.44292959888503936f);
    const aie::vector<bfloat16, 32> c2 = aie::broadcast<bfloat16, 32>(0.29433060174446574f);
    const aie::vector<bfloat16, 32> c3 = aie::broadcast<bfloat16, 32>(-0.22479706221853601f);
    const aie::vector<bfloat16, 32> c4 = aie::broadcast<bfloat16, 32>(0.15432614603353006f);

    aie::vector<int16_t, 32> xi = as_int16(x);

    aie::vector<int16_t, 32> sign_i = get_sign(xi);
    aie::vector<int16_t, 32> exp = get_exp_bits(xi);
    aie::vector<int16_t, 32> m_i = aie::bit_or(
        get_mant(xi),
        aie::broadcast<int16_t, 32>(0x3F80));
    aie::vector<bfloat16, 32> m = aie::vector_cast<bfloat16>(m_i);

    // get reciprocal exp and sign
    aie::vector<int16_t, 32> recip_exp = aie::sub(
        aie::broadcast<int16_t, 32>(254),
        exp);
    aie::vector<int16_t, 32> recip_scale_i = aie::upshift(recip_exp, 7);
    recip_scale_i = aie::bit_xor(recip_scale_i, sign_i);
    aie::vector<bfloat16, 32> recip_scale = aie::vector_cast<bfloat16>(recip_scale_i);

    // Cubic Horner form for reciprocal mantissa approximation.
    aie::vector<bfloat16, 32> z = aie::sub(m, (bfloat16)1.5f);
    aie::accum<accfloat, 32> acc;
    acc.from_vector(c4);
    acc = aie::mac(acc, z, c3);
    aie::vector<bfloat16, 32> h2 = acc.to_vector<bfloat16>();
    acc.from_vector(h2);
    acc = aie::mac(acc, z, c2);
    aie::vector<bfloat16, 32> h1 = acc.to_vector<bfloat16>();
    acc.from_vector(h1);
    acc = aie::mac(acc, z, c1);
    aie::vector<bfloat16, 32> y = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> result = aie::mul(y, recip_scale);
    return result;
}

inline aie::vector<bfloat16, 32> inv_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    const auto nan_mask = is_nan(xi);
    const auto zero_mask = is_zero(xi);
    const auto inf_mask = is_inf(xi);
    const auto sign_mask = aie::lt(xi, (int16_t)0);
    const auto basic_exception_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | zero_mask.to_uint32() | inf_mask.to_uint32());

    aie::vector<bfloat16, 32> result = inv_aie2_bf16_unsafe(x);
    auto result_i = as_int16(result);
    aie::vector<int16_t, 32> result_abs_i = get_abs(result_i);
    const auto overflow_mask = aie::eq(result_abs_i, (int16_t)INF_BF16);
    const auto nonzero_result_mask = aie::gt(result_abs_i, (int16_t)0);
    const auto subnormal_mask = aie::mask<32>::from_uint32(
       nonzero_result_mask.to_uint32() & aie::lt(result_abs_i, (int16_t)MIN_BF16).to_uint32());
    const auto underflow_mask = aie::mask<32>::from_uint32(
        aie::eq(result_abs_i, (int16_t)0).to_uint32() | subnormal_mask.to_uint32());
    const auto finite_input_mask = aie::mask<32>::from_uint32(
        ~(nan_mask.to_uint32() | zero_mask.to_uint32() | inf_mask.to_uint32()));
    const auto finite_overflow_mask = aie::mask<32>::from_uint32(
        overflow_mask.to_uint32() & finite_input_mask.to_uint32());
    const auto finite_underflow_mask = aie::mask<32>::from_uint32(
        underflow_mask.to_uint32() & finite_input_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        basic_exception_mask.to_uint32() |
        finite_overflow_mask.to_uint32() |
        finite_underflow_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);

    aie::vector<int16_t, 32> sat_max_i = aie::select(
        aie::broadcast<int16_t, 32>(MAX_BF16),
        aie::broadcast<int16_t, 32>(MAX_NEG_BF16),
        sign_mask);
    aie::vector<int16_t, 32> sat_min_i = aie::select(
        aie::broadcast<int16_t, 32>(MIN_BF16),
        aie::broadcast<int16_t, 32>(static_cast<int16_t>(0x8080)),
        sign_mask);
    aie::vector<int16_t, 32> signed_inf_i = aie::select(
        aie::broadcast<int16_t, 32>(INF_BF16),
        aie::broadcast<int16_t, 32>(NEG_INF_BF16),
        sign_mask);
    aie::vector<int16_t, 32> signed_zero_i = aie::select(
        aie::broadcast<int16_t, 32>(0x0000),
        aie::broadcast<int16_t, 32>(static_cast<int16_t>(0x8000)),
        sign_mask);

    if (has_exceptions) {
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)NAN_BF16), nan_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_inf_i), zero_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_zero_i), inf_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(sat_max_i), finite_overflow_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(sat_min_i), finite_underflow_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a,
                                                aie::vector<bfloat16, 32> b) {
    auto a_bits = as_int16(a);
    auto b_bits = as_int16(b);
    const auto a_nan_mask = is_nan(a_bits);
    const auto b_nan_mask = is_nan(b_bits);
    const auto a_inf_mask = is_inf(a_bits);
    const auto b_inf_mask = is_inf(b_bits);
    const auto a_zero_mask = is_zero(a_bits);
    const auto b_zero_mask = is_zero(b_bits);
    const auto nan_mask = aie::mask<32>::from_uint32(
        a_nan_mask.to_uint32() | b_nan_mask.to_uint32());
    const auto both_zero_mask = aie::mask<32>::from_uint32(
        a_zero_mask.to_uint32() & b_zero_mask.to_uint32());
    const auto both_inf_mask = aie::mask<32>::from_uint32(
        a_inf_mask.to_uint32() & b_inf_mask.to_uint32());
    const auto div_by_zero_mask = aie::mask<32>::from_uint32(
        (~a_zero_mask.to_uint32()) & b_zero_mask.to_uint32());
    const auto raw_zero_result_mask = aie::mask<32>::from_uint32(
        (a_zero_mask.to_uint32() & ~b_zero_mask.to_uint32()) |
        (~a_inf_mask.to_uint32() & b_inf_mask.to_uint32()));
    const auto raw_inf_result_mask = aie::mask<32>::from_uint32(
        (a_inf_mask.to_uint32() & ~b_inf_mask.to_uint32()) |
        div_by_zero_mask.to_uint32());
    const auto invalid_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | both_zero_mask.to_uint32() | both_inf_mask.to_uint32());
    const auto zero_result_mask = aie::mask<32>::from_uint32(
        raw_zero_result_mask.to_uint32() & ~invalid_mask.to_uint32());
    const auto inf_result_mask = aie::mask<32>::from_uint32(
        raw_inf_result_mask.to_uint32() & ~invalid_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | zero_result_mask.to_uint32() | inf_result_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    const auto sign_mask = aie::lt(aie::bit_xor(a_bits, b_bits), (int16_t)0);
    aie::vector<int16_t, 32> signed_inf_i = aie::select(
        aie::broadcast<int16_t, 32>(INF_BF16),
        aie::broadcast<int16_t, 32>(NEG_INF_BF16),
        sign_mask);
    aie::vector<int16_t, 32> signed_zero_i = aie::select(
        aie::broadcast<int16_t, 32>(0x0000),
        aie::broadcast<int16_t, 32>(static_cast<int16_t>(0x8000)),
        sign_mask);

    aie::vector<bfloat16, 32> result = aie::mul(a, inv_aie2_bf16(b));
    if (has_exceptions) {
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)NAN_BF16), invalid_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_zero_i), zero_result_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_inf_i), inf_result_mask);
    }
    return result;
}

// LOG

inline aie::vector<bfloat16, 32> log2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> c0 = aie::broadcast<bfloat16, 32>(1.3594000154191375f);
    const aie::vector<bfloat16, 32> c1 = aie::broadcast<bfloat16, 32>(-0.6160347301047957f);
    const aie::vector<bfloat16, 32> c2 = aie::broadcast<bfloat16, 32>(0.36865258341573437f);
    auto xi = as_int16(x);

    // Handle subnormals
    const auto subnormal_mask = is_subnormal(xi);
    const aie::vector<bfloat16, 32> x_subnormal_scaled =
        aie::to_vector<bfloat16>(aie::mul(x, (bfloat16)256.0f));
    const aie::vector<bfloat16, 32> x_scaled = aie::select(
        x,
        x_subnormal_scaled,
        subnormal_mask);
    aie::vector<int16_t, 32> exp_adjust = aie::select(
        aie::broadcast<int16_t, 32>(0),
        aie::broadcast<int16_t, 32>(-8),
        subnormal_mask);

    // Core implementation
    xi = as_int16(x_scaled);
    aie::vector<int16_t, 32> exp_int = aie::add(get_exp(xi), exp_adjust);

    aie::vector<int16_t, 32> m_int = aie::bit_or(
        get_mant(xi),
        aie::broadcast<int16_t, 32>(0x3F80));
    aie::vector<bfloat16, 32> m = aie::vector_cast<bfloat16>(m_int);

    // Range adjustment
    auto mask = aie_ge_fast_const(m, (bfloat16)1.5f);

    aie::vector<bfloat16, 32> m_half = aie::mul(m, (bfloat16)0.5f);
    aie::vector<int16_t, 32> m_int_scaled = aie::select(
        m_int,
        aie::vector_cast<int16_t>(m_half),
        mask);
    m = aie::vector_cast<bfloat16>(m_int_scaled);

    exp_int = aie::select(exp_int, aie::add(exp_int, (int16_t)1), mask);

    // Quadratic Horner form.
    aie::vector<bfloat16, 32> m1 = aie::sub(m, (bfloat16)1.125f);
    aie::vector<bfloat16, 32> m2 = aie::sub(m, (bfloat16)1.0f);
    aie::accum<accfloat, 32> acc;
    acc.from_vector(c2);
    acc = aie::mac(acc, m1, c1);
    aie::vector<bfloat16, 32> inner = acc.to_vector<bfloat16>();
    acc.from_vector(inner);
    acc = aie::mac(acc, m1, c0);
    aie::vector<bfloat16, 32> y = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> poly_part = aie::mul(m2, y);

    aie::vector<bfloat16, 32> exp_bf16 = int_to_bfloat16(exp_int);

    return aie::add(exp_bf16, poly_part);
}

inline aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    const auto nan_mask = is_nan(xi);
    const auto zero_mask = is_zero(xi);
    const auto neg_inf_mask = is_inf_neg(xi);
    const auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    const auto neg_mask = aie::mask<32>::from_uint32(
        aie::lt(xi, (int16_t)0).to_uint32() &
        ~zero_mask.to_uint32());
    const auto invalid_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | neg_mask.to_uint32() | neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | zero_mask.to_uint32() | pos_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)1.0f, exception_mask);

    aie::vector<bfloat16,32> result = log2_aie2_bf16_unsafe(x_safe);
    if (has_exceptions) {
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)NAN_BF16), invalid_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)NEG_INF_BF16), zero_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), pos_inf_mask);
    }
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
    return aie_lt_fast(x, (bfloat16)-126.0f);
}

inline aie::mask<32> overflow(aie::vector<bfloat16, 32> x) {
    return aie_gt_fast(x, (bfloat16)128.0f);
}

inline aie::vector<bfloat16, 32> exp2_finite_core_bf16(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> c0 = aie::broadcast<bfloat16, 32>(1.414140369779638f);
    const aie::vector<bfloat16, 32> c1 = aie::broadcast<bfloat16, 32>(0.9802301276020807f);
    const aie::vector<bfloat16, 32> c2 = aie::broadcast<bfloat16, 32>(0.3426560487585981f);
    const aie::vector<bfloat16, 32> c3 = aie::broadcast<bfloat16, 32>(0.07901851764808386f);

    x = flush_subnormal_to_zero(x);

    aie::vector<int16_t, 32> n_i = aie::to_fixed<int16_t>(floor_aie2_bf16(x));
    aie::vector<bfloat16, 32> n_f = int_to_bfloat16(n_i);
    aie::vector<bfloat16, 32> f = aie::sub(aie::sub(x, n_f), (bfloat16)0.5f);
    aie::accum<accfloat, 32> acc;
    acc.from_vector(c3);
    acc = aie::mac(acc, f, c2);
    aie::vector<bfloat16, 32> h2 = acc.to_vector<bfloat16>();
    acc.from_vector(h2);
    acc = aie::mac(acc, f, c1);
    aie::vector<bfloat16, 32> h1 = acc.to_vector<bfloat16>();
    acc.from_vector(h1);
    acc = aie::mac(acc, f, c0);
    aie::vector<bfloat16, 32> y = acc.to_vector<bfloat16>();

    aie::vector<int16_t, 32> exp_bits = aie::upshift(aie::add(n_i, (int16_t)127), 7);
    aie::vector<bfloat16, 32> two_to_n = aie::vector_cast<bfloat16>(exp_bits);
    aie::accum<accfloat, 32> result_acc = aie::mul(two_to_n, y);
    return result_acc.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32> exp2_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    return exp2_finite_core_bf16(x);
}

inline aie::vector<bfloat16, 32> exp2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    const auto nan_mask = is_nan(xi);
    const auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    const auto neg_inf_mask = is_inf_neg(xi);
    const auto uf_mask = underflow(x);
    const auto of_mask = overflow(x);
    const auto special_mask = aie::mask<32>::from_uint32(
        uf_mask.to_uint32() | of_mask.to_uint32() |
        nan_mask.to_uint32() | pos_inf_mask.to_uint32() |
        neg_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> x_safe =
        aie::select(x, (bfloat16)0.0f, special_mask);

    aie::vector<bfloat16, 32> result = exp2_aie2_bf16_unsafe(x_safe);
    if (has_exceptions) {
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), uf_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), of_mask);
        result = aie::select(result, x, nan_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), pos_inf_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), neg_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> exp_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    const auto zero_mask = is_zero(xi);
    const auto nan_mask = is_nan(xi);
    const auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    const auto neg_inf_mask = is_inf_neg(xi);
    const auto uf_mask = aie_lt_fast_const(x, (bfloat16)-92.0f);
    const auto of_mask = aie_gt_fast_const(x, (bfloat16)88.5f);
    const auto special_mask = aie::mask<32>::from_uint32(
        uf_mask.to_uint32() | of_mask.to_uint32() | zero_mask.to_uint32() |
        nan_mask.to_uint32() | pos_inf_mask.to_uint32() |
        neg_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> x_safe =
        aie::select(x, (bfloat16)0.0f, special_mask);

    aie::accum<accfloat, 32> scaled_acc = aie::mul(x_safe, (bfloat16) LOG2_E);
    aie::vector<bfloat16, 32> result = exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());

    if (has_exceptions) {
        result = aie::select(result, x, nan_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), uf_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), of_mask);
        result = aie::select(result, (bfloat16)1.0f, zero_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), pos_inf_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), neg_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> exp10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto xi = as_int16(x);
    const auto zero_mask = is_zero(xi);
    const auto nan_mask = is_nan(xi);
    const auto pos_inf_mask = aie::eq(xi, (int16_t)INF_BF16);
    const auto neg_inf_mask = is_inf_neg(xi);
    const auto uf_mask = aie_lt_fast_const(x, (bfloat16)-37.9296875f);
    const auto of_mask = aie_gt_fast_const(x, (bfloat16)38.53125f);
    const auto special_mask = aie::mask<32>::from_uint32(
        uf_mask.to_uint32() | of_mask.to_uint32() | zero_mask.to_uint32() |
        nan_mask.to_uint32() | pos_inf_mask.to_uint32() |
        neg_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)0.0f, special_mask);

    aie::accum<accfloat, 32> scaled_acc = aie::mul(x_safe, (bfloat16) LOG2_10);
    aie::vector<bfloat16, 32> result = exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());
    if (has_exceptions) {
        result = aie::select(result, x, nan_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), uf_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), of_mask);
        result = aie::select(result, (bfloat16)1.0f, zero_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), pos_inf_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), neg_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> pow_aie2_bf16(aie::vector<bfloat16, 32> base,
                                                aie::vector<bfloat16, 32> exp) {
    auto base_i = as_int16(base);
    auto exp_i = as_int16(exp);
    const auto base_pos_inf_mask = aie::eq(base_i, (int16_t)INF_BF16);
    const auto exp_pos_inf_mask = aie::eq(exp_i, (int16_t)INF_BF16);
    const auto exp_neg_inf_mask = is_inf_neg(exp_i);
    const auto nan_mask = aie::mask<32>::from_uint32(
        is_nan(base_i).to_uint32() | is_nan(exp_i).to_uint32());
    const auto zero_base_mask = is_zero(base_i);
    const auto zero_exp_mask = is_zero(exp_i);
    const auto neg_base_mask = aie::mask<32>::from_uint32(
        aie::lt(base_i, (int16_t)0).to_uint32() & ~zero_base_mask.to_uint32());
    const auto pos_exp_mask = aie_gt_fast_const(exp, (bfloat16)0.0f);
    const auto neg_exp_mask = aie_lt_fast_const(exp, (bfloat16)0.0f);
    const auto one_base_mask = aie_eq_fast_const(base, (bfloat16)1.0f);
    const auto gt_one_base_mask = aie_gt_fast_const(base, (bfloat16)1.0f);
    const auto between_zero_one_mask = aie::mask<32>::from_uint32(
        aie_gt_fast_const(base, (bfloat16)0.0f).to_uint32() &
        aie_lt_fast_const(base, (bfloat16)1.0f).to_uint32());
    const auto invalid_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | neg_base_mask.to_uint32());
    const auto zero_result_mask = aie::mask<32>::from_uint32(
        (zero_base_mask.to_uint32() & pos_exp_mask.to_uint32()) |
        (base_pos_inf_mask.to_uint32() & neg_exp_mask.to_uint32()) |
        (exp_pos_inf_mask.to_uint32() & between_zero_one_mask.to_uint32()) |
        (exp_neg_inf_mask.to_uint32() & gt_one_base_mask.to_uint32()));
    const auto inf_result_mask = aie::mask<32>::from_uint32(
        (zero_base_mask.to_uint32() & neg_exp_mask.to_uint32()) |
        (base_pos_inf_mask.to_uint32() & pos_exp_mask.to_uint32()) |
        (exp_pos_inf_mask.to_uint32() & gt_one_base_mask.to_uint32()) |
        (exp_neg_inf_mask.to_uint32() & between_zero_one_mask.to_uint32()));
    const auto exp_inf_mask = aie::mask<32>::from_uint32(
        exp_pos_inf_mask.to_uint32() | exp_neg_inf_mask.to_uint32());
    const auto one_result_mask = aie::mask<32>::from_uint32(
        zero_exp_mask.to_uint32() |
        one_base_mask.to_uint32() |
        (exp_inf_mask.to_uint32() & one_base_mask.to_uint32()));
    const auto special_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | zero_result_mask.to_uint32() |
        inf_result_mask.to_uint32() | one_result_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> base_safe = aie::select(base, (bfloat16)1.0f, special_mask);
    aie::vector<bfloat16, 32> exp_safe = aie::select(exp, (bfloat16)0.0f, special_mask);

    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(exp_safe, log2_aie2_bf16_unsafe(base_safe));
    aie::vector<bfloat16, 32> result = exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());
    if (has_exceptions) {
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)NAN_BF16), invalid_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)0x0000), zero_result_mask);
        result = aie::select(result, aie::broadcast<bfloat16, 32>((bfloat16)INF_BF16), inf_result_mask);
        result = aie::select(result, (bfloat16)1.0f, one_result_mask);
    }
    return result;
}
