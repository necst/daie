#include "DAIE.h"

static inline aie::vector<bfloat16, 32> bf16_broadcast(unsigned short bits) {
    return aie::vector_cast<bfloat16>(
        aie::broadcast<int16_t, 32>(static_cast<int16_t>(bits)));
}

static inline aie::vector<bfloat16, 32> flush_subnormal_to_zero(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    return aie::select(x, (bfloat16)0.0f, cls.subnormal_mask);
}

static inline bool any_lane(aie::mask<32> mask) {
    return mask.to_uint32() != 0;
}

inline Bf16Classify32 classify_bf16(aie::vector<bfloat16, 32> x) {
    Bf16Classify32 cls;
    cls.bits = aie::vector_cast<int16_t>(x);
    cls.abs_bits = aie::bit_and(cls.bits, aie::broadcast<int16_t, 32>(0x7FFF));
    cls.nan_mask = aie::gt(cls.abs_bits, (int16_t)INF_BF16);
    cls.pos_inf_mask = aie::eq(cls.bits, (int16_t)INF_BF16);
    cls.neg_inf_mask = aie::eq(cls.bits, (int16_t)NEG_INF_BF16);
    cls.neg_mask = aie::lt(x, (bfloat16)0.0f);
    cls.zero_mask = aie::eq(cls.abs_bits, (int16_t)0);
    const auto nonzero_mask = aie::gt(cls.abs_bits, (int16_t)0);
    cls.subnormal_mask = aie::mask<32>::from_uint32(
        nonzero_mask.to_uint32() & aie::lt(cls.abs_bits, (int16_t)MIN_BF16).to_uint32());
    return cls;
}

inline aie::mask<32> is_nan(aie::vector<bfloat16, 32> x) {
    return classify_bf16(x).nan_mask;
}

inline aie::mask<32> is_inf(aie::vector<bfloat16, 32> x) {
    return classify_bf16(x).pos_inf_mask;
}

inline aie::mask<32> is_inf_neg(aie::vector<bfloat16, 32> x) {
    return classify_bf16(x).neg_inf_mask;
}

inline aie::mask<32> is_positive(aie::vector<bfloat16, 32> x) {
    return aie::gt(x, (bfloat16)0.0f);
}

inline aie::mask<32> underflow(aie::vector<bfloat16, 32> x) {
    // Flush-to-zero semantics: anything below the smallest normal bf16 maps to 0.
    return aie::lt(x, (bfloat16)-126.0f);
}

inline aie::mask<32> overflow(aie::vector<bfloat16, 32> x) {
    // Keep the exponent construction in-range; exp2 uses floor-based splitting below.
    return aie::ge(x, (bfloat16)128.0f);
}


inline aie::vector<bfloat16, 32> inv_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> c1 = aie::broadcast<bfloat16, 32>(-0.44292959888503936f);
    const aie::vector<bfloat16, 32> c2 = aie::broadcast<bfloat16, 32>(0.29433060174446574f);
    const aie::vector<bfloat16, 32> c3 = aie::broadcast<bfloat16, 32>(-0.22479706221853601f);
    const aie::vector<bfloat16, 32> c4 = aie::broadcast<bfloat16, 32>(0.15432614603353006f);

    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x);

    aie::vector<int16_t, 32> exp_bits = aie::downshift(
        aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x7F80)),
        7);
    aie::vector<int16_t, 32> recip_exp = aie::sub(
        aie::broadcast<int16_t, 32>(254),
        exp_bits);
    aie::vector<int16_t, 32> recip_scale_i = aie::upshift(recip_exp, 7);
    aie::vector<bfloat16, 32> recip_scale = aie::vector_cast<bfloat16>(recip_scale_i);

    aie::vector<int16_t, 32> m_int = aie::bit_or(
        aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x007F)),
        aie::broadcast<int16_t, 32>(0x3F80));
    aie::vector<bfloat16, 32> m = aie::vector_cast<bfloat16>(m_int);

    aie::vector<int16_t, 32> sign_i = aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x8000));

    aie::vector<bfloat16, 32> z = aie::sub(m, (bfloat16)1.5f);
    aie::accum<accfloat, 32> acc;
    aie::vector<bfloat16, 32> z2 = aie::mul(z, z).to_vector<bfloat16>();

    acc.from_vector(c3);
    acc = aie::mac(acc, z, c4);
    aie::vector<bfloat16, 32> p1 = acc.to_vector<bfloat16>();

    acc.from_vector(c1);
    acc = aie::mac(acc, z, c2);
    aie::vector<bfloat16, 32> p0 = acc.to_vector<bfloat16>();

    acc.from_vector(p0);
    acc = aie::mac(acc, z2, p1);
    aie::vector<bfloat16, 32> y = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> result = aie::mul(y, recip_scale);
    aie::vector<int16_t, 32> result_i = aie::bit_xor(aie::vector_cast<int16_t>(result), sign_i);

    result = aie::vector_cast<bfloat16>(result_i);
    return result;
}

inline aie::vector<bfloat16, 32> inv_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const auto cls = classify_bf16(x);
    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x);
    const auto nan_mask = cls.nan_mask;
    const auto zero_mask = cls.zero_mask;
    const auto inf_mask = aie::mask<32>::from_uint32(
        cls.pos_inf_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto sign_mask = aie::lt(xi, (int16_t)0);
    const auto basic_exception_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | zero_mask.to_uint32() | inf_mask.to_uint32());

    aie::vector<bfloat16, 32> result = inv_aie2_bf16_unsafe(x);
    aie::vector<int16_t, 32> result_i = aie::vector_cast<int16_t>(result);
    aie::vector<int16_t, 32> result_abs_i =
        aie::bit_and(result_i, aie::broadcast<int16_t, 32>(0x7FFF));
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
        result = aie::select(result, bf16_broadcast(NAN_BF16), nan_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_inf_i), zero_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_zero_i), inf_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(sat_max_i), finite_overflow_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(sat_min_i), finite_underflow_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a,
                                                aie::vector<bfloat16, 32> b) {
    const auto a_cls = classify_bf16(a);
    const auto b_cls = classify_bf16(b);
    const auto nan_mask = aie::mask<32>::from_uint32(
        a_cls.nan_mask.to_uint32() | b_cls.nan_mask.to_uint32());
    const auto a_inf_mask = aie::mask<32>::from_uint32(
        a_cls.pos_inf_mask.to_uint32() | a_cls.neg_inf_mask.to_uint32());
    const auto b_inf_mask = aie::mask<32>::from_uint32(
        b_cls.pos_inf_mask.to_uint32() | b_cls.neg_inf_mask.to_uint32());
    const auto both_zero_mask = aie::mask<32>::from_uint32(
        a_cls.zero_mask.to_uint32() & b_cls.zero_mask.to_uint32());
    const auto both_inf_mask = aie::mask<32>::from_uint32(
        a_inf_mask.to_uint32() & b_inf_mask.to_uint32());
    const auto div_by_zero_mask = aie::mask<32>::from_uint32(
        (~a_cls.zero_mask.to_uint32()) & b_cls.zero_mask.to_uint32());
    const auto raw_zero_result_mask = aie::mask<32>::from_uint32(
        (a_cls.zero_mask.to_uint32() & ~b_cls.zero_mask.to_uint32()) |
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

    aie::vector<int16_t, 32> a_bits = aie::vector_cast<int16_t>(a);
    aie::vector<int16_t, 32> b_bits = aie::vector_cast<int16_t>(b);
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
        result = aie::select(result, bf16_broadcast(NAN_BF16), invalid_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_zero_i), zero_result_mask);
        result = aie::select(result, aie::vector_cast<bfloat16>(signed_inf_i), inf_result_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> log2_finite_core_bf16(aie::vector<bfloat16, 32> x) {
    const auto cls = classify_bf16(x);
    const aie::vector<bfloat16, 32> c0 = aie::broadcast<bfloat16, 32>(1.3594000154191375f);
    const aie::vector<bfloat16, 32> c1 = aie::broadcast<bfloat16, 32>(-0.6160347301047957f);
    const aie::vector<bfloat16, 32> c2 = aie::broadcast<bfloat16, 32>(0.36865258341573437f);
    const aie::vector<bfloat16, 32> x_subnormal_scaled =
        aie::to_vector<bfloat16>(aie::mul(x, (bfloat16)256.0f));
    const aie::vector<bfloat16, 32> x_scaled = aie::select(
        x,
        x_subnormal_scaled,
        cls.subnormal_mask);
    const aie::vector<int16_t, 32> exp_adjust = aie::select(
        aie::broadcast<int16_t, 32>(0),
        aie::broadcast<int16_t, 32>(-8),
        cls.subnormal_mask);

    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x_scaled);

    aie::vector<int16_t, 32> exp_bits = aie::downshift(
        aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x7F80)),
        7);
    aie::vector<int16_t, 32> exp_int = aie::add(
        aie::sub(exp_bits, (int16_t)127),
        exp_adjust);

    aie::vector<int16_t, 32> m_int = aie::bit_or(
        aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x007F)),
        aie::broadcast<int16_t, 32>(0x3F80));
    aie::vector<bfloat16, 32> m = aie::vector_cast<bfloat16>(m_int);

    auto mask = aie::ge(m, (bfloat16)1.5f);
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
    acc = aie::mac(acc, m1, c2);
    aie::vector<bfloat16, 32> inner = acc.to_vector<bfloat16>();

    acc.from_vector(c0);
    acc = aie::mac(acc, m1, inner);
    aie::vector<bfloat16, 32> y = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> poly_part = aie::mul(m2, y);

    auto vec_f32 = aie::to_float(exp_int, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> exp_bf16 = acc_f32.to_vector<bfloat16>();

    return aie::add(exp_bf16, poly_part);
}

inline aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    const auto invalid_mask = aie::mask<32>::from_uint32(
        cls.nan_mask.to_uint32() | cls.neg_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | cls.zero_mask.to_uint32() | cls.pos_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)1.0f, exception_mask);

    aie::vector<bfloat16,32> result = log2_finite_core_bf16(x_safe);
    if (has_exceptions) {
        result = aie::select(result, bf16_broadcast(NAN_BF16), invalid_mask);
        result = aie::select(result, bf16_broadcast(NEG_INF_BF16), cls.zero_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), cls.pos_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> ln_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    const auto invalid_mask = aie::mask<32>::from_uint32(
        cls.nan_mask.to_uint32() | cls.neg_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | cls.zero_mask.to_uint32() | cls.pos_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)1.0f, exception_mask);

    aie::vector<bfloat16, 32> result =
        aie::mul(log2_finite_core_bf16(x_safe), (bfloat16)0.6931471805599453f);
    if (has_exceptions) {
        result = aie::select(result, bf16_broadcast(NAN_BF16), invalid_mask);
        result = aie::select(result, bf16_broadcast(NEG_INF_BF16), cls.zero_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), cls.pos_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> log10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    const auto invalid_mask = aie::mask<32>::from_uint32(
        cls.nan_mask.to_uint32() | cls.neg_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | cls.zero_mask.to_uint32() | cls.pos_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)1.0f, exception_mask);

    aie::vector<bfloat16, 32> result = aie::mul(
        log2_finite_core_bf16(x_safe),
        (bfloat16)0.3010299956639812f);
    if (has_exceptions) {
        result = aie::select(result, bf16_broadcast(NAN_BF16), invalid_mask);
        result = aie::select(result, bf16_broadcast(NEG_INF_BF16), cls.zero_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), cls.pos_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> floor_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const auto cls = classify_bf16(x);
    const auto range_mask = aie::mask<32>::from_uint32(
        aie::ge(x, (bfloat16)32768.0f).to_uint32() |
        aie::le(x, (bfloat16)-32768.0f).to_uint32());
    const auto inf_mask = aie::mask<32>::from_uint32(
        cls.pos_inf_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        cls.nan_mask.to_uint32() | inf_mask.to_uint32() | range_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)0.0f, exception_mask);

    aie::vector<int16_t, 32> xi = aie::to_fixed<int16_t>(x_safe);
    auto vec_f32 = aie::to_float(xi, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> trunc_x = acc_f32.to_vector<bfloat16>();

    auto needs_dec = aie::gt(trunc_x, x_safe);
    aie::vector<bfloat16, 32> result =
        aie::select(trunc_x, aie::sub(trunc_x, (bfloat16)1.0f), needs_dec);
    if (has_exceptions) {
        result = aie::select(result, x, exception_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> ceil_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const auto cls = classify_bf16(x);
    const auto range_mask = aie::mask<32>::from_uint32(
        aie::ge(x, (bfloat16)32768.0f).to_uint32() |
        aie::le(x, (bfloat16)-32768.0f).to_uint32());
    const auto inf_mask = aie::mask<32>::from_uint32(
        cls.pos_inf_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        cls.nan_mask.to_uint32() | inf_mask.to_uint32() | range_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)0.0f, exception_mask);

    aie::vector<int16_t, 32> xi = aie::to_fixed<int16_t>(x_safe);
    auto vec_f32 = aie::to_float(xi, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> trunc_x = acc_f32.to_vector<bfloat16>();

    auto needs_inc = aie::lt(trunc_x, x_safe);
    aie::vector<bfloat16, 32> result =
        aie::select(trunc_x, aie::add(trunc_x, (bfloat16)1.0f), needs_inc);
    if (has_exceptions) {
        result = aie::select(result, x, exception_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> round_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const auto cls = classify_bf16(x);
    const auto range_mask = aie::mask<32>::from_uint32(
        aie::ge(x, (bfloat16)32768.0f).to_uint32() |
        aie::le(x, (bfloat16)-32768.0f).to_uint32());
    const auto inf_mask = aie::mask<32>::from_uint32(
        cls.pos_inf_mask.to_uint32() | cls.neg_inf_mask.to_uint32());
    const auto exception_mask = aie::mask<32>::from_uint32(
        cls.nan_mask.to_uint32() | inf_mask.to_uint32() | range_mask.to_uint32());
    const bool has_exceptions = any_lane(exception_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)0.0f, exception_mask);

    aie::vector<int16_t, 32> xi = aie::to_fixed<int16_t>(x_safe);
    auto vec_f32 = aie::to_float(xi, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> trunc_x = acc_f32.to_vector<bfloat16>();

    aie::vector<bfloat16, 32> frac = aie::sub(x_safe, trunc_x);
    const auto round_up = aie::ge(frac, (bfloat16)0.5f);
    const auto round_down = aie::le(frac, (bfloat16)-0.5f);

    aie::vector<bfloat16, 32> rounded = aie::select(trunc_x, aie::add(trunc_x, (bfloat16)1.0f), round_up);
    rounded = aie::select(rounded, aie::sub(rounded, (bfloat16)1.0f), round_down);
    if (has_exceptions) {
        rounded = aie::select(rounded, x, exception_mask);
    }
    return rounded;
}

inline aie::vector<bfloat16, 32> exp2_finite_core_bf16(aie::vector<bfloat16, 32> x) {
    x = flush_subnormal_to_zero(x);
    const aie::vector<bfloat16, 32> c0 = aie::broadcast<bfloat16, 32>(1.414140369779638f);
    const aie::vector<bfloat16, 32> c1 = aie::broadcast<bfloat16, 32>(0.9802301276020807f);
    const aie::vector<bfloat16, 32> c2 = aie::broadcast<bfloat16, 32>(0.3426560487585981f);
    const aie::vector<bfloat16, 32> c3 = aie::broadcast<bfloat16, 32>(0.07901851764808386f);

    aie::vector<bfloat16, 32> n_f = floor_aie2_bf16(x);
    aie::vector<int16_t, 32> n_i = aie::to_fixed<int16_t>(n_f);
    aie::vector<bfloat16, 32> f = aie::sub(aie::sub(x, n_f), (bfloat16)0.5f);

    aie::accum<accfloat, 32> acc;
    aie::vector<bfloat16, 32> f2 = aie::mul(f, f).to_vector<bfloat16>();

    acc.from_vector(c2);
    acc = aie::mac(acc, f, c3);
    aie::vector<bfloat16, 32> p1 = acc.to_vector<bfloat16>();

    acc.from_vector(c0);
    acc = aie::mac(acc, f, c1);
    aie::vector<bfloat16, 32> p0 = acc.to_vector<bfloat16>();

    acc.from_vector(p0);
    acc = aie::mac(acc, f2, p1);
    aie::vector<bfloat16, 32> y = acc.to_vector<bfloat16>();

    aie::vector<int16_t, 32> exp_bits = aie::upshift(aie::add(n_i, (int16_t)127), 7);
    aie::vector<bfloat16, 32> two_to_n = aie::vector_cast<bfloat16>(exp_bits);
    aie::accum<accfloat, 32> result_acc = aie::mul(two_to_n, y);
    return result_acc.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, 32> exp2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    const auto uf_mask = underflow(x);
    const auto of_mask = overflow(x);
    const auto special_mask = aie::mask<32>::from_uint32(
        uf_mask.to_uint32() | of_mask.to_uint32() |
        cls.nan_mask.to_uint32() | cls.pos_inf_mask.to_uint32() |
        cls.neg_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> x_safe =
        aie::select(x, (bfloat16)0.0f, special_mask);

    aie::vector<bfloat16, 32> result = exp2_finite_core_bf16(x_safe);
    if (has_exceptions) {
        result = aie::select(result, bf16_broadcast(0x0000), uf_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), of_mask);
        result = aie::select(result, x, cls.nan_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), cls.pos_inf_mask);
        result = aie::select(result, bf16_broadcast(0x0000), cls.neg_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> exp_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    const auto uf_mask = aie::lt(x, (bfloat16)-92.0f);
    const auto of_mask = aie::gt(x, (bfloat16)88.5f);
    const auto special_mask = aie::mask<32>::from_uint32(
        uf_mask.to_uint32() | of_mask.to_uint32() | cls.zero_mask.to_uint32() |
        cls.nan_mask.to_uint32() | cls.pos_inf_mask.to_uint32() |
        cls.neg_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> x_safe =
        aie::select(x, (bfloat16)0.0f, special_mask);

    aie::accum<accfloat, 32> scaled_acc = aie::mul(x_safe, (bfloat16) LOG2_E);
    aie::vector<bfloat16, 32> result =
        exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());

    if (has_exceptions) {
        result = aie::select(result, x, cls.nan_mask);
        result = aie::select(result, bf16_broadcast(0x0000), uf_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), of_mask);
        result = aie::select(result, (bfloat16)1.0f, cls.zero_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), cls.pos_inf_mask);
        result = aie::select(result, bf16_broadcast(0x0000), cls.neg_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> exp10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    auto cls = classify_bf16(x);
    const auto uf_mask = aie::lt(x, (bfloat16)-37.9296875f);
    const auto of_mask = aie::gt(x, (bfloat16)38.53125f);
    const auto special_mask = aie::mask<32>::from_uint32(
        uf_mask.to_uint32() | of_mask.to_uint32() | cls.zero_mask.to_uint32() |
        cls.nan_mask.to_uint32() | cls.pos_inf_mask.to_uint32() |
        cls.neg_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> x_safe = aie::select(x, (bfloat16)0.0f, special_mask);

    aie::accum<accfloat, 32> scaled_acc = aie::mul(x_safe, (bfloat16) LOG2_10);
    aie::vector<bfloat16, 32> result = exp2_aie2_bf16(scaled_acc.to_vector<bfloat16>());
    if (has_exceptions) {
        result = aie::select(result, x, cls.nan_mask);
        result = aie::select(result, bf16_broadcast(0x0000), uf_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), of_mask);
        result = aie::select(result, (bfloat16)1.0f, cls.zero_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), cls.pos_inf_mask);
        result = aie::select(result, bf16_broadcast(0x0000), cls.neg_inf_mask);
    }
    return result;
}

inline aie::vector<bfloat16, 32> pow_aie2_bf16(aie::vector<bfloat16, 32> base,
                                                aie::vector<bfloat16, 32> exp) {
    const auto base_cls = classify_bf16(base);
    const auto exp_cls = classify_bf16(exp);
    const auto base_inf_mask = aie::mask<32>::from_uint32(
        base_cls.pos_inf_mask.to_uint32() | base_cls.neg_inf_mask.to_uint32());
    const auto exp_inf_mask = aie::mask<32>::from_uint32(
        exp_cls.pos_inf_mask.to_uint32() | exp_cls.neg_inf_mask.to_uint32());
    const auto nan_mask = aie::mask<32>::from_uint32(
        base_cls.nan_mask.to_uint32() | exp_cls.nan_mask.to_uint32());
    const auto neg_base_mask = aie::mask<32>::from_uint32(
        base_cls.neg_mask.to_uint32() & ~base_cls.zero_mask.to_uint32());
    const auto zero_exp_mask = exp_cls.zero_mask;
    const auto zero_base_mask = base_cls.zero_mask;
    const auto pos_exp_mask = aie::gt(exp, (bfloat16)0.0f);
    const auto neg_exp_mask = aie::lt(exp, (bfloat16)0.0f);
    const auto one_base_mask = aie::eq(base, (bfloat16)1.0f);
    const auto gt_one_base_mask = aie::gt(base, (bfloat16)1.0f);
    const auto between_zero_one_mask = aie::mask<32>::from_uint32(
        aie::gt(base, (bfloat16)0.0f).to_uint32() &
        aie::lt(base, (bfloat16)1.0f).to_uint32());
    const auto invalid_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | neg_base_mask.to_uint32());
    const auto zero_result_mask = aie::mask<32>::from_uint32(
        (zero_base_mask.to_uint32() & pos_exp_mask.to_uint32()) |
        (base_cls.pos_inf_mask.to_uint32() & neg_exp_mask.to_uint32()) |
        (exp_cls.pos_inf_mask.to_uint32() & between_zero_one_mask.to_uint32()) |
        (exp_cls.neg_inf_mask.to_uint32() & gt_one_base_mask.to_uint32()));
    const auto inf_result_mask = aie::mask<32>::from_uint32(
        (zero_base_mask.to_uint32() & neg_exp_mask.to_uint32()) |
        (base_cls.pos_inf_mask.to_uint32() & pos_exp_mask.to_uint32()) |
        (exp_cls.pos_inf_mask.to_uint32() & gt_one_base_mask.to_uint32()) |
        (exp_cls.neg_inf_mask.to_uint32() & between_zero_one_mask.to_uint32()));
    const auto one_result_mask = aie::mask<32>::from_uint32(
        zero_exp_mask.to_uint32() |
        one_base_mask.to_uint32() |
        (exp_inf_mask.to_uint32() & one_base_mask.to_uint32()));
    const auto special_mask = aie::mask<32>::from_uint32(
        invalid_mask.to_uint32() | zero_result_mask.to_uint32() |
        inf_result_mask.to_uint32() | one_result_mask.to_uint32() |
        base_inf_mask.to_uint32() | exp_inf_mask.to_uint32());
    const bool has_exceptions = any_lane(special_mask);
    aie::vector<bfloat16, 32> base_safe = aie::select(base, (bfloat16)1.0f, special_mask);
    aie::vector<bfloat16, 32> exp_safe = aie::select(exp, (bfloat16)0.0f, special_mask);

    aie::vector<bfloat16, 32> result =
        exp2_aie2_bf16(aie::mul(exp_safe, log2_aie2_bf16(base_safe)));
    if (has_exceptions) {
        result = aie::select(result, bf16_broadcast(NAN_BF16), invalid_mask);
        result = aie::select(result, bf16_broadcast(0x0000), zero_result_mask);
        result = aie::select(result, bf16_broadcast(INF_BF16), inf_result_mask);
        result = aie::select(result, (bfloat16)1.0f, one_result_mask);
    }
    return result;
}
