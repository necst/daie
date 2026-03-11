#include "DAIE.h"

static inline aie::vector<bfloat16, 32> bf16_broadcast(unsigned short bits) {
    return aie::vector_cast<bfloat16>(
        aie::broadcast<int16_t, 32>(static_cast<int16_t>(bits)));
}

inline aie::mask<32> is_nan(aie::vector<bfloat16, 32> x) {
    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x);
    aie::vector<int16_t, 32> abs_bits =
        aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x7FFF));
    return aie::gt(abs_bits, (int16_t)INF_BF16);
}

inline aie::mask<32> is_inf(aie::vector<bfloat16, 32> x) {
    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x);
    return aie::eq(xi, (int16_t)INF_BF16);
}

inline aie::mask<32> is_inf_neg(aie::vector<bfloat16, 32> x) {
    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x);
    return aie::eq(xi, (int16_t)NEG_INF_BF16);
}

inline aie::mask<32> is_positive(aie::vector<bfloat16, 32> x) {
    return aie::gt(x, (bfloat16)0.0f);
}

inline aie::mask<32> underflow(aie::vector<bfloat16, 32> x) {
    return aie::lt(x, (bfloat16)-133.0f);
}

inline aie::mask<32> overflow(aie::vector<bfloat16, 32> x) {
    return aie::gt(x, (bfloat16)127.0f);
}


inline aie::vector<bfloat16, 32> inv_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> coeff_v16[5] = {
        aie::broadcast<bfloat16, 32>(0.6666905559823577f),
        aie::broadcast<bfloat16, 32>(-0.44292959888503936f),
        aie::broadcast<bfloat16, 32>(0.29433060174446574f),
        aie::broadcast<bfloat16, 32>(-0.22479706221853601f),
        aie::broadcast<bfloat16, 32>(0.15432614603353006f),
    };

    const auto nan_mask = is_nan(x);
    const auto pos_zero_mask = aie::eq(x, (bfloat16)0.0f);
    const auto neg_zero_mask = aie::eq(aie::vector_cast<int16_t>(x), (int16_t)0x8000);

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
    aie::vector<bfloat16, 32> y = coeff_v16[4];
    y = aie::add(coeff_v16[3], aie::to_vector<bfloat16>(aie::mul(z, y)));
    y = aie::add(coeff_v16[2], aie::to_vector<bfloat16>(aie::mul(z, y)));
    y = aie::add(coeff_v16[1], aie::to_vector<bfloat16>(aie::mul(z, y)));
    y = aie::add(coeff_v16[0], aie::to_vector<bfloat16>(aie::mul(z, y)));

    aie::vector<bfloat16, 32> result = aie::mul(y, recip_scale);
    aie::vector<int16_t, 32> result_i = aie::bit_xor(aie::vector_cast<int16_t>(result), sign_i);
    result = aie::vector_cast<bfloat16>(result_i);
    result = aie::select(result, bf16_broadcast(NAN_BF16), nan_mask);
    result = aie::select(result, bf16_broadcast(INF_BF16), pos_zero_mask);
    result = aie::select(result, bf16_broadcast(INF_BF16), neg_zero_mask);
    return result;
}

inline aie::vector<bfloat16, 32> div_aie2_bf16(aie::vector<bfloat16, 32> a,
                                                aie::vector<bfloat16, 32> b) {
    return aie::mul(a, inv_aie2_bf16(b));
}

inline aie::vector<bfloat16, 32> log2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> coeff_v16[3] = {
        aie::broadcast<bfloat16, 32>(1.3594000154191375f),
        aie::broadcast<bfloat16, 32>(-0.6160347301047957f),
        aie::broadcast<bfloat16, 32>(0.36865258341573437f),
    };

    const auto nan_mask = is_nan(x);
    const auto neg_mask = aie::lt(x, (bfloat16)0.0f);
    const auto zero_mask = aie::eq(x, (bfloat16)0.0f);
    const auto pos_inf_mask = is_inf(x);
    const auto neg_inf_mask = is_inf_neg(x);
    const auto invalid_mask = aie::mask<32>::from_uint32(
        nan_mask.to_uint32() | neg_mask.to_uint32() | neg_inf_mask.to_uint32());

    aie::vector<int16_t, 32> xi = aie::vector_cast<int16_t>(x);

    aie::vector<int16_t, 32> exp_bits = aie::downshift(
        aie::bit_and(xi, aie::broadcast<int16_t, 32>(0x7F80)),
        7);
    aie::vector<int16_t, 32> exp_int = aie::sub(exp_bits, (int16_t)127);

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

    aie::vector<bfloat16, 32> y = coeff_v16[2];
    y = aie::add(coeff_v16[1], aie::to_vector<bfloat16>(aie::mul(m1, y)));
    y = aie::add(coeff_v16[0], aie::to_vector<bfloat16>(aie::mul(m1, y)));

    aie::vector<bfloat16, 32> poly_part = aie::mul(m2, y);

    auto vec_f32 = aie::to_float(exp_int, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> exp_bf16 = acc_f32.to_vector<bfloat16>();

    aie::vector<bfloat16,32> result = aie::add(exp_bf16, poly_part);
    result = aie::select(result, bf16_broadcast(NAN_BF16), invalid_mask);
    result = aie::select(result, bf16_broadcast(NEG_INF_BF16), zero_mask);
    result = aie::select(result, bf16_broadcast(INF_BF16), pos_inf_mask);
    return result;
}

inline aie::vector<bfloat16, 32> ln_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return aie::mul(log2_aie2_bf16(x), (bfloat16)LOG2_E);
}

inline aie::vector<bfloat16, 32> log10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return div_aie2_bf16(log2_aie2_bf16(x), aie::broadcast<bfloat16, 32>(LOG2_10));
}

inline aie::vector<bfloat16, 32> floor_aie2_bf16(aie::vector<bfloat16, 32> x) {
    aie::vector<int16_t, 32> xi = aie::to_fixed<int16_t>(x);
    auto vec_f32 = aie::to_float(xi, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> trunc_x = acc_f32.to_vector<bfloat16>();

    auto needs_dec = aie::gt(trunc_x, x);
    return aie::select(trunc_x, aie::sub(trunc_x, (bfloat16)1.0f), needs_dec);
}

inline aie::vector<bfloat16, 32> ceil_aie2_bf16(aie::vector<bfloat16, 32> x) {
    aie::vector<int16_t, 32> xi = aie::to_fixed<int16_t>(x);
    auto vec_f32 = aie::to_float(xi, 0);
    aie::accum<accfloat, 32> acc_f32(vec_f32);
    aie::vector<bfloat16, 32> trunc_x = acc_f32.to_vector<bfloat16>();

    auto needs_inc = aie::lt(trunc_x, x);
    return aie::select(trunc_x, aie::add(trunc_x, (bfloat16)1.0f), needs_inc);
}

inline aie::vector<bfloat16, 32> exp2_aie2_bf16(aie::vector<bfloat16, 32> x) {
    const aie::vector<bfloat16, 32> coeff_v16[5] = {
        aie::broadcast<bfloat16, 32>(1.0000072813153174),
        aie::broadcast<bfloat16, 32>(0.6929313357134784),
        aie::broadcast<bfloat16, 32>(0.2417100180474044),
        aie::broadcast<bfloat16, 32>(0.05166731198653897),
        aie::broadcast<bfloat16, 32>(0.013676286641421608),
    };

    const auto nan_mask = is_nan(x);
    const auto pos_inf_mask = is_inf(x);
    const auto neg_inf_mask = is_inf_neg(x);
    const auto uf_mask = underflow(x);
    const auto of_mask = overflow(x);

    aie::vector<bfloat16, 32> n_f = floor_aie2_bf16(aie::add(x, (bfloat16)0.5f));
    aie::vector<int16_t, 32> n_i = aie::to_fixed<int16_t>(n_f);
    aie::vector<bfloat16, 32> f = aie::sub(x, n_f);

    aie::vector<bfloat16, 32> y = coeff_v16[4];
    y = aie::add(coeff_v16[3], aie::to_vector<bfloat16>(aie::mul(f, y)));
    y = aie::add(coeff_v16[2], aie::to_vector<bfloat16>(aie::mul(f, y)));
    y = aie::add(coeff_v16[1], aie::to_vector<bfloat16>(aie::mul(f, y)));
    y = aie::add(coeff_v16[0], aie::to_vector<bfloat16>(aie::mul(f, y)));

    aie::vector<int16_t, 32> exp_bits = aie::upshift(aie::add(n_i, (int16_t)127), 7);
    aie::vector<bfloat16, 32> two_to_n = aie::vector_cast<bfloat16>(exp_bits);
    aie::vector<bfloat16, 32> result = aie::mul(two_to_n, y);

    result = aie::select(result, bf16_broadcast(NAN_BF16), nan_mask);
    result = aie::select(result, bf16_broadcast(INF_BF16), pos_inf_mask);
    result = aie::select(result, bf16_broadcast(0x0000), neg_inf_mask);
    result = aie::select(result, bf16_broadcast(0x0000), uf_mask);
    result = aie::select(result, bf16_broadcast(INF_BF16), of_mask);
    return result;
}

inline aie::vector<bfloat16, 32> exp_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return exp2_aie2_bf16(aie::mul(x, (bfloat16)LOG2_E));
}

inline aie::vector<bfloat16, 32> exp10_aie2_bf16(aie::vector<bfloat16, 32> x) {
    return exp2_aie2_bf16(aie::mul(x, (bfloat16)LOG2_10));
}

inline aie::vector<bfloat16, 32> pow_aie2_bf16(aie::vector<bfloat16, 32> base,
                                                aie::vector<bfloat16, 32> exp) {
    return exp2_aie2_bf16(aie::mul(exp, log2_aie2_bf16(base)));
}
