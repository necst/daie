#pragma once
// Snapshot of FP32 helpers, e^x core and checked wrapper from DAIE.c.
#include "inverse_daie_types.h"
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
inline aie::vector<int32_t, 8> get_mant_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, MANT_MASK_VEC);
}

inline aie::mask<8> is_nan_i(aie::vector<int32_t, 8> xi) {
    auto exp_mask = aie::eq(aie::bit_and(xi, EXP_MASK_VEC), INF_VEC);
    auto mant_mask = aie::gt(get_mant_i(xi), ZERO_VEC);
    return exp_mask & mant_mask;
}
#define DAIE_LN2_HI       0.693359375f              /* 9 trailing zero mantissa bits */
#define DAIE_LN2_LO       (-2.1219444005469057e-04f)
#define DAIE_LOG10_2_HI   0.301025390625f           /* 13 trailing zero mantissa bits */
#define DAIE_LOG10_2_LO   4.6050389811952976e-06f

inline aie::vector<float, 8> exp_e_finite_core(aie::vector<float, 8> x,
                                               aie::vector<int32_t, 8> k_bias) {
    // poly(r) ~= e^r on r in [-ln2/2, ln2/2].
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.0000000009203065f),
        aie::broadcast<float, 8>(1.000000026303844f),
        aie::broadcast<float, 8>(0.49999989139419376f),
        aie::broadcast<float, 8>(0.1666646175061993f),
        aie::broadcast<float, 8>(0.04166889555438921f),
        aie::broadcast<float, 8>(0.00837151401165137f),
        aie::broadcast<float, 8>(0.0013794039464323738f),
    };
    aie::vector<int32_t, 8> k_i =
        aie::to_fixed<int32_t>(aie::mul(x, LOG2_E).to_vector<float>());
    auto k_f = int_to_float(k_i);
    auto r = aie::sub(x, aie::mul(k_f, DAIE_LN2_HI).to_vector<float>());
    r = aie::sub(r, aie::mul(k_f, DAIE_LN2_LO).to_vector<float>());
    auto y = horner_fp32(r, coeffs);
    aie::vector<int32_t, 8> exp_bits =
        aie::upshift(aie::add(aie::add(k_i, k_bias), (int32_t)127), 23);
    auto two_to_k = aie::vector_cast<float>(exp_bits);
    return aie::mul(two_to_k, y).to_vector<float>();
}
/* Wrap a finite core with the special-case machinery from exp2_aie2_bf16: NaN
 * propagation, underflow to +0, overflow to +Inf, and correction paths for
 * subnormal outputs and the top boundary (k += 24 / -1, output scaled by 2^-24
 * / 2). Thresholds are the base-2 ones (-150,128,-126,127.5) mapped into the
 * base's own x-domain by multiplying by log(base)/log(2). Templated on the core
 * so it inlines with no runtime function pointer. */
template <aie::vector<float, 8> (*Core)(aie::vector<float, 8>,
                                        aie::vector<int32_t, 8>)>
inline aie::vector<float, 8> exp_base_aie2_bf16(aie::vector<float, 8> x,
                                                float uf_thr, float of_thr,
                                                float sub_thr, float high_thr) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto uf_mask = aie::le(x, uf_thr);
    auto of_mask = aie::ge(x, of_thr);
    auto subnormal_output_mask = aie::lt(x, sub_thr) & ~uf_mask;
    auto high_boundary_mask = aie::ge(x, high_thr) & ~of_mask;

    auto special_mask = uf_mask | of_mask | nan_mask;
    auto slow_mask = special_mask | subnormal_output_mask | high_boundary_mask;
    if (slow_mask.empty()) {
        return Core(x, aie::broadcast<int32_t, 8>(0));
    }

    // Zero special lanes so to_fixed() never sees Inf/NaN; the values are
    // overwritten by the final selects anyway.
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(0.0f), special_mask);

    // Steer the exponent by an integer bias (exact) instead of shifting x.
    aie::vector<int32_t, 8> k_bias = aie::broadcast<int32_t, 8>(0);
    k_bias = aie::select(k_bias, aie::broadcast<int32_t, 8>(24), subnormal_output_mask);
    k_bias = aie::select(k_bias, aie::broadcast<int32_t, 8>(-1), high_boundary_mask);

    auto result = Core(x_safe, k_bias);

    auto output_scale = aie::broadcast<float, 8>(1.0f);
    output_scale = aie::select(output_scale,
        aie::broadcast<float, 8>(5.9604644775390625e-08f), subnormal_output_mask);
    output_scale = aie::select(output_scale,
        aie::broadcast<float, 8>(2.0f), high_boundary_mask);
    result = aie::mul(result, output_scale).to_vector<float>();

    result = aie::select(result, 0.0f, uf_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), of_mask);
    result = aie::select(result, x, nan_mask);
    return result;
}
inline aie::vector<float, 8> exp_aie2_bf16(aie::vector<float, 8> x) {
    // Base-2 thresholds * ln2: uf -150, of 128, sub -126, high 127.5.
    return exp_base_aie2_bf16<exp_e_finite_core>(
        x, -103.972077f, 88.722839f, -87.336545f, 88.376266f);
}
