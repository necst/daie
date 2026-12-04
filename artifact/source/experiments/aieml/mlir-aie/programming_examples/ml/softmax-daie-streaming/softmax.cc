//===- softmax.cc --------------------------------------------*- C++ -*-===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#define SM_VEC_LEN 32
#define SOFTMAX_ALWAYS_INLINE inline __attribute__((always_inline))

using namespace aie;

namespace {

constexpr float kLog2E = 1.4426950408889634f;
constexpr int16_t kSignMaskBf16 = static_cast<int16_t>(0x8000);
constexpr int16_t kExpMaskBf16 = static_cast<int16_t>(0x7F80);
constexpr int16_t kMantMaskBf16 = static_cast<int16_t>(0x007F);
constexpr int16_t kMantOneBf16 = static_cast<int16_t>(0x3F80);

struct SoftmaxDaieConstants {
  aie::vector<bfloat16, SM_VEC_LEN> exp_c0;
  aie::vector<bfloat16, SM_VEC_LEN> exp_c1;
  aie::vector<bfloat16, SM_VEC_LEN> exp_c2;
  aie::vector<bfloat16, SM_VEC_LEN> inv_c0;
  aie::vector<bfloat16, SM_VEC_LEN> inv_c1;
  aie::vector<bfloat16, SM_VEC_LEN> inv_c2;
  aie::vector<int16_t, SM_VEC_LEN> sign_mask;
  aie::vector<int16_t, SM_VEC_LEN> exp_mask;
  aie::vector<int16_t, SM_VEC_LEN> mant_mask;
  aie::vector<int16_t, SM_VEC_LEN> mant_one;
  aie::vector<int16_t, SM_VEC_LEN> inv_exp_bias;

  SoftmaxDaieConstants()
      : exp_c0(aie::broadcast<bfloat16, SM_VEC_LEN>(
            (bfloat16)1.000836353724743f)),
        exp_c1(aie::broadcast<bfloat16, SM_VEC_LEN>(
            (bfloat16)0.7035694388244741f)),
        exp_c2(aie::broadcast<bfloat16, SM_VEC_LEN>(
            (bfloat16)0.23693439403334715f)),
        inv_c0(aie::broadcast<bfloat16, SM_VEC_LEN>(
            (bfloat16)0.6642146345163362f)),
        inv_c1(aie::broadcast<bfloat16, SM_VEC_LEN>(
            (bfloat16)-0.4852723651554719f)),
        inv_c2(aie::broadcast<bfloat16, SM_VEC_LEN>(
            (bfloat16)0.34313509114629925f)),
        sign_mask(aie::broadcast<int16_t, SM_VEC_LEN>(kSignMaskBf16)),
        exp_mask(aie::broadcast<int16_t, SM_VEC_LEN>(kExpMaskBf16)),
        mant_mask(aie::broadcast<int16_t, SM_VEC_LEN>(kMantMaskBf16)),
        mant_one(aie::broadcast<int16_t, SM_VEC_LEN>(kMantOneBf16)),
        inv_exp_bias(aie::broadcast<int16_t, SM_VEC_LEN>((int16_t)254)) {}
};

SOFTMAX_ALWAYS_INLINE const SoftmaxDaieConstants &softmax_daie_constants() {
  static const SoftmaxDaieConstants constants;
  return constants;
}

SOFTMAX_ALWAYS_INLINE aie::vector<int16_t, SM_VEC_LEN>
as_int16(aie::vector<bfloat16, SM_VEC_LEN> v) {
  return aie::vector_cast<int16_t>(v);
}

SOFTMAX_ALWAYS_INLINE aie::vector<int16_t, SM_VEC_LEN>
get_exp_bits_i(aie::vector<int16_t, SM_VEC_LEN> xi,
               const SoftmaxDaieConstants &k) {
  return aie::downshift(aie::bit_and(xi, k.exp_mask), 7);
}

SOFTMAX_ALWAYS_INLINE aie::vector<int16_t, SM_VEC_LEN>
get_mant_i(aie::vector<int16_t, SM_VEC_LEN> xi,
           const SoftmaxDaieConstants &k) {
  return aie::bit_and(xi, k.mant_mask);
}

SOFTMAX_ALWAYS_INLINE aie::vector<int16_t, SM_VEC_LEN>
get_sign_i(aie::vector<int16_t, SM_VEC_LEN> xi,
           const SoftmaxDaieConstants &k) {
  return aie::bit_and(xi, k.sign_mask);
}

SOFTMAX_ALWAYS_INLINE aie::vector<bfloat16, SM_VEC_LEN>
get_mant(aie::vector<int16_t, SM_VEC_LEN> xi,
         const SoftmaxDaieConstants &k) {
  return aie::vector_cast<bfloat16>(
      aie::bit_or(get_mant_i(xi, k), k.mant_one));
}

SOFTMAX_ALWAYS_INLINE aie::vector<bfloat16, SM_VEC_LEN>
int_to_bfloat16(aie::vector<int16_t, SM_VEC_LEN> x) {
  auto vec_f32 = aie::to_float(x, 0);
  aie::accum<accfloat, SM_VEC_LEN> acc(vec_f32);
  return acc.to_vector<bfloat16>();
}

SOFTMAX_ALWAYS_INLINE aie::vector<bfloat16, SM_VEC_LEN>
softmax_exp2_unsafe(aie::vector<bfloat16, SM_VEC_LEN> x,
                    const SoftmaxDaieConstants &k) {
  auto x_shifted = aie::add(x, (bfloat16)0.5f);
  auto n_i = aie::to_fixed<int16_t>(x_shifted);
  auto n_f = int_to_bfloat16(n_i);
  auto f = aie::sub(x, n_f);

  aie::accum<accfloat, SM_VEC_LEN> acc;
  acc.from_vector(k.exp_c1);
  acc = aie::mac(acc, k.exp_c2, f);
  auto y = acc.to_vector<bfloat16>();
  acc.from_vector(k.exp_c0);
  acc = aie::mac(acc, y, f);
  y = acc.to_vector<bfloat16>();

  auto exp_bits = aie::upshift(aie::add(n_i, (int16_t)127), 7);
  auto two_to_n = aie::vector_cast<bfloat16>(exp_bits);
  auto result_acc = aie::mul(two_to_n, y);
  return result_acc.to_vector<bfloat16>();
}

SOFTMAX_ALWAYS_INLINE aie::vector<bfloat16, SM_VEC_LEN>
softmax_inv_unsafe(aie::vector<bfloat16, SM_VEC_LEN> x,
                   const SoftmaxDaieConstants &k) {
  auto xi = as_int16(x);
  auto sign = get_sign_i(xi, k);
  auto exp = get_exp_bits_i(xi, k);
  auto mant = get_mant(xi, k);

  auto recip_exp = aie::sub(k.inv_exp_bias, exp);
  auto recip_scale_i = aie::upshift(recip_exp, 7);
  recip_scale_i = aie::bit_xor(recip_scale_i, sign);
  auto recip_scale = aie::vector_cast<bfloat16>(recip_scale_i);

  auto z = aie::sub(mant, (bfloat16)1.5f);
  aie::accum<accfloat, SM_VEC_LEN> acc;
  acc.from_vector(k.inv_c1);
  acc = aie::mac(acc, k.inv_c2, z);
  auto y = acc.to_vector<bfloat16>();
  acc.from_vector(k.inv_c0);
  acc = aie::mac(acc, y, z);
  y = acc.to_vector<bfloat16>();

  return aie::mul(y, recip_scale);
}

void softmax_simple_bf16(bfloat16 *restrict input_vector,
                         bfloat16 *restrict output_vector,
                         const int32_t vector_size) {
  event0();

  const auto &k = softmax_daie_constants();
  const int elem_iters = vector_size / SM_VEC_LEN;

  auto it_exp_in = aie::cbegin_vector<SM_VEC_LEN>((bfloat16 *)input_vector);
  auto it_exp_out = aie::begin_vector<SM_VEC_LEN>((bfloat16 *)output_vector);
  auto it_scale =
      aie::cbegin_restrict_vector<SM_VEC_LEN>((bfloat16 *)output_vector);
  auto it_soft_out =
      aie::begin_restrict_vector<SM_VEC_LEN>((bfloat16 *)output_vector);

  aie::accum<accfloat, SM_VEC_LEN> exp_val_accum =
      aie::zeros<accfloat, SM_VEC_LEN>();

  for (int i = 0; i < elem_iters; ++i) {
    auto input_bf16 = *it_exp_in++;
    auto scaled_acc = aie::mul(input_bf16, (bfloat16)kLog2E);
    auto exp_val =
        softmax_exp2_unsafe(scaled_acc.to_vector<bfloat16>(), k);
    exp_val_accum = add(exp_val_accum, exp_val);
    *it_exp_out++ = exp_val;
  }

  auto reduce = exp_val_accum.to_vector<float>();
  const float accum_exp_val = aie::reduce_add(reduce);
  const auto col_sum_inv = softmax_inv_unsafe(
      aie::broadcast<bfloat16, SM_VEC_LEN>((bfloat16)accum_exp_val), k);

  for (int c = 0; c < elem_iters; ++c) {
    auto in_elems = *it_scale++;
    auto out_vals = aie::mul(in_elems, col_sum_inv);
    *it_soft_out++ = out_vals.to_vector<bfloat16>();
  }

  event1();
}

} // namespace

extern "C" {

void softmax_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                  const int32_t input_size) {
  softmax_simple_bf16(input, output, input_size);
}

} // extern "C"
