//===- math3_kernel.cc ------------------------------------------*- C++ -*-===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef MATH3_DAIE_SOURCE
#define MATH3_DAIE_SOURCE "../AIEML_bf16/DAIE.c"
#endif
#include MATH3_DAIE_SOURCE
#include "../mlir-aie/aie_runtime_lib/AIE2/lut_based_ops.h"
#include "../mlir-aie/aie_runtime_lib/AIE2/lut_based_ops.cpp"

namespace {

constexpr int vec_size = 32;
constexpr float kLn2 = 0.6931471805599453094f;
constexpr float kLog2Ten = 3.3219280948873623479f;
constexpr float kLog10Two = 0.3010299956639811952f;

enum kernel_test_kind : int32_t {
  TEST_EXHAUSTIVE = 0,
  TEST_CHAINED = 1,
};

enum kernel_impl : int32_t {
  IMPL_DEFAULT = 0,
  IMPL_DAIE_UNSAFE = 1,
  IMPL_DAIE = 2,
};

enum kernel_op : int32_t {
  OP_GT = 0,
  OP_EQ = 1,
  OP_ROUND = 2,
  OP_INV = 3,
  OP_LOG2 = 4,
  OP_EXP2 = 5,
  OP_LN = 6,
  OP_LOG10 = 7,
  OP_EXP_E = 8,
  OP_EXP10 = 9,
};

inline aie::vector<bfloat16, vec_size> mask_to_bf16(aie::mask<vec_size> mask) {
  return aie::select(aie::broadcast<bfloat16, vec_size>((bfloat16)0.0f),
                     aie::broadcast<bfloat16, vec_size>((bfloat16)1.0f),
                     mask);
}

inline aie::vector<bfloat16, vec_size> round_default(
    aie::vector<bfloat16, vec_size> x) {
  auto xf = aie::to_float(aie::to_fixed<int16_t>(x), 0);
  aie::accum<accfloat, vec_size> acc(xf);
  return acc.to_vector<bfloat16>();
}

inline aie::vector<bfloat16, vec_size> exp_default(
    aie::vector<bfloat16, vec_size> x) {
  // Range-reduce 2^x as 2^n * exp((x-n) * ln 2), with f=x-n near [-0.5, 0.5].
  aie::vector<bfloat16, vec_size> x_shifted =
      aie::add(x, aie::broadcast<bfloat16, vec_size>((bfloat16)0.5f));
  aie::vector<int16_t, vec_size> n_i = aie::to_fixed<int16_t>(x_shifted);
  aie::vector<bfloat16, vec_size> n_f = round_default(int_to_bfloat16(n_i));
  aie::vector<bfloat16, vec_size> f = aie::sub(x, n_f);

  alignas(aie::vector_decl_align) bfloat16 in[vec_size];
  alignas(aie::vector_decl_align) bfloat16 out[vec_size];
  aie::vector<bfloat16, vec_size> scaled =
      aie::mul(f, aie::broadcast<bfloat16, vec_size>((bfloat16)kLn2))
          .to_vector<bfloat16>();
  aie::store_v(in, scaled);
  constexpr int kLutVecSize = 16;
  for (int i = 0; i < vec_size; i += kLutVecSize) {
    v16bfloat16 vec_in = *(v16bfloat16 *)(in + i);
    v16accfloat acc_exp = getExpBf16(vec_in);
    v16bfloat16 bf16_exp = to_v16bfloat16(acc_exp);
    *(v16bfloat16 *)(out + i) = bf16_exp;
  }

  aie::vector<bfloat16, vec_size> frac = aie::load_v<vec_size>(out);
  aie::vector<int16_t, vec_size> exp_bits =
      aie::upshift(aie::add(n_i, (int16_t)127), 7);
  aie::vector<bfloat16, vec_size> two_to_n =
      aie::vector_cast<bfloat16>(exp_bits);
  return aie::mul(two_to_n, frac).to_vector<bfloat16>();
}

inline aie::vector<bfloat16, vec_size> exp_e_default(
    aie::vector<bfloat16, vec_size> x) {
  alignas(aie::vector_decl_align) bfloat16 in[vec_size];
  alignas(aie::vector_decl_align) bfloat16 out[vec_size];
  aie::store_v(in, x);
  constexpr int kLutVecSize = 16;
  for (int i = 0; i < vec_size; i += kLutVecSize) {
    v16bfloat16 vec_in = *(v16bfloat16 *)(in + i);
    v16accfloat acc_exp = getExpBf16(vec_in);
    v16bfloat16 bf16_exp = to_v16bfloat16(acc_exp);
    *(v16bfloat16 *)(out + i) = bf16_exp;
  }
  return aie::load_v<vec_size>(out);
}

inline aie::vector<bfloat16, vec_size> exp10_default(
    aie::vector<bfloat16, vec_size> x) {
  auto scaled =
      aie::mul(x, aie::broadcast<bfloat16, vec_size>((bfloat16)kLog2Ten))
          .to_vector<bfloat16>();
  return exp_default(scaled);
}

inline aie::vector<bfloat16, vec_size> ln_unsafe(
    aie::vector<bfloat16, vec_size> x) {
  return aie::mul(log2_aie2_bf16_unsafe(x), (bfloat16)kLn2);
}

inline aie::vector<bfloat16, vec_size> log10_unsafe(
    aie::vector<bfloat16, vec_size> x) {
  return aie::mul(log2_aie2_bf16_unsafe(x), (bfloat16)kLog10Two);
}

inline aie::vector<bfloat16, vec_size> exp10_unsafe(
    aie::vector<bfloat16, vec_size> x) {
  auto scaled =
      aie::mul(x, aie::broadcast<bfloat16, vec_size>((bfloat16)kLog2Ten))
          .to_vector<bfloat16>();
  return exp2_aie2_bf16_unsafe(scaled);
}

inline aie::vector<bfloat16, vec_size> apply_op(
    int op, int impl, aie::vector<bfloat16, vec_size> x) {
  if (impl == IMPL_DAIE_UNSAFE) {
    switch (op) {
    case OP_GT:
      return x;
    case OP_EQ:
      return x;
    case OP_ROUND:
      return round_aie2_bf16(x);
    case OP_INV:
      return inv_aie2_bf16_unsafe(x);
    case OP_LOG2:
      return log2_aie2_bf16_unsafe(x);
    case OP_EXP2:
      return exp2_aie2_bf16_unsafe(x);
    case OP_LN:
      return ln_unsafe(x);
    case OP_LOG10:
      return log10_unsafe(x);
    case OP_EXP_E:
      return exp_aie2_bf16_unsafe(x);
    case OP_EXP10:
    default:
      return exp10_unsafe(x);
    }
  }

  else if (impl == IMPL_DAIE) {
    switch (op) {
    case OP_GT:
      return x;
    case OP_EQ:
      return x;
    case OP_ROUND:
      return round_aie2_bf16(x);
    case OP_INV:
      return inv_aie2_bf16(x);
    case OP_LOG2:
      return log2_aie2_bf16(x);
    case OP_EXP2:
      return exp2_aie2_bf16(x);
    case OP_LN:
      return ln_aie2_bf16(x);
    case OP_LOG10:
      return log10_aie2_bf16(x);
    case OP_EXP_E:
      return exp_aie2_bf16(x);
    case OP_EXP10:
    default:
      return exp10_aie2_bf16(x);
    }
  }

  else{
    switch (op) {
    case OP_GT:
      return mask_to_bf16(aie::gt(x, (bfloat16)1.0f));
    case OP_EQ:
      return mask_to_bf16(aie::eq(x, (bfloat16)1.0f));
    case OP_ROUND:
      return round_default(x);
    case OP_INV:
      return aie::inv(x);
    case OP_LOG2:
      return x; // log2 is not implemented in the default path, just return input for testing
    case OP_EXP2:
      return exp_default(x);
    case OP_LN:
      return x; // ln is not implemented in the default path, just return input for testing
    case OP_LOG10:
      return x; // log10 is not implemented in the default path, just return input for testing
    case OP_EXP_E:
      return exp_e_default(x);
    case OP_EXP10:
    default:
      return exp10_default(x);
    }
  }
}

} // namespace

extern "C" {

void math3_kernel(int32_t *mode, int16_t *a, int16_t *c, int N) {
  event0();
  aie::set_rounding(aie::rounding_mode::floor);
  aie::set_saturation(aie::saturation_mode::none);
  int16_t *__restrict pA = a;
  int16_t *__restrict pC = c;

  const int op = mode[0];
  const int impl = mode[1];
  const int test_kind = mode[2];
  int raw = mode[3];
  const int chain_iters = mode[4];

  const int F = N / vec_size;
  if (test_kind == TEST_CHAINED) {
    auto raw_v = aie::broadcast<int16_t, vec_size>((int16_t)raw);
    aie::vector<bfloat16, vec_size> c_v =
        aie::vector_cast<bfloat16>(raw_v);
    for (int iter = 0; iter < chain_iters; ++iter)
      chess_prepare_for_pipelining chess_loop_range(16, ) {
        c_v = apply_op(op, impl, c_v);
      }
  } else {
    for (int i = 0; i < F; i++)
      chess_prepare_for_pipelining chess_loop_range(16, ) {
        aie::vector<int16_t, vec_size> a_i = aie::load_v<vec_size>(pA);
        aie::vector<bfloat16, vec_size> a_v = aie::vector_cast<bfloat16>(a_i);
        aie::vector<bfloat16, vec_size> c_v = apply_op(op, impl, a_v);
        aie::vector<int16_t, vec_size> c_i = aie::vector_cast<int16_t>(c_v);
        aie::store_v(pC, c_i);
        pA += vec_size;
        pC += vec_size;
      }
  }

  event1();
}

} // extern "C"
