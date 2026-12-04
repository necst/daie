//===- entropy.cc --------------------------------------------*- C++ -*-===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "../../../../AIEML_bf16/DAIE.h"
#include "../../../../AIEML_bf16/DAIE.c"

#define ENT_VEC_LEN 32

#if DAIE_UNSAFE
#define application_log2 log2_aie2_bf16_unsafe
#else
#define application_log2 log2_aie2_bf16
#endif

using namespace aie;

void entropy_simple_bf16(bfloat16 *restrict input_vector,
                         bfloat16 *restrict output_vector,
                         const int32_t vector_size) {
  event0();

  const int elem_iters = vector_size / ENT_VEC_LEN;
  auto it_in = aie::cbegin_vector<ENT_VEC_LEN>((bfloat16 *)input_vector);
  auto it_out = aie::begin_vector<ENT_VEC_LEN>((bfloat16 *)output_vector);

  aie::accum<accfloat, ENT_VEC_LEN> entropy_acc =
      aie::zeros<accfloat, ENT_VEC_LEN>();
  const auto zero = aie::broadcast<bfloat16, ENT_VEC_LEN>((bfloat16)0.0f);
  const auto one = aie::broadcast<bfloat16, ENT_VEC_LEN>((bfloat16)1.0f);

  for (int i = 0; i < elem_iters; ++i) {
    aie::vector<bfloat16, ENT_VEC_LEN> p = *it_in++;
    auto zero_mask = aie::eq(as_int16(p), as_int16(zero));
    auto log_arg = aie::select(p, one, zero_mask);
    auto log_p = application_log2(log_arg);
    entropy_acc = aie::mac(entropy_acc, p, log_p);
  }

  aie::vector<float, ENT_VEC_LEN> reduce = entropy_acc.to_vector<float>();
  const float entropy = -aie::reduce_add(reduce);

  auto result = aie::broadcast<bfloat16, ENT_VEC_LEN>((bfloat16)0.0f);
  result.set((bfloat16)entropy, 0);
  *it_out++ = result;

  for (int i = 1; i < elem_iters; ++i) {
    *it_out++ = zero;
  }

  event1();
}

extern "C" {

void entropy_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                  const int32_t input_size) {
  entropy_simple_bf16(input, output, input_size);
}

} // extern "C"
