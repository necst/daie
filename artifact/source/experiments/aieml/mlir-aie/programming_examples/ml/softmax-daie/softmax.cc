//===- softmax.cc --------------------------------------------*- C++ -*-===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "../../../../AIEML_bf16/DAIE.h"
#include "../../../../AIEML_bf16/DAIE.c"

#define SM_VEC_LEN 32

#if DAIE_UNSAFE
#define application_exp2 exp2_aie2_bf16_unsafe
#else
#define application_exp2 exp2_aie2_bf16
#endif

#if DAIE_UNSAFE
#define application_inv inv_aie2_bf16_unsafe
#else
#define application_inv inv_aie2_bf16
#endif

using namespace aie;

void softmax_simple_bf16(bfloat16 *restrict input_vector,
                         bfloat16 *restrict output_vector,
                         const int32_t vector_size) {
  event0();

  const int num_elems = vector_size;
  const int elem_iters = num_elems / SM_VEC_LEN;

  auto it_exp_in = aie::cbegin_vector<SM_VEC_LEN>((bfloat16 *)input_vector);
  auto it_exp_out = aie::begin_vector<SM_VEC_LEN>((bfloat16 *)output_vector);
  auto it_scale = aie::cbegin_restrict_vector<SM_VEC_LEN>((bfloat16 *)output_vector);
  auto it_soft_out = aie::begin_restrict_vector<SM_VEC_LEN>((bfloat16 *)output_vector);

  aie::vector<bfloat16, SM_VEC_LEN> exp_val;
  aie::vector<bfloat16, SM_VEC_LEN> input_bf16;
  aie::accum<accfloat, SM_VEC_LEN> exp_val_accum = aie::zeros<accfloat, SM_VEC_LEN>();

  for (int i = 0; i < elem_iters; ++i) {
    input_bf16 = *it_exp_in++;
    aie::accum<accfloat, SM_VEC_LEN> exp_in =
        aie::mul(input_bf16, (bfloat16)LOG2_E);
    exp_val = application_exp2(exp_in.to_vector<bfloat16>());
    exp_val_accum = add(exp_val_accum, exp_val);
    *it_exp_out++ = exp_val;
  }

  aie::vector<float, SM_VEC_LEN> reduce = exp_val_accum.to_vector<float>();
  const float accum_exp_val = aie::reduce_add(reduce);
  const aie::vector<bfloat16, SM_VEC_LEN> col_sum_inv =
      application_inv(aie::broadcast<bfloat16, SM_VEC_LEN>((bfloat16)accum_exp_val));

  for (int c = 0; c < elem_iters; ++c) {
    aie::vector<bfloat16, SM_VEC_LEN> in_elems = *it_scale++;
    aie::accum<accfloat, SM_VEC_LEN> out_vals = aie::mul(in_elems, col_sum_inv);
    *it_soft_out++ = out_vals.to_vector<bfloat16>();
  }

  event1();
}

extern "C" {

void softmax_bf16(bfloat16 *restrict input, bfloat16 *restrict output,
                  const int32_t input_size) {
  softmax_simple_bf16(input, output, input_size);
}

} // extern "C"
