#include <aie_api/aie.hpp>
#include "DAIE.c"
#include "lut_based_ops.h"
#include "lut_based_ops.cpp"

using V = aie::vector<bfloat16,32>;
template<int Op, int Impl> __attribute__((always_inline)) inline V operation(V x) {
  V y = x;
  if constexpr (Impl == 1) {
    if constexpr (Op == 0) y = ln_aie2_bf16(x);
    if constexpr (Op == 1) y = log10_aie2_bf16(x);
    if constexpr (Op == 2) y = exp10_aie2_bf16(x);
  }
  if constexpr (Impl == 2) {
    if constexpr (Op == 0) y = aie::inv(x);
    if constexpr (Op == 2) {
      x = aie::mul(x, (bfloat16)0.6931471805599453f).to_vector<bfloat16>();
      auto lo = getExpBf16(x.extract<16>(0));
      auto hi = getExpBf16(x.extract<16>(1));
      y.insert<16>(0, to_v16bfloat16(lo));
      y.insert<16>(1, to_v16bfloat16(hi));
    }
  }
  if constexpr (Impl == 3) {
    if constexpr (Op == 0) y = aie::mul(log2_aie2_bf16_unsafe(x), (bfloat16)0.6931471805599453f);
    if constexpr (Op == 1) y = aie::mul(log2_aie2_bf16_unsafe(x), (bfloat16)0.3010299956639812f);
    if constexpr (Op == 2) {
      auto scaled = aie::mul(x, (bfloat16)3.3219280948873623f).to_vector<bfloat16>();
      y = exp2_aie2_bf16_unsafe(scaled);
    }
  }
  return y;
}
template<int Op, int Impl> __attribute__((noinline)) void measure(int16_t *input, int32_t *output) {
  V x = aie::vector_cast<bfloat16>(aie::load_v<32>(input));
  __builtin_aiev2_sched_barrier();
  event0();
  __builtin_aiev2_sched_barrier();
  V y = operation<Op,Impl>(x);
  __builtin_aiev2_sched_barrier();
  event1();
  __builtin_aiev2_sched_barrier();
  aie::store_v((int16_t*)output, aie::vector_cast<int16_t>(y));
  // The hardware trace supplies the event timestamp delta; these are reserved.
  output[16] = 0;
  output[17] = 0;
}
extern "C" void primitive_cc(int32_t *mode, int16_t *input, int32_t *output) {
  aie::set_rounding(aie::rounding_mode::floor);
  aie::set_saturation(aie::saturation_mode::none);
  if (mode[1] == 0) measure<0,0>(input,output);
  else if (mode[1] == 3) {
    if (mode[0] == 0) measure<0,3>(input,output);
    else if (mode[0] == 1) measure<1,3>(input,output);
    else measure<2,3>(input,output);
  }
  else if (mode[1] == 1) {
    if (mode[0] == 0) measure<0,1>(input,output);
    else if (mode[0] == 1) measure<1,1>(input,output);
    else measure<2,1>(input,output);
  } else {
    if (mode[0] == 0) measure<0,2>(input,output);
    else if (mode[0] == 2) measure<2,2>(input,output);
  }
}
