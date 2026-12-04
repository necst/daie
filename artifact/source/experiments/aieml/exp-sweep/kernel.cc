#include <aie_api/aie.hpp>
#include "source_snapshot/DAIE.c"
#include "source_snapshot/lut_based_ops.h"
#include "source_snapshot/lut_based_ops.cpp"
#ifndef ELEMENTS
#define ELEMENTS 1024
#endif
template<int Impl> __attribute__((noinline)) void measure(int16_t *input, int32_t *output) {
  __builtin_aiev2_sched_barrier(); event0(); __builtin_aiev2_sched_barrier();
  if constexpr (Impl == 2) {
    for (int i=0;i<ELEMENTS;i+=16) {
      auto x=aie::load_v<16>((bfloat16*)input+i);
      auto y=to_v16bfloat16(getExpBf16(x));
      aie::store_v((bfloat16*)output+i,aie::vector<bfloat16,16>(y));
    }
  } else if constexpr (Impl != 0) {
    for (int i=0;i<ELEMENTS;i+=32) {
      aie::vector<bfloat16,32> x;
      if constexpr (ELEMENTS == 16) { x=aie::broadcast<bfloat16,32>(0); x.insert<16>(0,aie::load_v<16>((bfloat16*)input+i)); }
      else x=aie::load_v<32>((bfloat16*)input+i);
      aie::vector<bfloat16,32> y;
      if constexpr (Impl == 1) y=exp_aie2_bf16(x);
      if constexpr (Impl == 3) y=exp_aie2_bf16_unsafe(x);
      if constexpr (ELEMENTS == 16) aie::store_v((bfloat16*)output+i,y.extract<16>(0));
      else aie::store_v((bfloat16*)output+i,y);
    }
  }
  __builtin_aiev2_sched_barrier(); event1(); __builtin_aiev2_sched_barrier();
  if constexpr (Impl == 0) for(int i=0;i<ELEMENTS;i+=16) aie::store_v((int16_t*)output+i,aie::load_v<16>(input+i));
}
extern "C" void primitive_cc(int32_t *mode,int16_t *input,int32_t *output) {
  aie::set_rounding(aie::rounding_mode::floor);
  aie::set_saturation(aie::saturation_mode::none);
  if(mode[1]==0) measure<0>(input,output);
  else if(mode[1]==1) measure<1>(input,output);
  else if(mode[1]==2) measure<2>(input,output);
  else measure<3>(input,output);
}
