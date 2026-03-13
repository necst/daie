#include "DAIE.h"
#include "DAIE.c"

template <const int N>
void inv_bf16_func(bfloat16 *restrict in, bfloat16 *restrict out) {
  constexpr int vec_size = 32;
  for (int i = 0; i < N; i += vec_size)
    chess_prepare_for_pipelining chess_loop_range(64, 64) {
      aie::vector<bfloat16, 32> vec_in = aie::load_v<32>(in + i);
      aie::vector<bfloat16, 32> vec_out = inv_aie2_bf16(vec_in);
      aie::store_v(out + i, vec_out);
    }
}

extern "C" {

void inv_bf16_1024(bfloat16 *a_in, bfloat16 *c_out) {
  inv_bf16_func<1024>(a_in, c_out);
}

}
