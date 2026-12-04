#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

extern "C" {
void input_to_aie(const int32_t* input,
                  hls::stream<int32_t>& output_stream,
                  unsigned int count) {
#pragma HLS INTERFACE m_axi port=input depth=1048576 offset=slave bundle=gmem0
#pragma HLS INTERFACE axis port=output_stream
#pragma HLS INTERFACE s_axilite port=input bundle=control
#pragma HLS INTERFACE s_axilite port=count bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    for (unsigned int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
        output_stream.write(input[i]);
    }
}
}
