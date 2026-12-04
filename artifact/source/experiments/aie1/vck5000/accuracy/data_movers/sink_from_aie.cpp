#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

extern "C" {
void sink_from_aie(hls::stream<int32_t>& input_stream,
                   int32_t* output,
                   unsigned int count) {
#pragma HLS INTERFACE axis port=input_stream
#pragma HLS INTERFACE m_axi port=output depth=1048576 offset=slave bundle=gmem1
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=count bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    for (unsigned int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
        output[i] = input_stream.read();
    }
}
}
