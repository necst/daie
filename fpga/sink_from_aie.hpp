#ifndef SINK_FROM_AIE_HPP
#define SINK_FROM_AIE_HPP

#include <cstdint>
#include <hls_stream.h>
#include <ap_int.h>

extern "C" {
    void sink_from_aie(
        hls::stream<float>& input_stream, 
        float* output, 
        int size,
        hls::stream<ap_uint<8>>& end_s
    );
}

#endif // SINK_FROM_AIE_HPP
