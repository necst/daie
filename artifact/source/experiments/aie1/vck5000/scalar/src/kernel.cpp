#include <adf.h>
#include <aie_api/aie.hpp>
#include <math.h>
#include <stdint.h>

#ifndef EVALUATION_COUNT
#define EVALUATION_COUNT 1048576
#endif

// FP32 AIE-runtime libm, not host libm. No supported log2f/exp2f export
// was found in this toolchain; base conversion is therefore explicit.
static float scalar_function(float x) {
#if FUNCTION_ID == 0
    return logf(x);
#elif FUNCTION_ID == 1
    return logf(x) * 1.4426950408889634f;
#elif FUNCTION_ID == 2
    return log10f(x);
#elif FUNCTION_ID == 3
    return expf(x);
#elif FUNCTION_ID == 4
    return expf(x * 0.6931471805599453f);
#elif FUNCTION_ID == 5
    return expf(x * 2.302585092994046f);
#elif FUNCTION_ID == 6
    volatile float base = 2.0f;
    return powf(base, x);
#else
#error Unsupported FUNCTION_ID
#endif
}

void scalar_accuracy_kernel(input_stream<int32_t>* restrict input,
                            output_stream<int32_t>* restrict output) {
#if FUNCTION_ID == 6
    // powf's native implementation nearly fills AIE1's 16 KiB program RAM.
    // Keep one scalar call site rather than eight lane-expanded call sites.
    union scalar_bits { int32_t raw; float fp; };
    for (int i = 0; i < EVALUATION_COUNT; ++i) {
        scalar_bits x, y;
        x.raw = readincr(input);
        y.fp = scalar_function(x.fp);
        writeincr(output, y.raw);
    }
#else
    for (int i = 0; i < EVALUATION_COUNT / 8; ++i) {
        auto x = aie::vector_cast<float>(readincr_v<8>(input));
        aie::vector<float, 8> y;
        for (int lane = 0; lane < 8; ++lane)
            y[lane] = scalar_function(x[lane]);
        writeincr(output, aie::vector_cast<int32_t>(y));
    }
#endif
}
