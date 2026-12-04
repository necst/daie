#include "kernel.h"
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include <math.h>
#ifndef BENCH_FUNC
#define BENCH_FUNC 0
#endif
#if BENCH_IMPL == 4 || BENCH_IMPL == 5
// Scalar-only benchmarks do not need DAIE headers.
#elif BENCH_FUNC == 0
#include "logv_1plus1.h"
#elif BENCH_FUNC == 1
#include "inverse_daie.h"
#elif BENCH_FUNC == 2
#include "exp_daie.h"
#else
#include "log_exp_daie.h"
#endif

#ifndef BENCH_IMPL
#define BENCH_IMPL 0
#endif

void primitive_kernel(input_window<float>* input, output_stream<float>* output) {
#if BENCH_IMPL == 4 || BENCH_IMPL == 5
    float x = window_readincr(input);
    chess_separator_scheduler();
    unsigned long long start = get_cycles();
    chess_separator_scheduler();
#if BENCH_IMPL == 5
    float y = x;
#elif BENCH_FUNC == 0 || BENCH_FUNC == 7
    float y = logf(x) * 1.4426950408889634f;
#elif BENCH_FUNC == 1
    float y = 1.0f / x;
#elif BENCH_FUNC == 2
    float y = expf(x);
#elif BENCH_FUNC == 3
    float y = logf(x);
#elif BENCH_FUNC == 4
    float y = log10f(x);
#elif BENCH_FUNC == 5
    float y = expf(x * 0.6931471805599453f);
#elif BENCH_FUNC == 6
    float y = expf(x * 2.302585092994046f);
#endif
    chess_separator_scheduler();
    unsigned long long stop = get_cycles();
    chess_separator_scheduler();
    writeincr(output, y);
    writeincr(output, (float)(stop - start));
#else
    auto x = window_readincr_v<8>(input);
    chess_separator_scheduler();
    unsigned long long start = get_cycles();
    chess_separator_scheduler();
#if BENCH_IMPL == 3
#if BENCH_FUNC == 1
    auto y = inv_aie2_bf16_unsafe(x);
#elif BENCH_FUNC == 2
    auto y = exp_e_finite_core(x, aie::broadcast<int32_t, 8>(0));
#elif BENCH_FUNC == 3
    auto y = aie::mul(log2_aie2_bf16_unsafe(x), 0.6931471805599453f).to_vector<float>();
#elif BENCH_FUNC == 4
    auto y = aie::mul(log2_aie2_bf16_unsafe(x), 0.3010299956639812f).to_vector<float>();
#elif BENCH_FUNC == 5
    auto y = exp2_aie2_bf16_unsafe(x);
#elif BENCH_FUNC == 6
    auto y = exp10_finite_core(x, aie::broadcast<int32_t, 8>(0));
#elif BENCH_FUNC == 7
    auto y = log2_aie2_bf16_unsafe(x);
#else
#error Use FUNC=log2_checked for the current library unsafe log2
#endif
#elif BENCH_IMPL == 0
#if BENCH_FUNC == 0
    auto y = logv(x);
#elif BENCH_FUNC == 1
    auto y = inv_aie2_bf16(x);
#elif BENCH_FUNC == 2
    auto y = exp_aie2_bf16(x);
#elif BENCH_FUNC == 3
    auto y = ln_aie2_bf16(x);
#elif BENCH_FUNC == 4
    auto y = log10_aie2_bf16(x);
#elif BENCH_FUNC == 5
    auto y = exp2_aie2_bf16(x);
#elif BENCH_FUNC == 6
    auto y = exp10_aie2_bf16(x);
#elif BENCH_FUNC == 7
    auto y = log2_aie2_bf16(x);
#endif
#elif BENCH_IMPL == 1
    aie::vector<float, 8> y;
    for (int lane = 0; lane < 8; ++lane) {
#if BENCH_FUNC == 0
        y[lane] = logf((float)x[lane]) * 1.4426950408889634f;
#elif BENCH_FUNC == 1
        y[lane] = 1.0f / (float)x[lane];
#elif BENCH_FUNC == 2
        y[lane] = expf((float)x[lane]);
#elif BENCH_FUNC == 3
        y[lane] = logf((float)x[lane]);
#elif BENCH_FUNC == 4
        y[lane] = log10f((float)x[lane]);
#elif BENCH_FUNC == 5
        y[lane] = expf((float)x[lane] * 0.6931471805599453f);
#elif BENCH_FUNC == 6
        y[lane] = expf((float)x[lane] * 2.302585092994046f);
#elif BENCH_FUNC == 7
        y[lane] = logf((float)x[lane]) * 1.4426950408889634f;
#endif
    }
#else
    auto y = x;
#endif
    chess_separator_scheduler();
    unsigned long long stop = get_cycles();
    chess_separator_scheduler();
    // Stores/stream traffic are outside the measured interval.
    writeincr(output, y);
    writeincr(output, (float)(stop - start));
#endif
}
