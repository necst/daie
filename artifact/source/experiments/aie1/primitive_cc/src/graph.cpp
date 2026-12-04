#include <adf.h>
#include "kernel.h"
#ifndef BENCH_ITERATIONS
#if BENCH_IMPL == 4 || BENCH_IMPL == 5
#define BENCH_ITERATIONS 8
#else
#define BENCH_ITERATIONS 1
#endif
#endif
using namespace adf;
class primitive_graph : public graph {
public:
    input_plio input;
    output_plio output;
    kernel primitive;
    primitive_graph() {
        input = input_plio::create("input", plio_32_bits, "data/input.txt");
        output = output_plio::create("output", plio_32_bits, "data/output.txt");
        primitive = kernel::create(primitive_kernel);
        source(primitive) = "src/kernel.cpp";
#if BENCH_IMPL == 4 || BENCH_IMPL == 5
        connect<window<4>>(input.out[0], primitive.in[0]);
#else
        connect<window<32>>(input.out[0], primitive.in[0]);
#endif
        connect<stream>(primitive.out[0], output.in[0]);
        runtime<ratio>(primitive) = 0.9;
    }
};
primitive_graph bench;
int main() {
    bench.init();
    bench.run(BENCH_ITERATIONS);
    bench.end();
    return 0;
}
