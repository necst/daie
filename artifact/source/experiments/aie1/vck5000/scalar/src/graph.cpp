#include <adf.h>
#include <stdint.h>
using namespace adf;
void scalar_accuracy_kernel(input_stream<int32_t>*, output_stream<int32_t>*);
class scalar_graph : public graph {
public:
    input_plio test_in;
    output_plio out_1;
    kernel k;
    scalar_graph() {
        test_in = input_plio::create("test_log", plio_32_bits, "data/input.txt");
        out_1 = output_plio::create("out_plio_1", plio_32_bits, "data/output.txt");
        k = kernel::create(scalar_accuracy_kernel);
        source(k) = "src/kernel.cpp";
        connect<stream>(test_in.out[0], k.in[0]);
        connect<stream>(k.out[0], out_1.in[0]);
        runtime<ratio>(k) = 0.9;
    }
};
scalar_graph aie_graph;
int main() {
    aie_graph.init();
    aie_graph.run(1);
    aie_graph.end();
    return 0;
}
