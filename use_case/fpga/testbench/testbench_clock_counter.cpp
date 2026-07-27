#include "../clock_counter.hpp"
#include <iostream>

int main() {
    hls::stream<ap_uint<8>> start_s("start_s");
    hls::stream<ap_uint<8>> end_s("end_s");

    uint64_t cycles[1];

    start_s.write(1);
    end_s.write(1);

    clock_counter(start_s, end_s, cycles);

    std::cout << "Measured cycles = " << cycles[0] << std::endl;

    if (cycles[0] != 0) {
        std::cerr << "FAIL: expected 0 cycles when end token is already present\n";
        return 1;
    }

    std::cout << "PASS: clock_counter basic test\n";
    return 0;
}