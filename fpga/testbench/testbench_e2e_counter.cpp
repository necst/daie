#include "../setup_aie.hpp"
#include "../sink_from_aie.hpp"
#include "../clock_counter.hpp"
#include "utils.hpp"

#include <ap_axi_sdata.h>
#include <ap_int.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static const std::string AIE_ROOT = "../../aie/";

static void run_aie_x86_sim() {
    std::string cmd = "make -C " + AIE_ROOT + " aie_simulate_x86";
    std::cout << "\n-> Running AIE: " << cmd << std::endl << std::flush;

    int ret = system(cmd.c_str());
    if (ret != 0) {
        std::cerr << "ERROR: AIE simulation command failed with code "
                  << ret << std::endl;
        throw std::exception();
    }

    std::cout << "-> AIE simulation done.\n" << std::endl;
}

static void mkdir_p(const std::string& dir) {
    std::string cmd = "mkdir -p " + dir;
    (void)system(cmd.c_str());
}

int main(int argc, char* argv[]) {
    const int size = 32;

    std::cout << "-> E2E test with performance counter\n";

    hls::stream<ap_int<sizeof(float) * 8 * 4>> setup_stream("setup_stream");
    hls::stream<ap_uint<8>> start_s("start_s");
    hls::stream<ap_uint<8>> end_s("end_s");

    int* input = new int[size];
    for (int i = 0; i < size; i++) {
        input[i] = i;
    }

    // -------------------------------------------------------------------------
    // 1. setup_aie produces AIE input stream and start token
    // -------------------------------------------------------------------------
    std::cout << "-> Running setup_aie\n";

    setup_aie(size, input, setup_stream, start_s);
    uint64_t cycles[1] = {0};

    std::thread counter_thread([&]() {
        clock_counter(start_s, end_s, cycles);
    });

    mkdir_p(AIE_ROOT + "data/");

    write_stream_to_file_unpack<ap_int<sizeof(float) * 8 * 4>, float>(
        setup_stream,
        AIE_ROOT + "data/in_plio_source_1.txt",
        PLIO_32
    );

    // -------------------------------------------------------------------------
    // 2. Run AIE x86 simulation
    // -------------------------------------------------------------------------
    run_aie_x86_sim();

    // -------------------------------------------------------------------------
    // 3. Read AIE output into stream
    // -------------------------------------------------------------------------
    std::cout << "-> Reading AIE output file\n";

    hls::stream<int32_t> aie_out_stream("aie_out_stream");

    const std::string aie_out_path =
        AIE_ROOT + "x86simulator_output/data/out_plio_sink_1.txt";

    read_stream_from_file_skip_tlast<int32_t>(aie_out_stream, aie_out_path);

    const int n_read = (int)aie_out_stream.size();

    std::cout << "-> Parsed " << n_read
              << " numeric tokens from AIE output\n";

    if (n_read == 0) {
        std::cerr << "ERROR: AIE output stream is empty\n";
        delete[] input;
        return 1;
    }

    // -------------------------------------------------------------------------
    // 4. Run sink_from_aie and clock_counter concurrently
    // -------------------------------------------------------------------------
    std::cout << "-> Running sink_from_aie and clock_counter\n";

    int32_t* output = new int32_t[n_read];

    std::thread sink_thread([&]() {
        sink_from_aie(aie_out_stream, output, n_read, end_s);
    });

    sink_thread.join();
    counter_thread.join();

    std::cout << "Measured cycles = " << cycles[0] << std::endl;

    if (cycles[0] == 0) {
        std::cerr << "WARNING: measured cycles is 0. "
                  << "This can happen in C simulation if end_s is already available, "
                  << "but in RTL/hardware it should reflect actual cycles.\n";
    }

    // -------------------------------------------------------------------------
    // 5. Validate output data
    // -------------------------------------------------------------------------
    std::cout << "\n-> Validating output\n";

    int mismatches = 0;

    for (int idx = 0; idx < n_read && idx < size; idx++) {
        int32_t expected = static_cast<int32_t>(input[idx]);

        if (output[idx] != expected) {
            if (mismatches < 20) {
                std::cerr << "Mismatch @ " << idx
                          << ": expected=" << expected
                          << " got=" << output[idx] << "\n";
            }
            mismatches++;
        }
    }

    if (mismatches == 0) {
        std::cout << "PASS: output values match\n";
    } else {
        std::cerr << "FAIL: " << mismatches << " mismatches\n";
        delete[] output;
        delete[] input;
        return 1;
    }

    std::cout << "PASS: E2E counter test completed\n";

    delete[] output;
    delete[] input;

    return 0;
}