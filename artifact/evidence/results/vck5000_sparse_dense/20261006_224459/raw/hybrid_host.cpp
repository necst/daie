#include "inputs.h"
/*
MIT License

Copyright (c) 2023 Paolo Salvatore Galfano, Giuseppe Sorrentino

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <stdint.h>
#include <iostream>
#include <sstream>
#include <fstream>
#include <cstdlib>
#include <unistd.h>
#include <sys/stat.h>
#include <string>
#include <chrono>
#include <vector>
#include <cmath>

#include "experimental/xrt_kernel.h"
#include "experimental/xrt_uuid.h"
#include "../common/common.h"
#include "../data_movers/mutualInfo/histogram.h"
#include "../data_movers/mutualInfo/entropy.h"
#include "../data_movers/mutualInfo/utils.hpp"
#include "../data_movers/mutualInfo/mutual_info.hpp"

#define DEVICE_ID 2

#define arg_mutual_information_master_image_size 0
#define arg_mutual_information_master_input_image 1
#define arg_mutual_information_master_input_ref 2
#define arg_mutual_information_master_n_couples 3
#define arg_mutual_information_master_padding 4

#define arg_sink_from_aie_output 1

#define CSV_OUTPUT_DIR "/pub/scratch/gsorrentino/DAIE/"

uint8_t* random_image(int size, int padding);
void compute_histograms(int rows, int columns, uint8_t *img1, uint8_t *img2, uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint);
float entropy(uint32_t* histogram, int histo_len, int img_size);
float MI(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint, int img_size);
std::ostream& bold_on(std::ostream& os);
std::ostream& bold_off(std::ostream& os);

int main(int argc, char *argv[]) {

    if (argc != 6) {
        std::cerr << "Usage: " << argv[0] << " <rows> <cols> <repetitions> <name> <xclbin_path>" << std::endl;
        return 1;
    }

    int rows             = std::atoi(argv[1]);
    int cols             = std::atoi(argv[2]);
    int repetitions      = std::atoi(argv[3]);
    std::string name     = argv[4];
    std::string xclbin_file = argv[5];

    if (rows <= 0 || cols <= 0 || repetitions <= 0) {
        std::cerr << "Error: rows, cols, and repetitions must be positive integers." << std::endl;
        return 1;
    }

    int32_t  img_size       = rows * cols;
    unsigned int n_couples  = (img_size + MIN_IMG_SIZE - 1) / MIN_IMG_SIZE;
    int32_t  padded_img_size = n_couples * MIN_IMG_SIZE;
    unsigned int padding    = padded_img_size - img_size;

    std::cout << "Image size:   " << rows << " x " << cols << std::endl;
    std::cout << "Padded size:  512 x 512 x " << n_couples << " (" << padded_img_size << " px)" << std::endl;
    std::cout << "Padding:      " << padding << std::endl;
    std::cout << "Repetitions:  " << repetitions << std::endl;

    // Generate random images once (fixed seed for reproducibility)
    std::srand(42);
    uint8_t* ref_image;
    uint8_t* float_image;
    daie_inputs(img_size, padding, ref_image, float_image);

    //------------------------------------------------LOADING XCLBIN------------------------------------------
    std::cout << "Loading xclbin: " << xclbin_file << std::endl;
    xrt::device device    = xrt::device(static_cast<unsigned>(std::stoul(std::getenv("DEVICE_ID"))));
    xrt::uuid xclbin_uuid = device.load_xclbin(xclbin_file);

    //----------------------------------------------INITIALIZING THE BOARD------------------------------------------
    xrt::kernel krnl_mutual_information_master = xrt::kernel(device, xclbin_uuid, "mutual_information_master");
    xrt::kernel krnl_sink_from_aie             = xrt::kernel(device, xclbin_uuid, "sink_from_aie");

    xrtMemoryGroup bank_output  = krnl_sink_from_aie.group_id(arg_sink_from_aie_output);
    xrtMemoryGroup bank_input_0 = krnl_mutual_information_master.group_id(arg_mutual_information_master_input_image);
    xrtMemoryGroup bank_input_1 = krnl_mutual_information_master.group_id(arg_mutual_information_master_input_ref);

    xrt::bo buffer_float_img     = xrt::bo(device, padded_img_size, xrt::bo::flags::normal, bank_input_0);
    xrt::bo buffer_ref_img       = xrt::bo(device, padded_img_size, xrt::bo::flags::normal, bank_input_1);
    xrt::bo buffer_sink_from_aie = xrt::bo(device, 4 * sizeof(float), xrt::bo::flags::normal, bank_output);

    xrt::run run_mutual_information_master = xrt::run(krnl_mutual_information_master);
    xrt::run run_sink_from_aie             = xrt::run(krnl_sink_from_aie);

    run_mutual_information_master.set_arg(arg_mutual_information_master_image_size, padded_img_size);
    run_mutual_information_master.set_arg(arg_mutual_information_master_input_image, buffer_float_img);
    run_mutual_information_master.set_arg(arg_mutual_information_master_input_ref, buffer_ref_img);
    run_mutual_information_master.set_arg(arg_mutual_information_master_n_couples, n_couples);
    run_mutual_information_master.set_arg(arg_mutual_information_master_padding, padding);
    run_sink_from_aie.set_arg(arg_sink_from_aie_output, buffer_sink_from_aie);

    //--------------------------------------------------------TIMING LOOP----------------------------------------------------

    struct TimingResult {
        double t_upload_ns;    // Host -> Device (con data movement)
        double t_kernel_ns;    // solo esecuzione kernel (senza data movement)
        double t_download_ns;  // Device -> Host (con data movement)
        double t_total_ns;     // totale con data movement
    };
    std::vector<TimingResult> results(repetitions);

    float last_output = 0.0f;

    for (int rep = 0; rep < repetitions; rep++) {

        // --- Upload: Host -> Device ---
        auto t0 = std::chrono::high_resolution_clock::now();

        buffer_float_img.write(float_image);
        buffer_float_img.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        buffer_ref_img.write(ref_image);
        buffer_ref_img.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto t1 = std::chrono::high_resolution_clock::now();

        // --- Kernel execution (senza data movement) ---
        run_sink_from_aie.start();
        run_mutual_information_master.start();
        run_mutual_information_master.wait();
        run_sink_from_aie.wait();

        auto t2 = std::chrono::high_resolution_clock::now();

        // --- Download: Device -> Host ---
        buffer_sink_from_aie.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        float output_buffer[4];
        buffer_sink_from_aie.read(output_buffer);

        auto t3 = std::chrono::high_resolution_clock::now();

        last_output = output_buffer[0];

        double t_upload   = std::chrono::duration<double, std::nano>(t1 - t0).count();
        double t_kernel   = std::chrono::duration<double, std::nano>(t2 - t1).count();
        double t_download = std::chrono::duration<double, std::nano>(t3 - t2).count();
        double t_total    = std::chrono::duration<double, std::nano>(t3 - t0).count();

        results[rep] = {t_upload, t_kernel, t_download, t_total};

        std::cout << "[Rep " << rep << "] upload=" << t_upload << " ns | kernel=" << t_kernel
                  << " ns | download=" << t_download << " ns | total=" << t_total << " ns" << std::endl;
    }

    //------------------------------------------------GROUND TRUTH------------------------------------------
    uint32_t *marginal_x = (uint32_t *) malloc(256 * sizeof(uint32_t));
    uint32_t *marginal_y = (uint32_t *) malloc(256 * sizeof(uint32_t));
    uint32_t *joint      = (uint32_t *) malloc(256 * 256 * sizeof(uint32_t));

    compute_histograms(rows, cols, float_image, ref_image, marginal_x, marginal_y, joint);
    float mi_cpu = MI(marginal_x, marginal_y, joint, img_size);

    std::cout << "\nCPU result: " << mi_cpu << std::endl;
    std::cout << "AIE result: " << last_output << std::endl;
    std::cout << "Diff:       " << last_output - mi_cpu << std::endl;

    //------------------------------------------------WRITE CSV------------------------------------------
    std::string csv_path = std::string(CSV_OUTPUT_DIR) + name + ".csv";
    std::ofstream csv(csv_path);
    if (!csv.is_open()) {
        std::cerr << "Error: cannot open CSV file " << csv_path << std::endl;
    } else {
        float mi_hw   = last_output;
        float mi_diff = mi_hw - mi_cpu;
        csv << "repetition,rows,cols,img_size,t_upload_ns,t_kernel_ns,t_download_ns,t_total_ns,mi_cpu,mi_hw,mi_diff\n";
        for (int rep = 0; rep < repetitions; rep++) {
            csv << rep << ","
                << rows << ","
                << cols << ","
                << img_size << ","
                << results[rep].t_upload_ns << ","
                << results[rep].t_kernel_ns << ","
                << results[rep].t_download_ns << ","
                << results[rep].t_total_ns << ","
                << mi_cpu << ","
                << mi_hw << ","
                << mi_diff << "\n";
        }
        csv.close();
        std::cout << "\nResults saved to: " << csv_path << std::endl;
    }

    delete[] float_image;
    delete[] ref_image;
    free(marginal_x);
    free(marginal_y);
    free(joint);

    return EXIT_SUCCESS;
}

uint8_t* random_image(int img_size, int padding) {
    uint8_t* image = new uint8_t[img_size + padding];
    for (int i = 0; i < img_size; i++)
        image[i] = static_cast<uint8_t>(std::rand() % 256);
    for (int i = img_size; i < img_size + padding; i++)
        image[i] = 0;
    return image;
}

void compute_histograms(int rows, int columns, uint8_t *img1, uint8_t *img2, uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint) {
    for (int i = 0; i < 256; i++) {
        for (int j = 0; j < 256; j++)
            joint[256*i + j] = 0;
        marginal_x[i] = 0;
        marginal_y[i] = 0;
    }
    for (int i = 0; i < rows * columns; i++) {
        uint8_t a = img1[i];
        uint8_t b = img2[i];
        marginal_x[a]++;
        marginal_y[b]++;
        joint[256*a + b]++;
    }
}

float entropy(uint32_t* histogram, int histo_len, int img_size) {
    float e = 0.0f;
    for (int i = 0; i < histo_len; i++) {
        float p = ((float) histogram[i]) / img_size;
        if (p != 0.0f)
            e -= p * log2f(p);
    }
    return e;
}

float MI(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint, int img_size) {
    float Hx  = entropy(marginal_x, 256, img_size);
    float Hy  = entropy(marginal_y, 256, img_size);
    float Hxy = entropy(joint, 256*256, img_size);
    return Hx + Hy - Hxy;
}

std::ostream& bold_on(std::ostream& os)  { return os << "\e[1m"; }
std::ostream& bold_off(std::ostream& os) { return os << "\e[0m"; }
