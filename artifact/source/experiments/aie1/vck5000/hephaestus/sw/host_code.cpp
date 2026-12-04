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
#include <ctime>
#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <sys/stat.h>
#include <string>
#include <chrono>
#include <vector>
#include <cmath>
#include <limits>

#include "experimental/xrt_kernel.h"
#include "experimental/xrt_uuid.h"
#include "../common/common.h"

#ifndef DEVICE_ID
#define DEVICE_ID 2
#endif

#define arg_mutual_information_master_input_image 0
#define arg_mutual_information_master_input_ref 1
#define arg_mutual_information_master_mutual_info 2
#define arg_mutual_information_master_n_couples 3

#ifndef CSV_OUTPUT_DIR
#define CSV_OUTPUT_DIR "/pub/scratch/gsorrentino/DAIE/"
#endif

#define MIN_IMG_SIZE (512 * 512)
#define N_COUPLES_MAX_HOST 64

uint8_t* random_image(int size, int padding);
void compute_histograms(int rows, int columns, uint8_t *img1, uint8_t *img2, uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint);
float entropy(uint32_t* histogram, int histo_len, int img_size);
float MI(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint, int img_size);
bool mkdir_p(const std::string& path);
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

    int64_t img_size_64 = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    if (img_size_64 > std::numeric_limits<int32_t>::max()) {
        std::cerr << "Error: image size exceeds the supported 32-bit range." << std::endl;
        return 1;
    }

    int32_t img_size = static_cast<int32_t>(img_size_64);
    if (img_size % MIN_IMG_SIZE != 0) {
        std::cerr << "Error: this design processes complete 512x512 blocks; "
                     "rows*cols must be a multiple of 262144 pixels." << std::endl;
        return 1;
    }

    unsigned int n_couples = img_size / MIN_IMG_SIZE;
    int32_t padded_img_size = img_size;
    unsigned int padding = 0;

    if (n_couples > N_COUPLES_MAX_HOST) {
        std::cerr << "Error: n_couples=" << n_couples
                  << " exceeds hardware limit " << N_COUPLES_MAX_HOST << std::endl;
        return 1;
    }

    std::cout << "Image size:   " << rows << " x " << cols << std::endl;
    std::cout << "Padded size:  512 x 512 x " << n_couples << " (" << padded_img_size << " px)" << std::endl;
    std::cout << "Padding:      " << padding << std::endl;
    std::cout << "Repetitions:  " << repetitions << std::endl;
    unsigned int device_id = DEVICE_ID;
    if (const char* value = std::getenv("DEVICE_ID"))
        device_id = static_cast<unsigned int>(std::strtoul(value, nullptr, 10));

    unsigned int seed = 1;
    if (const char* value = std::getenv("SEED"))
        seed = static_cast<unsigned int>(std::strtoul(value, nullptr, 10));

    std::cout << "Device ID:    " << device_id << std::endl;
    std::cout << "Random seed:  " << seed << std::endl;

    // Generate random images once
    std::srand(seed);
    uint8_t* ref_image   = random_image(img_size, padding);
    uint8_t* float_image = random_image(img_size, padding);

    //------------------------------------------------LOADING XCLBIN------------------------------------------
    std::cout << "Loading xclbin: " << xclbin_file << std::endl;
    xrt::device device    = xrt::device(device_id);
    xrt::uuid xclbin_uuid = device.load_xclbin(xclbin_file);

    //----------------------------------------------INITIALIZING THE BOARD------------------------------------------
    xrt::kernel krnl_mutual_information_master = xrt::kernel(device, xclbin_uuid, "mutual_information_master");

    xrtMemoryGroup bank_input_0 = krnl_mutual_information_master.group_id(arg_mutual_information_master_input_image);
    xrtMemoryGroup bank_input_1 = krnl_mutual_information_master.group_id(arg_mutual_information_master_input_ref);
    xrtMemoryGroup bank_output  = krnl_mutual_information_master.group_id(arg_mutual_information_master_mutual_info);

    xrt::bo buffer_float_img   = xrt::bo(device, padded_img_size, xrt::bo::flags::normal, bank_input_0);
    xrt::bo buffer_ref_img     = xrt::bo(device, padded_img_size, xrt::bo::flags::normal, bank_input_1);
    xrt::bo buffer_mutual_info = xrt::bo(device, 4 * sizeof(float), xrt::bo::flags::normal, bank_output);

    xrt::run run_mutual_information_master = xrt::run(krnl_mutual_information_master);

    run_mutual_information_master.set_arg(arg_mutual_information_master_input_image, buffer_float_img);
    run_mutual_information_master.set_arg(arg_mutual_information_master_input_ref, buffer_ref_img);
    run_mutual_information_master.set_arg(arg_mutual_information_master_mutual_info, buffer_mutual_info);
    run_mutual_information_master.set_arg(arg_mutual_information_master_n_couples, n_couples);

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

        buffer_float_img.write(float_image, padded_img_size, 0);
        buffer_float_img.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        buffer_ref_img.write(ref_image, padded_img_size, 0);
        buffer_ref_img.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto t1 = std::chrono::high_resolution_clock::now();

        // --- Kernel execution (senza data movement) ---
        run_mutual_information_master.start();
        run_mutual_information_master.wait();

        auto t2 = std::chrono::high_resolution_clock::now();

        // --- Download: Device -> Host ---
        buffer_mutual_info.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        float output_buffer[4] = {};
        buffer_mutual_info.read(output_buffer, sizeof(output_buffer), 0);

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
    const char* csv_env = std::getenv("CSV_OUTPUT_DIR");
    std::string csv_dir = csv_env ? std::string(csv_env) : std::string(CSV_OUTPUT_DIR);
    if (!csv_dir.empty() && csv_dir.back() != '/')
        csv_dir += "/";
    if (!csv_dir.empty() && !mkdir_p(csv_dir)) {
        std::cerr << "Error: cannot create CSV output directory " << csv_dir << std::endl;
    }

    std::string csv_path = csv_dir + name + ".csv";
    std::ofstream csv(csv_path);
    if (!csv.is_open()) {
        std::cerr << "Error: cannot open CSV file " << csv_path << std::endl;
    } else {
        csv << "repetition,rows,cols,img_size,t_upload_ns,t_kernel_ns,t_download_ns,t_total_ns\n";
        for (int rep = 0; rep < repetitions; rep++) {
            csv << rep << ","
                << rows << ","
                << cols << ","
                << img_size << ","
                << results[rep].t_upload_ns << ","
                << results[rep].t_kernel_ns << ","
                << results[rep].t_download_ns << ","
                << results[rep].t_total_ns << "\n";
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

bool mkdir_p(const std::string& path) {
    if (path.empty())
        return true;

    std::string current;
    for (char c : path) {
        current += c;
        if (c != '/')
            continue;
        if (current.size() == 1)
            continue;
        if (mkdir(current.c_str(), 0775) != 0 && errno != EEXIST)
            return false;
    }
    if (path.back() != '/' && mkdir(path.c_str(), 0775) != 0 && errno != EEXIST)
        return false;
    return true;
}

std::ostream& bold_on(std::ostream& os)  { return os << "\033[1m"; }
std::ostream& bold_off(std::ostream& os) { return os << "\033[0m"; }
