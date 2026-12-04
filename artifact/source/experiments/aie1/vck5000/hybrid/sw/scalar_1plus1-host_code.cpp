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

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "experimental/xrt_kernel.h"

#ifndef DEVICE_ID
#define DEVICE_ID 2
#endif

#ifndef CSV_OUTPUT_DIR
#define CSV_OUTPUT_DIR "/pub/scratch/gsorrentino/DAIE/"
#endif

constexpr int kBlockPixels = 512 * 512;
constexpr unsigned int kMaxCouples = 256;

// XRT argument indexes from the linked xclbin metadata.
constexpr int kMasterImageSizeArg = 0;
constexpr int kMasterInputImageArg = 1;
constexpr int kMasterInputRefArg = 2;
constexpr int kMasterCouplesArg = 3;
constexpr int kMasterPaddingArg = 4;
constexpr int kSinkOutputArg = 1;  // Argument 0 is the connected AXI stream.

struct TimingResult {
    double upload_ns;
    double kernel_ns;
    double download_ns;
    double total_ns;
};

uint8_t* random_image(int image_size);
void compute_histograms(int rows, int columns, const uint8_t* image,
                        const uint8_t* reference, uint32_t* marginal_x,
                        uint32_t* marginal_y, uint32_t* joint);
float entropy(const uint32_t* histogram, int histogram_length, int image_size);
float mutual_information(const uint32_t* marginal_x,
                         const uint32_t* marginal_y, const uint32_t* joint,
                         int image_size);
bool mkdir_p(const std::string& path);

int main(int argc, char* argv[]) {
    if (argc != 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <rows> <cols> <repetitions> <name> <xclbin_path>\n";
        return EXIT_FAILURE;
    }

    const int rows = std::atoi(argv[1]);
    const int columns = std::atoi(argv[2]);
    const int repetitions = std::atoi(argv[3]);
    const std::string name = argv[4];
    const std::string xclbin_file = argv[5];

    if (rows <= 0 || columns <= 0 || repetitions <= 0) {
        std::cerr
            << "Error: rows, cols, and repetitions must be positive integers.\n";
        return EXIT_FAILURE;
    }

    const int64_t image_size_64 =
        static_cast<int64_t>(rows) * static_cast<int64_t>(columns);
    if (image_size_64 > std::numeric_limits<int32_t>::max()) {
        std::cerr << "Error: image size exceeds the supported 32-bit range.\n";
        return EXIT_FAILURE;
    }

    const int32_t image_size = static_cast<int32_t>(image_size_64);
    if (image_size % kBlockPixels != 0) {
        std::cerr
            << "Error: this design processes complete 512x512 blocks; rows*cols "
               "must be a multiple of 262144 pixels.\n";
        return EXIT_FAILURE;
    }

    const unsigned int n_couples = image_size / kBlockPixels;
    if (n_couples == 0 || n_couples > kMaxCouples) {
        std::cerr << "Error: n_couples=" << n_couples
                  << " is outside the hardware range 1.." << kMaxCouples
                  << ".\n";
        return EXIT_FAILURE;
    }

    unsigned int device_id = DEVICE_ID;
    if (const char* value = std::getenv("DEVICE_ID"))
        device_id = static_cast<unsigned int>(std::strtoul(value, nullptr, 10));

    unsigned int seed = 1;
    if (const char* value = std::getenv("SEED"))
        seed = static_cast<unsigned int>(std::strtoul(value, nullptr, 10));

    std::cout << "Image size:   " << rows << " x " << columns << '\n'
              << "Blocks:       " << n_couples << " x 512 x 512\n"
              << "Repetitions:  " << repetitions << '\n'
              << "Device ID:    " << device_id << '\n'
              << "Random seed:  " << seed << '\n'
              << "Loading:      " << xclbin_file << '\n';

    std::srand(seed);
    uint8_t* reference_image = random_image(image_size);
    uint8_t* floating_image = random_image(image_size);

    try {
        std::vector<TimingResult> timings(repetitions);
        float last_output = 0.0f;

        for (int repetition = 0; repetition < repetitions; ++repetition) {
            // This xclbin embeds a single-iteration, auto-started AIE graph.
            // Reloading it resets the graph for each timed repetition without
            // using xrt::graph, which is unsupported on this VCK5000 runtime.
            xrt::device device(device_id);
            const xrt::uuid xclbin_uuid = device.load_xclbin(xclbin_file);

            xrt::kernel master(device, xclbin_uuid,
                               "mutual_information_master");
            xrt::kernel sink(device, xclbin_uuid, "sink_from_aie");

            const xrtMemoryGroup image_bank =
                master.group_id(kMasterInputImageArg);
            const xrtMemoryGroup reference_bank =
                master.group_id(kMasterInputRefArg);
            const xrtMemoryGroup output_bank = sink.group_id(kSinkOutputArg);

            xrt::bo image_buffer(device, image_size, xrt::bo::flags::normal,
                                 image_bank);
            xrt::bo reference_buffer(device, image_size,
                                     xrt::bo::flags::normal, reference_bank);
            xrt::bo output_buffer(device, 4 * sizeof(float),
                                  xrt::bo::flags::normal, output_bank);

            xrt::run master_run(master);
            xrt::run sink_run(sink);

            master_run.set_arg(kMasterImageSizeArg, image_size);
            master_run.set_arg(kMasterInputImageArg, image_buffer);
            master_run.set_arg(kMasterInputRefArg, reference_buffer);
            master_run.set_arg(kMasterCouplesArg, n_couples);
            master_run.set_arg(kMasterPaddingArg, 0U);
            sink_run.set_arg(kSinkOutputArg, output_buffer);

            const auto t0 = std::chrono::high_resolution_clock::now();

            image_buffer.write(floating_image, image_size, 0);
            image_buffer.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            reference_buffer.write(reference_image, image_size, 0);
            reference_buffer.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            const auto t1 = std::chrono::high_resolution_clock::now();

            // The sink must be ready before the AIE graph produces output.
            sink_run.start();
            master_run.start();
            master_run.wait();
            sink_run.wait();

            const auto t2 = std::chrono::high_resolution_clock::now();

            output_buffer.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            float hardware_output[4] = {};
            output_buffer.read(hardware_output, sizeof(hardware_output), 0);

            const auto t3 = std::chrono::high_resolution_clock::now();
            last_output = hardware_output[0];

            timings[repetition] = {
                std::chrono::duration<double, std::nano>(t1 - t0).count(),
                std::chrono::duration<double, std::nano>(t2 - t1).count(),
                std::chrono::duration<double, std::nano>(t3 - t2).count(),
                std::chrono::duration<double, std::nano>(t3 - t0).count()};

            std::cout << "[Rep " << repetition
                      << "] upload=" << timings[repetition].upload_ns
                      << " ns | kernel=" << timings[repetition].kernel_ns
                      << " ns | download=" << timings[repetition].download_ns
                      << " ns | total=" << timings[repetition].total_ns
                      << " ns\n";
        }

        std::vector<uint32_t> marginal_x(256);
        std::vector<uint32_t> marginal_y(256);
        std::vector<uint32_t> joint(256 * 256);
        compute_histograms(rows, columns, floating_image, reference_image,
                           marginal_x.data(), marginal_y.data(), joint.data());
        const float cpu_output =
            mutual_information(marginal_x.data(), marginal_y.data(),
                               joint.data(), image_size);

        std::cout << "\nCPU result:         " << cpu_output
                  << "\nAccelerator result: " << last_output
                  << "\nDifference:         " << last_output - cpu_output
                  << '\n';

        const char* csv_environment = std::getenv("CSV_OUTPUT_DIR");
        std::string csv_directory =
            csv_environment ? csv_environment : CSV_OUTPUT_DIR;
        if (!csv_directory.empty() && csv_directory.back() != '/')
            csv_directory += '/';

        if (!csv_directory.empty() && !mkdir_p(csv_directory)) {
            std::cerr << "Error: cannot create CSV output directory "
                      << csv_directory << '\n';
            delete[] floating_image;
            delete[] reference_image;
            return EXIT_FAILURE;
        }

        const std::string csv_path = csv_directory + name + ".csv";
        std::ofstream csv(csv_path);
        if (!csv) {
            std::cerr << "Error: cannot open CSV file " << csv_path << '\n';
            delete[] floating_image;
            delete[] reference_image;
            return EXIT_FAILURE;
        }

        csv << "repetition,rows,cols,img_size,t_upload_ns,t_kernel_ns,"
               "t_download_ns,t_total_ns\n";
        for (int repetition = 0; repetition < repetitions; ++repetition) {
            csv << repetition << ',' << rows << ',' << columns << ','
                << image_size << ',' << timings[repetition].upload_ns << ','
                << timings[repetition].kernel_ns << ','
                << timings[repetition].download_ns << ','
                << timings[repetition].total_ns << '\n';
        }
        std::cout << "\nResults saved to: " << csv_path << '\n';
    } catch (const std::exception& error) {
        std::cerr << "XRT error: " << error.what() << '\n';
        delete[] floating_image;
        delete[] reference_image;
        return EXIT_FAILURE;
    }

    delete[] floating_image;
    delete[] reference_image;
    return EXIT_SUCCESS;
}

uint8_t* random_image(int image_size) {
    uint8_t* image = new uint8_t[image_size];
    for (int i = 0; i < image_size; ++i)
        image[i] = static_cast<uint8_t>(std::rand() % 256);
    return image;
}

void compute_histograms(int rows, int columns, const uint8_t* image,
                        const uint8_t* reference, uint32_t* marginal_x,
                        uint32_t* marginal_y, uint32_t* joint) {
    for (int i = 0; i < rows * columns; ++i) {
        const uint8_t x = image[i];
        const uint8_t y = reference[i];
        ++marginal_x[x];
        ++marginal_y[y];
        ++joint[256 * x + y];
    }
}

float entropy(const uint32_t* histogram, int histogram_length, int image_size) {
    float result = 0.0f;
    for (int i = 0; i < histogram_length; ++i) {
        const float probability =
            static_cast<float>(histogram[i]) / image_size;
        if (probability != 0.0f)
            result -= probability * std::log2(probability);
    }
    return result;
}

float mutual_information(const uint32_t* marginal_x,
                         const uint32_t* marginal_y, const uint32_t* joint,
                         int image_size) {
    return entropy(marginal_x, 256, image_size) +
           entropy(marginal_y, 256, image_size) -
           entropy(joint, 256 * 256, image_size);
}

bool mkdir_p(const std::string& path) {
    if (path.empty())
        return true;

    std::string current;
    for (const char character : path) {
        current += character;
        if (character != '/' || current.size() == 1)
            continue;
        if (mkdir(current.c_str(), 0775) != 0 && errno != EEXIST)
            return false;
    }
    if (path.back() != '/' && mkdir(path.c_str(), 0775) != 0 &&
        errno != EEXIST)
        return false;
    return true;
}
