//===- test.cpp ----------------------------------------------------------===//

#include <algorithm>
#include <bit>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

#include "test_utils.h"

namespace po = boost::program_options;

using DATA_TYPE = std::bfloat16_t;

struct OutputSummary {
  uint64_t checksum = 0;
  uint32_t nan_count = 0;
  uint32_t pos_inf_count = 0;
  uint32_t neg_inf_count = 0;
  uint32_t zero_count = 0;
  uint32_t subnormal_count = 0;
};

static std::uint16_t bits_from_bf16(std::bfloat16_t value) {
  return std::bit_cast<std::uint16_t>(value);
}

static OutputSummary summarize_output(const std::vector<DATA_TYPE> &output) {
  OutputSummary summary;
  for (DATA_TYPE value : output) {
    std::uint16_t bits = bits_from_bf16(value);
    std::uint16_t abs_bits = bits & 0x7FFF;
    summary.checksum = (summary.checksum * 1315423911ULL) ^ bits;

    if (abs_bits > 0x7F80) {
      summary.nan_count++;
    } else if (bits == 0x7F80) {
      summary.pos_inf_count++;
    } else if (bits == 0xFF80) {
      summary.neg_inf_count++;
    } else if (abs_bits == 0) {
      summary.zero_count++;
    } else if (abs_bits < 0x0080) {
      summary.subnormal_count++;
    }
  }
  return summary;
}

int main(int argc, const char *argv[]) {
  po::options_description desc("Allowed options");
  po::variables_map vm;
  test_utils::add_default_options(desc);
  test_utils::parse_options(argc, argv, desc, vm);

  int verbosity = vm["verbosity"].as<int>();
  int n_iterations = vm["iters"].as<int>();
  int n_warmup_iterations = vm["warmup"].as<int>();

  constexpr int VOLUME = 65536;
  constexpr size_t BUF_SIZE = VOLUME * sizeof(DATA_TYPE);

  std::vector<uint32_t> instr_v =
      test_utils::load_instr_binary(vm["instr"].as<std::string>());

  auto device = xrt::device(0);
  auto xclbin = xrt::xclbin(vm["xclbin"].as<std::string>());
  std::string node = vm["kernel"].as<std::string>();
  auto xkernels = xclbin.get_kernels();
  auto xkernel = *std::find_if(xkernels.begin(), xkernels.end(),
                               [node](xrt::xclbin::kernel &k) {
                                 return k.get_name().rfind(node, 0) == 0;
                               });
  device.register_xclbin(xclbin);
  xrt::hw_context context(device, xclbin.get_uuid());
  auto kernel = xrt::kernel(context, xkernel.get_name());

  auto bo_instr = xrt::bo(device, instr_v.size() * sizeof(int),
                          XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  auto bo_in =
      xrt::bo(device, BUF_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_out =
      xrt::bo(device, BUF_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));

  std::memcpy(bo_instr.map<void *>(), instr_v.data(),
              instr_v.size() * sizeof(int));

  auto *in_ptr = bo_in.map<DATA_TYPE *>();
  std::vector<DATA_TYPE> input(VOLUME);
  for (int i = 0; i < VOLUME; ++i)
    input[i] = std::bit_cast<DATA_TYPE>(static_cast<std::uint16_t>(i));
  std::memcpy(in_ptr, input.data(), BUF_SIZE);

  bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_in.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  unsigned num_iter = n_iterations + n_warmup_iterations;
  double npu_time_total_us = 0.0;
  double npu_time_min_us = std::numeric_limits<double>::max();
  double npu_time_max_us = 0.0;

  for (unsigned iter = 0; iter < num_iter; ++iter) {
    if (verbosity >= 1)
      std::cout << "Running kernel iteration " << (iter + 1) << "/" << num_iter
                << "\n";

    unsigned int opcode = 3;
    auto start = std::chrono::high_resolution_clock::now();
    auto run = kernel(opcode, bo_instr, instr_v.size(), bo_in, bo_out);
    run.wait();
    auto stop = std::chrono::high_resolution_clock::now();
    bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    if (iter < static_cast<unsigned>(n_warmup_iterations))
      continue;

    double elapsed_us =
        std::chrono::duration<double, std::micro>(stop - start).count();
    npu_time_total_us += elapsed_us;
    npu_time_min_us = std::min(npu_time_min_us, elapsed_us);
    npu_time_max_us = std::max(npu_time_max_us, elapsed_us);
  }

  auto *out_ptr = bo_out.map<DATA_TYPE *>();
  std::vector<DATA_TYPE> output(VOLUME);
  std::memcpy(output.data(), out_ptr, BUF_SIZE);

  OutputSummary summary = summarize_output(output);
  std::cout << "Processed bf16 inputs: " << VOLUME << "\n";
  std::cout << "Output summary:"
            << " checksum=0x" << std::hex << summary.checksum << std::dec
            << " nan=" << summary.nan_count
            << " pos_inf=" << summary.pos_inf_count
            << " neg_inf=" << summary.neg_inf_count
            << " zero=" << summary.zero_count
            << " subnormal=" << summary.subnormal_count << "\n";

  if (n_iterations > 0) {
    double avg_us = npu_time_total_us / static_cast<double>(n_iterations);
    std::cout << "Timing: avg=" << avg_us << " us"
              << " min=" << npu_time_min_us << " us"
              << " max=" << npu_time_max_us << " us"
              << " iterations=" << n_iterations
              << " warmup=" << n_warmup_iterations << "\n";
  }

  return 0;
}
