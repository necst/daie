//===- test.cpp -------------------------------------------000---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2023, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdfloat>
#include <unistd.h>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

#include "test_utils.h"

#ifndef DATATYPES_USING_DEFINED
#define DATATYPES_USING_DEFINED
using INOUT0_DATATYPE = std::bfloat16_t;
using INOUT1_DATATYPE = std::bfloat16_t;
#endif

namespace po = boost::program_options;

// ----------------------------------------------------------------------------
// Verify results (specific to our design example)
// ----------------------------------------------------------------------------
struct softmax_stats_t {
  uint64_t element_pairs = 0;
  uint64_t exact_bit_matches = 0;
  uint64_t finite_pairs = 0;
  long double abs_err_sum = 0.0;
  long double rel_err_sum = 0.0;
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  long double ulp_sum = 0.0;
  uint32_t max_ulp = 0;
  double max_sum_diff = 0.0;
};

struct verify_result_t {
  int errors = 0;
  softmax_stats_t stats;
};

static inline uint32_t float_to_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

static inline uint32_t float_to_ordered_uint(float value) {
  uint32_t bits = float_to_bits(value);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static inline uint32_t ulp_diff_u32(float a, float b) {
  uint32_t oa = float_to_ordered_uint(a);
  uint32_t ob = float_to_ordered_uint(b);
  return (oa >= ob) ? (oa - ob) : (ob - oa);
}

static void update_pair(softmax_stats_t &s, float cand, float ref) {
  s.element_pairs++;
  if (float_to_bits(cand) == float_to_bits(ref))
    s.exact_bit_matches++;
  if (!std::isfinite(cand) || !std::isfinite(ref))
    return;

  s.finite_pairs++;
  const double abs_err = std::fabs((double)cand - (double)ref);
  const double denom = std::fabs((double)ref);
  const double rel_err = denom > 0.0 ? abs_err / denom : 0.0;
  s.abs_err_sum += abs_err;
  s.rel_err_sum += rel_err;
  if (abs_err > s.max_abs_err)
    s.max_abs_err = abs_err;
  if (rel_err > s.max_rel_err)
    s.max_rel_err = rel_err;

  const uint32_t ulp = ulp_diff_u32(cand, ref);
  s.ulp_sum += (long double)ulp;
  if (ulp > s.max_ulp)
    s.max_ulp = ulp;
}

template <typename T>
verify_result_t verify(int size, int tile_size, const std::vector<T> &A,
                       const std::vector<T> &B, int verbosity,
                       float verify_epsilon) {

  verify_result_t result;
  std::vector<float> RefVec(size);

  for (uint32_t t = 0; t < size; t += tile_size) {
    float xmax = (float)A[t];
    for (uint32_t i = 1; i < tile_size; i++)
      xmax = std::max(xmax, (float)A[t + i]);

    double running = 0.0;
    for (uint32_t i = 0; i < tile_size; i++) {
      float ez = std::exp((float)A[t + i] - xmax);
      running += ez;
      RefVec[t + i] = ez;
    }

    double ref_sum = 0.0;
    double cand_sum = 0.0;
    for (uint32_t i = 0; i < tile_size; i++) {
      RefVec[t + i] /= running;
      const float ref = RefVec[t + i];
      const float cand = (float)B[t + i];
      ref_sum += ref;
      cand_sum += cand;
      update_pair(result.stats, cand, ref);

      if (!test_utils::nearly_equal(ref, cand, verify_epsilon)) {
        std::cout << "Error in output " << cand << " != " << ref
                  << std::endl;
        result.errors++;
      } else {
        if (verbosity > 1)
          std::cout << "Correct output " << cand << " == " << ref
                    << std::endl;
      }
    }

    const double sum_diff = std::fabs(cand_sum - ref_sum);
    if (sum_diff > result.stats.max_sum_diff)
      result.stats.max_sum_diff = sum_diff;
  }
  return result;
}

static const char *resolve_machine(const std::string &override) {
  static char buf[256];
  if (!override.empty())
    return override.c_str();
  const char *env = std::getenv("DAIE_MACHINE");
  if (env && *env)
    return env;
  if (gethostname(buf, sizeof(buf)) != 0) {
    std::snprintf(buf, sizeof(buf), "%s", "unknown");
    return buf;
  }
  buf[sizeof(buf) - 1] = '\0';
  for (char *q = buf; *q; ++q) {
    if (*q == '.') {
      *q = '\0';
      break;
    }
  }
  return buf;
}

static const char *SOFTMAX_HEADER =
    "machine,isa,precision,vector_lanes,workload,vector_size,trials,seed,"
    "implementation,library,variant,seconds,throughput_elements_per_s,"
    "element_pairs,exact_bit_matches,finite_pairs,"
    "mean_abs_err,max_abs_err,mean_rel_err,max_rel_err,mean_ulp,max_ulp,"
    "max_sum_diff,checksum";

static int csv_open_or_create(const std::string &path, const char *header) {
  std::ifstream probe(path);
  bool needs_header =
      !probe.good() || probe.peek() == std::ifstream::traits_type::eof();
  probe.close();

  std::ofstream out(path, std::ios::app);
  if (!out) {
    std::cerr << "ERROR: cannot open " << path << " for append: "
              << std::strerror(errno) << "\n";
    return -1;
  }
  if (needs_header)
    out << header << "\n";
  return 0;
}

static void append_softmax_csv_row(const std::string &path,
                                   const std::string &machine_override,
                                   int vector_lanes, int vector_size,
                                   uint64_t trials, uint32_t seed,
                                   const std::string &implementation,
                                   const std::string &library,
                                   const std::string &variant, double seconds,
                                   const softmax_stats_t &s,
                                   double checksum) {
  if (csv_open_or_create(path, SOFTMAX_HEADER) != 0)
    return;

  const double throughput = seconds > 0.0
                                ? ((double)trials * (double)vector_size) / seconds
                                : 0.0;
  const double mean_abs = s.finite_pairs
                              ? (double)(s.abs_err_sum / (long double)s.finite_pairs)
                              : 0.0;
  const double mean_rel = s.finite_pairs
                              ? (double)(s.rel_err_sum / (long double)s.finite_pairs)
                              : 0.0;
  const double mean_ulp = s.finite_pairs
                              ? (double)(s.ulp_sum / (long double)s.finite_pairs)
                              : 0.0;

  std::ofstream out(path, std::ios::app);
  out << resolve_machine(machine_override) << ",aie,bf16," << vector_lanes
      << ",softmax," << vector_size << "," << trials << ",0x" << std::hex
      << std::setw(8) << std::setfill('0') << seed << std::dec
      << std::setfill(' ') << "," << implementation << "," << library << ","
      << variant << "," << std::fixed << std::setprecision(6) << seconds << ","
      << std::setprecision(3) << throughput << "," << s.element_pairs << ","
      << s.exact_bit_matches << "," << s.finite_pairs << ","
      << std::scientific << std::setprecision(6) << mean_abs << ","
      << s.max_abs_err << "," << mean_rel << "," << s.max_rel_err << ","
      << std::fixed << std::setprecision(6) << mean_ulp << "," << s.max_ulp
      << "," << std::scientific << std::setprecision(6) << s.max_sum_diff
      << "," << checksum << "\n";
}

int main(int argc, const char *argv[]) {

  // Program arguments parsing
  po::options_description desc("Allowed options");
  po::variables_map vm;
  test_utils::add_default_options(desc);
  desc.add_options()
      ("csv", po::value<std::string>()->default_value("softmax_entropy.csv"),
       "CPU softmax_test-compatible CSV output path")
      ("machine", po::value<std::string>()->default_value(""),
       "machine name to write in CSV; defaults to DAIE_MACHINE or hostname")
      ("implementation",
       po::value<std::string>()->default_value("softmax_bf16"),
       "implementation name to write in CSV")
      ("library", po::value<std::string>()->default_value("aie"),
       "library name to write in CSV")
      ("variant", po::value<std::string>()->default_value("default"),
       "variant name to write in CSV")
      ("seed", po::value<uint32_t>()->default_value(42),
       "input RNG seed")
      ("vector-lanes", po::value<int>()->default_value(16),
       "implementation vector lane count to write in CSV")
      ("verify-epsilon", po::value<float>()->default_value(0.04f),
       "relative tolerance used for the existing pass/fail verification");

  test_utils::parse_options(argc, argv, desc, vm);

  int verbosity = vm["verbosity"].as<int>();
  int do_verify = vm["verify"].as<bool>();
  int n_iterations = vm["iters"].as<int>();
  int n_warmup_iterations = vm["warmup"].as<int>();
  int trace_size = vm["trace_sz"].as<int>();
  const std::string csv_path = vm["csv"].as<std::string>();
  const std::string machine = vm["machine"].as<std::string>();
  const std::string implementation = vm["implementation"].as<std::string>();
  const std::string library = vm["library"].as<std::string>();
  const std::string variant = vm["variant"].as<std::string>();
  const uint32_t seed = vm["seed"].as<uint32_t>();
  const int vector_lanes = vm["vector-lanes"].as<int>();
  const float verify_epsilon = vm["verify-epsilon"].as<float>();

  int TILE_SIZE = 4096;
  int INOUT0_VOLUME = 4 * 1024 * 1024; // Input (4,194,304 BF16 elements)
  int INOUT1_VOLUME = INOUT0_VOLUME; // Output

  size_t INOUT0_SIZE = INOUT0_VOLUME * sizeof(INOUT0_DATATYPE);
  size_t INOUT1_SIZE = INOUT1_VOLUME * sizeof(INOUT1_DATATYPE);

  size_t OUT_SIZE = INOUT1_SIZE + trace_size;

  srand(seed);

  // Load instruction sequence
  std::vector<uint32_t> instr_v =
      test_utils::load_instr_binary(vm["instr"].as<std::string>());
  if (verbosity >= 1)
    std::cout << "Sequence instr count: " << instr_v.size() << "\n";

  // ------------------------------------------------------
  // Get device, load the xclbin & kernel and register them
  // ------------------------------------------------------
  xrt::device device;
  xrt::kernel kernel;

  test_utils::init_xrt_load_kernel(device, kernel, verbosity,
                                   vm["xclbin"].as<std::string>(),
                                   vm["kernel"].as<std::string>());

  // ------------------------------------------------------
  // Initialize input/ output buffer sizes and sync them
  // ------------------------------------------------------
  auto bo_instr = xrt::bo(device, instr_v.size() * sizeof(int),
                          XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  auto bo_inout0 =
      xrt::bo(device, INOUT0_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_inout1 =
      xrt::bo(device, OUT_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
  // Assumes trace will only be added to inout1

  if (verbosity >= 1)
    std::cout << "Writing data into buffer objects.\n";

  // Initialize instruction buffer
  void *bufInstr = bo_instr.map<void *>();
  memcpy(bufInstr, instr_v.data(), instr_v.size() * sizeof(int));

  // Initialize Inout buffer 0 with ascending bfloat16 raw patterns
  // All of them ...
  INOUT0_DATATYPE *bufInOut0 = bo_inout0.map<INOUT0_DATATYPE *>();
  std::vector<INOUT0_DATATYPE> AVec(INOUT0_VOLUME);
  for (int i = 0; i < INOUT0_VOLUME; i++) {
    AVec[i] = test_utils::random_bfloat16_t((std::bfloat16_t)8.0,
                                            (std::bfloat16_t)-4.0);
  }
  memcpy(bufInOut0, AVec.data(), (AVec.size() * sizeof(INOUT0_DATATYPE)));

  // Initialize Inout buffer 1 with zeros
  char *bufInOut1 = bo_inout1.map<char *>();
  memset(bufInOut1, 0, OUT_SIZE); // Zeroes out INOUT1_VOLUME + trace_size

  // Sync buffers to update input buffer values
  bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_inout0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_inout1.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  // ------------------------------------------------------
  // Initialize run configs
  // ------------------------------------------------------
  unsigned num_iter = n_iterations + n_warmup_iterations;
  float npu_time_total = 0;
  float npu_time_min = 9999999;
  float npu_time_max = 0;
  double checksum = 0.0;
  verify_result_t verify_result;
  bool verified_once = false;

  int errors = 0;

  // ------------------------------------------------------
  // Main run loop
  // ------------------------------------------------------
  for (unsigned iter = 0; iter < num_iter; iter++) {

    if (verbosity >= 1) {
      std::cout << "Running Kernel.\n";
    }

    // Run kernel
    if (verbosity >= 1)
      std::cout << "Running Kernel.\n";
    auto start = std::chrono::high_resolution_clock::now();
    unsigned int opcode = 3;
    auto run = kernel(opcode, bo_instr, instr_v.size(), bo_inout0, bo_inout1);
    run.wait();
    auto stop = std::chrono::high_resolution_clock::now();
    bo_inout1.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    if (iter < n_warmup_iterations) {
      /* Warmup iterations do not count towards average runtime. */
      continue;
    }

    // Copy output results and verify they are correct
    std::vector<INOUT1_DATATYPE> BVec(INOUT1_VOLUME);

    memcpy(BVec.data(), bufInOut1, (BVec.size() * sizeof(INOUT1_DATATYPE)));
    if (do_verify && !verified_once) {
      if (verbosity >= 1) {
        std::cout << "Verifying results ..." << std::endl;
      }
      auto vstart = std::chrono::system_clock::now();
      verify_result = verify(INOUT0_VOLUME, TILE_SIZE, AVec, BVec, verbosity,
                             verify_epsilon);
      verified_once = true;
      errors = verify_result.errors;
      auto vstop = std::chrono::system_clock::now();
      float vtime =
          std::chrono::duration_cast<std::chrono::seconds>(vstop - vstart)
              .count();
      if (verbosity >= 1) {
        std::cout << "Verify time: " << vtime << "secs." << std::endl;
      }
    } else {
      if (verbosity >= 1)
        std::cout << "WARNING: results not verified." << std::endl;
    }

    for (const auto &value : BVec)
      checksum += (double)(float)value;

    // Write trace values if trace_size > 0
    if (trace_size > 0) {
      test_utils::write_out_trace(((char *)bufInOut1) + INOUT1_SIZE, trace_size,
                                  vm["trace_file"].as<std::string>());
    }

    // Accumulate run times
    float npu_time =
        std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
            .count();

    npu_time_total += npu_time;
    npu_time_min = (npu_time < npu_time_min) ? npu_time : npu_time_min;
    npu_time_max = (npu_time > npu_time_max) ? npu_time : npu_time_max;
  }

  // ------------------------------------------------------
  // Print verification and timing results
  // ------------------------------------------------------

  // TODO - Mac count to guide gflops
  float macs = 0;

  std::cout << std::endl
            << "Avg NPU time: " << npu_time_total / n_iterations << "us."
            << std::endl;
  if (macs > 0)
    std::cout << "Avg NPU gflops: "
              << macs / (1000 * npu_time_total / n_iterations) << std::endl;

  std::cout << std::endl
            << "Min NPU time: " << npu_time_min << "us." << std::endl;
  if (macs > 0)
    std::cout << "Max NPU gflops: " << macs / (1000 * npu_time_min)
              << std::endl;

  std::cout << std::endl
            << "Max NPU time: " << npu_time_max << "us." << std::endl;
  if (macs > 0)
    std::cout << "Min NPU gflops: " << macs / (1000 * npu_time_max)
              << std::endl;

  if (do_verify) {
    const softmax_stats_t &s = verify_result.stats;
    const double mean_ulp =
        s.finite_pairs ? (double)(s.ulp_sum / (long double)s.finite_pairs) : 0.0;
    const double mean_abs =
        s.finite_pairs ? (double)(s.abs_err_sum / (long double)s.finite_pairs) : 0.0;
    const double mean_rel =
        s.finite_pairs ? (double)(s.rel_err_sum / (long double)s.finite_pairs) : 0.0;
    std::cout << "Accuracy: mean_abs=" << mean_abs
              << " max_abs=" << s.max_abs_err << " mean_rel=" << mean_rel
              << " max_rel=" << s.max_rel_err << " mean_ulp=" << mean_ulp
              << " max_ulp=" << s.max_ulp
              << " max_sum_diff=" << s.max_sum_diff << std::endl;
  }

  append_softmax_csv_row(csv_path, machine, vector_lanes, TILE_SIZE,
                         INOUT0_VOLUME / TILE_SIZE, seed, implementation,
                         library, variant,
                         (npu_time_total / n_iterations) * 1.0e-6,
                         verify_result.stats, checksum);
  std::cout << "Wrote: " << csv_path << std::endl;

  if (!errors) {
    std::cout << "\nPASS!\n\n";
    return 0;
  } else {
    std::cout << "\nError count: " << errors << "\n\n";
    std::cout << "\nFailed.\n\n";
    return 1;
  }
}
