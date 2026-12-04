//===- test.cpp ------------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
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

struct entropy_stats_t {
  uint64_t trial_pairs = 0;
  uint64_t exact_bit_matches = 0;
  uint64_t finite_pairs = 0;
  long double abs_err_sum = 0.0;
  long double rel_err_sum = 0.0;
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  long double ulp_sum = 0.0;
  uint32_t max_ulp = 0;
};

struct verify_result_t {
  int errors = 0;
  entropy_stats_t stats;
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

static void update_pair(entropy_stats_t &s, float cand, float ref) {
  s.trial_pairs++;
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

static uint32_t xorshift32(uint32_t &state) {
  uint32_t x = state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  state = x ? x : 0x12345678u;
  return state;
}

template <typename T>
static void fill_probability_tiles(std::vector<T> &A, int tile_size,
                                   uint32_t max_count, uint32_t seed) {
  uint32_t rng = seed ? seed : 0xC0FFEEu;
  std::vector<uint32_t> counts(tile_size);
  const int tiles = (int)A.size() / tile_size;

  for (int t = 0; t < tiles; ++t) {
    uint64_t total = 0;
    for (int i = 0; i < tile_size; ++i) {
      const uint32_t r = xorshift32(rng);
      const uint32_t c = max_count == 0 ? 0u : (r % (max_count + 1u));
      counts[i] = c;
      total += c;
    }
    if (total == 0) {
      counts[0] = 1;
      total = 1;
    }
    for (int i = 0; i < tile_size; ++i) {
      const float p = (float)((double)counts[i] / (double)total);
      A[(uint64_t)t * tile_size + i] = (T)p;
    }
  }
}

template <typename T>
static float entropy_ref_tile(const std::vector<T> &A, uint64_t offset,
                              int tile_size) {
  double acc = 0.0;
  for (int i = 0; i < tile_size; ++i) {
    const float p = (float)A[offset + i];
    if (p == 0.0f)
      continue;
    acc -= (double)p * (double)std::log2(p);
  }
  return (float)acc;
}

static bool close_enough(float cand, float ref, float epsilon) {
  if (std::isnan(cand) || std::isnan(ref))
    return false;
  if (std::isinf(cand) || std::isinf(ref))
    return cand == ref;
  const float abs_err = std::fabs(cand - ref);
  const float denom = std::max(std::fabs(ref), 1.0f);
  return abs_err <= epsilon || abs_err <= epsilon * denom;
}

template <typename T>
verify_result_t verify(int size, int tile_size, const std::vector<T> &A,
                       const std::vector<T> &B, int verbosity,
                       float verify_epsilon) {
  verify_result_t result;

  for (int t = 0; t < size; t += tile_size) {
    const float ref = entropy_ref_tile(A, t, tile_size);
    const float cand = (float)B[t];
    update_pair(result.stats, cand, ref);

    if (!close_enough(cand, ref, verify_epsilon)) {
      std::cout << "Error in entropy tile " << (t / tile_size) << ": "
                << cand << " != " << ref << std::endl;
      result.errors++;
    } else if (verbosity > 1) {
      std::cout << "Correct entropy tile " << (t / tile_size) << ": "
                << cand << " == " << ref << std::endl;
    }

    for (int i = 1; i < tile_size; ++i) {
      const float tail = (float)B[t + i];
      if (tail != 0.0f) {
        if (verbosity > 0) {
          std::cout << "Nonzero tail output at tile " << (t / tile_size)
                    << " lane " << i << ": " << tail << std::endl;
        }
        result.errors++;
        break;
      }
    }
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

static const char *ENTROPY_HEADER =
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

static void append_entropy_csv_row(const std::string &path,
                                   const std::string &machine_override,
                                   int vector_lanes, int vector_size,
                                   uint64_t trials, uint32_t seed,
                                   const std::string &implementation,
                                   const std::string &library,
                                   const std::string &variant, double seconds,
                                   const entropy_stats_t &s,
                                   double checksum) {
  if (csv_open_or_create(path, ENTROPY_HEADER) != 0)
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
      << ",entropy," << vector_size << "," << trials << ",0x" << std::hex
      << std::setw(8) << std::setfill('0') << seed << std::dec
      << std::setfill(' ') << "," << implementation << "," << library << ","
      << variant << "," << std::fixed << std::setprecision(6) << seconds << ","
      << std::setprecision(3) << throughput << "," << s.trial_pairs << ","
      << s.exact_bit_matches << "," << s.finite_pairs << ","
      << std::scientific << std::setprecision(6) << mean_abs << ","
      << s.max_abs_err << "," << mean_rel << "," << s.max_rel_err << ","
      << std::fixed << std::setprecision(6) << mean_ulp << "," << s.max_ulp
      << "," << std::scientific << std::setprecision(6) << 0.0 << ","
      << checksum << "\n";
}

int main(int argc, const char *argv[]) {
  po::options_description desc("Allowed options");
  po::variables_map vm;
  test_utils::add_default_options(desc);
  desc.add_options()
      ("csv", po::value<std::string>()->default_value("softmax_entropy.csv"),
       "CPU softmax_entropy-compatible CSV output path")
      ("machine", po::value<std::string>()->default_value(""),
       "machine name to write in CSV; defaults to DAIE_MACHINE or hostname")
      ("implementation",
       po::value<std::string>()->default_value("entropy_daie_bf16"),
       "implementation name to write in CSV")
      ("library", po::value<std::string>()->default_value("daie"),
       "library name to write in CSV")
      ("variant", po::value<std::string>()->default_value("aie"),
       "variant name to write in CSV")
      ("seed", po::value<uint32_t>()->default_value(42),
       "input RNG seed")
      ("max-count", po::value<uint32_t>()->default_value(1024),
       "maximum random histogram count per bin before normalization")
      ("vector-lanes", po::value<int>()->default_value(32),
       "implementation vector lane count to write in CSV")
      ("verify-epsilon", po::value<float>()->default_value(0.08f),
       "absolute/relative tolerance used for pass/fail verification");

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
  const uint32_t max_count = vm["max-count"].as<uint32_t>();
  const int vector_lanes = vm["vector-lanes"].as<int>();
  const float verify_epsilon = vm["verify-epsilon"].as<float>();

  int TILE_SIZE = 4096;
  int INOUT0_VOLUME = 4 * 1024 * 1024;
  int INOUT1_VOLUME = INOUT0_VOLUME;
  const uint64_t trials = INOUT0_VOLUME / TILE_SIZE;

  size_t INOUT0_SIZE = INOUT0_VOLUME * sizeof(INOUT0_DATATYPE);
  size_t INOUT1_SIZE = INOUT1_VOLUME * sizeof(INOUT1_DATATYPE);
  size_t OUT_SIZE = INOUT1_SIZE + trace_size;

  std::vector<uint32_t> instr_v =
      test_utils::load_instr_binary(vm["instr"].as<std::string>());
  if (verbosity >= 1)
    std::cout << "Sequence instr count: " << instr_v.size() << "\n";

  xrt::device device;
  xrt::kernel kernel;

  test_utils::init_xrt_load_kernel(device, kernel, verbosity,
                                   vm["xclbin"].as<std::string>(),
                                   vm["kernel"].as<std::string>());

  auto bo_instr = xrt::bo(device, instr_v.size() * sizeof(int),
                          XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  auto bo_inout0 =
      xrt::bo(device, INOUT0_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_inout1 =
      xrt::bo(device, OUT_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));

  if (verbosity >= 1)
    std::cout << "Writing entropy probability tiles into buffer objects.\n";

  void *bufInstr = bo_instr.map<void *>();
  memcpy(bufInstr, instr_v.data(), instr_v.size() * sizeof(int));

  INOUT0_DATATYPE *bufInOut0 = bo_inout0.map<INOUT0_DATATYPE *>();
  std::vector<INOUT0_DATATYPE> AVec(INOUT0_VOLUME);
  fill_probability_tiles(AVec, TILE_SIZE, max_count, seed);
  memcpy(bufInOut0, AVec.data(), (AVec.size() * sizeof(INOUT0_DATATYPE)));

  char *bufInOut1 = bo_inout1.map<char *>();
  memset(bufInOut1, 0, OUT_SIZE);

  bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_inout0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_inout1.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  unsigned num_iter = n_iterations + n_warmup_iterations;
  float npu_time_total = 0;
  float npu_time_min = 9999999;
  float npu_time_max = 0;
  double checksum = 0.0;
  verify_result_t verify_result;
  bool verified_once = false;

  int errors = 0;

  for (unsigned iter = 0; iter < num_iter; iter++) {
    if (verbosity >= 1)
      std::cout << "Running Kernel.\n";

    auto start = std::chrono::high_resolution_clock::now();
    unsigned int opcode = 3;
    auto run = kernel(opcode, bo_instr, instr_v.size(), bo_inout0, bo_inout1);
    run.wait();
    auto stop = std::chrono::high_resolution_clock::now();
    bo_inout1.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    if (iter < n_warmup_iterations)
      continue;

    std::vector<INOUT1_DATATYPE> BVec(INOUT1_VOLUME);
    memcpy(BVec.data(), bufInOut1, (BVec.size() * sizeof(INOUT1_DATATYPE)));

    if (do_verify && !verified_once) {
      if (verbosity >= 1)
        std::cout << "Verifying entropy results ..." << std::endl;
      auto vstart = std::chrono::system_clock::now();
      verify_result =
          verify(INOUT0_VOLUME, TILE_SIZE, AVec, BVec, verbosity, verify_epsilon);
      verified_once = true;
      errors = verify_result.errors;
      auto vstop = std::chrono::system_clock::now();
      float vtime =
          std::chrono::duration_cast<std::chrono::seconds>(vstop - vstart)
              .count();
      if (verbosity >= 1)
        std::cout << "Verify time: " << vtime << "secs." << std::endl;
    } else if (verbosity >= 1) {
      std::cout << "WARNING: results not verified." << std::endl;
    }

    for (uint64_t t = 0; t < trials; ++t)
      checksum += (double)(float)BVec[t * TILE_SIZE];

    if (trace_size > 0) {
      test_utils::write_out_trace(((char *)bufInOut1) + INOUT1_SIZE, trace_size,
                                  vm["trace_file"].as<std::string>());
    }

    float npu_time =
        std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
            .count();

    npu_time_total += npu_time;
    npu_time_min = (npu_time < npu_time_min) ? npu_time : npu_time_min;
    npu_time_max = (npu_time > npu_time_max) ? npu_time : npu_time_max;
  }

  std::cout << std::endl
            << "Avg NPU time: " << npu_time_total / n_iterations << "us."
            << std::endl;
  std::cout << std::endl
            << "Min NPU time: " << npu_time_min << "us." << std::endl;
  std::cout << std::endl
            << "Max NPU time: " << npu_time_max << "us." << std::endl;

  if (do_verify) {
    const entropy_stats_t &s = verify_result.stats;
    const double mean_ulp =
        s.finite_pairs ? (double)(s.ulp_sum / (long double)s.finite_pairs) : 0.0;
    const double mean_abs =
        s.finite_pairs ? (double)(s.abs_err_sum / (long double)s.finite_pairs) : 0.0;
    const double mean_rel =
        s.finite_pairs ? (double)(s.rel_err_sum / (long double)s.finite_pairs) : 0.0;
    std::cout << "Accuracy: mean_abs=" << mean_abs
              << " max_abs=" << s.max_abs_err << " mean_rel=" << mean_rel
              << " max_rel=" << s.max_rel_err << " mean_ulp=" << mean_ulp
              << " max_ulp=" << s.max_ulp << std::endl;
  }

  append_entropy_csv_row(csv_path, machine, vector_lanes, TILE_SIZE, trials,
                         seed, implementation, library, variant,
                         (npu_time_total / n_iterations) * 1.0e-6,
                         verify_result.stats, checksum);
  std::cout << "Wrote: " << csv_path << std::endl;

  if (!errors) {
    std::cout << "\nPASS!\n\n";
    return 0;
  }

  std::cout << "\nError count: " << errors << "\n\n";
  std::cout << "\nFailed.\n\n";
  return 1;
}
