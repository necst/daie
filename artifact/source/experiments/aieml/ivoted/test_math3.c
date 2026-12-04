//===- test_math3.c ---------------------------------------------*- C++ -*-===//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <boost/program_options.hpp>
namespace po = boost::program_options;

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

#include "utils.hpp"

struct args {
  int verbosity;
  int do_verify;
  int n_iterations;
  int n_warmup_iterations;
  int chain_iters;
  int chain_tiles;
  int trace_size;
  std::string instr;
  std::string xclbin;
  std::string kernel;
  std::string test;
  std::string csv;
  std::string error_csv;
  std::string trace_file;
  bool run_exhaustive;
  bool run_exceptions;
  bool run_range16;
  bool run_range32;
  bool run_chained;
  bool exclude_exp_128;
  bool normal_inputs;
  bool exclude_subnormal_outputs;
  bool exclude_specials_subnormals_zeros;
};

enum op_mode : int32_t {
  OP_GT = 0,
  OP_EQ = 1,
  OP_ROUND = 2,
  OP_INV = 3,
  OP_LOG2 = 4,
  OP_EXP2 = 5,
  OP_LN = 6,
  OP_LOG10 = 7,
  OP_EXP_E = 8,
  OP_EXP10 = 9,
};
enum impl_mode : int32_t {
  IMPL_DEFAULT = 0,
  IMPL_DAIE_UNSAFE = 1,
  IMPL_DAIE = 2,
};
enum test_kind : int32_t { TEST_EXHAUSTIVE = 0, TEST_CHAINED = 1 };
constexpr int kTileSize = 1024;
constexpr int kModeWordsPerTile = 5;
constexpr op_mode kAccuracyOps[] = {OP_INV, OP_LOG2, OP_LN,  OP_LOG10,
                                    OP_EXP2, OP_EXP_E, OP_EXP10};
constexpr impl_mode kImpls[] = {IMPL_DEFAULT, IMPL_DAIE_UNSAFE, IMPL_DAIE};

static bool is_bf16_subnormal(std::uint16_t raw);

static void configure_test_selection(args &a) {
  if (a.test == "all") {
    a.run_exhaustive = true;
    a.run_exceptions = true;
    a.run_range16 = true;
    a.run_range32 = true;
    a.run_chained = true;
  } else if (a.test == "both") {
    a.run_exhaustive = true;
    a.run_exceptions = false;
    a.run_range16 = false;
    a.run_range32 = false;
    a.run_chained = true;
  } else if (a.test == "exhaustive") {
    a.run_exhaustive = true;
    a.run_exceptions = false;
    a.run_range16 = false;
    a.run_range32 = false;
    a.run_chained = false;
  } else if (a.test == "normal") {
    a.run_exhaustive = true;
    a.run_exceptions = false;
    a.run_range16 = false;
    a.run_range32 = false;
    a.run_chained = false;
    a.normal_inputs = true;
  } else if (a.test == "normal-nosubout") {
    a.run_exhaustive = true;
    a.run_exceptions = false;
    a.run_range16 = false;
    a.run_range32 = false;
    a.run_chained = false;
    a.normal_inputs = true;
    a.exclude_subnormal_outputs = true;
  } else if (a.test == "exceptions") {
    a.run_exhaustive = false;
    a.run_exceptions = true;
    a.run_range16 = false;
    a.run_range32 = false;
    a.run_chained = false;
  } else if (a.test == "range16") {
    a.run_exhaustive = false;
    a.run_exceptions = false;
    a.run_range16 = true;
    a.run_range32 = false;
    a.run_chained = false;
  } else if (a.test == "range32") {
    a.run_exhaustive = false;
    a.run_exceptions = false;
    a.run_range16 = false;
    a.run_range32 = true;
    a.run_chained = false;
  } else if (a.test == "chained") {
    a.run_exhaustive = false;
    a.run_exceptions = false;
    a.run_range16 = false;
    a.run_range32 = false;
    a.run_chained = true;
  } else {
    throw std::runtime_error("Unsupported --test value '" + a.test +
                             "'. Use exhaustive, normal, normal-nosubout, exceptions, range16, range32, chained, both, or all.");
  }
}

static args parse_args(int argc, const char *argv[]) {
  po::options_description desc("Allowed options");
  po::variables_map vm;
  utils::add_default_options(desc);
  desc.add_options()
      ("test", po::value<std::string>()->default_value("both"),
       "which test to run: exhaustive, normal, normal-nosubout, exceptions, range16, range32, chained, both, or all")
      ("csv", po::value<std::string>()->default_value("math3_results.csv"),
       "CSV output path for benchmark summaries")
      ("error-csv",
       po::value<std::string>()->default_value("math3_error_details.csv"),
       "CSV output path for per-sample exhaustive verification data")
      ("exclude-exp-128", po::value<bool>()->default_value(false),
       "exclude BF16 values with all-ones exponent field (NaN/Inf encodings) from verification inputs")
      ("normal-inputs", po::value<bool>()->default_value(false),
       "keep only finite normal BF16 inputs by excluding exponent field 0 and all-ones exponent field")
      ("exclude-subnormal-outputs", po::value<bool>()->default_value(false),
       "drop inputs whose BF16-rounded CPU reference output is subnormal for the current op")
      ("exclude-specials-subnormals-zeros",
       po::value<bool>()->default_value(false),
       "exclude NaNs, infinities, signed zeros, and BF16 subnormals from generated inputs")
      ("chain-iters", po::value<int>()->default_value(1000000),
       "number of dependent in-kernel iterations for the chained benchmark")
      ("chain-tiles", po::value<int>()->default_value(1),
       "number of tiles that run the chained benchmark");
  utils::parse_options(argc, argv, desc, vm);

  args a;
  a.verbosity = vm["verbosity"].as<int>();
  a.do_verify = vm["verify"].as<bool>();
  a.n_iterations = vm.count("repeat")
                         ? vm["repeat"].as<int>()
                         : (vm.count("repetitions") ? vm["repetitions"].as<int>()
                                                     : vm["iters"].as<int>());
  a.n_warmup_iterations = vm["warmup"].as<int>();
  a.chain_iters = vm["chain-iters"].as<int>();
  a.chain_tiles = vm["chain-tiles"].as<int>();
  a.trace_size = vm["trace_sz"].as<int>();
  a.instr = vm["instr"].as<std::string>();
  a.xclbin = vm["xclbin"].as<std::string>();
  a.kernel = vm["kernel"].as<std::string>();
  a.test = vm["test"].as<std::string>();
  a.csv = vm["csv"].as<std::string>();
  a.error_csv = vm["error-csv"].as<std::string>();
  a.trace_file = vm["trace_file"].as<std::string>();
  a.exclude_exp_128 = vm["exclude-exp-128"].as<bool>();
  a.normal_inputs = vm["normal-inputs"].as<bool>();
  a.exclude_subnormal_outputs = vm["exclude-subnormal-outputs"].as<bool>();
  a.exclude_specials_subnormals_zeros =
      vm["exclude-specials-subnormals-zeros"].as<bool>();
  configure_test_selection(a);
  if (a.n_iterations <= 0)
    throw std::runtime_error("--iters/--repeat must be positive");
  if (a.n_warmup_iterations < 0)
    throw std::runtime_error("--warmup must be nonnegative");
  if (a.run_chained && a.chain_iters <= 0)
    throw std::runtime_error("--chain-iters must be positive");
  if (a.run_chained && a.chain_tiles <= 0)
    throw std::runtime_error("--chain-tiles must be positive");
  return a;
}

static int initialize_full_bf16_domain(std::int16_t *buf, int size,
                                       bool exclude_exp_128,
                                       bool normal_inputs,
                                       bool exclude_specials_subnormals_zeros) {
  constexpr std::uint16_t kExpMask = 0x7F80u;
  constexpr std::uint16_t kMantMask = 0x007Fu;
  constexpr std::uint16_t kDefaultNaN = 0x7FC0u;
  std::vector<std::uint16_t> values;
  values.reserve(size);

  for (int raw_i = 0; raw_i < (1 << 16); ++raw_i) {
    std::uint16_t raw = static_cast<std::uint16_t>(raw_i);
    const std::uint16_t exp_bits = raw & kExpMask;
    const bool has_exp_zero = exp_bits == 0;
    const bool has_exp_all_ones = exp_bits == kExpMask;
    if (normal_inputs && (has_exp_zero || has_exp_all_ones))
      continue;
    if (exclude_exp_128 && has_exp_all_ones)
      continue;
    if (exclude_specials_subnormals_zeros &&
        (has_exp_all_ones || is_bf16_subnormal(raw) || (raw & 0x7FFFu) == 0))
      continue;

    const bool is_nan = has_exp_all_ones && ((raw & kMantMask) != 0);
    if (is_nan)
      raw = kDefaultNaN;
    values.push_back(raw);
  }

  if (values.empty())
    throw std::runtime_error("No BF16 inputs available after filtering");

  const int active_values = std::min<int>(size, values.size());
  for (int i = 0; i < size; ++i)
    buf[i] = static_cast<std::int16_t>(values[static_cast<size_t>(i % active_values)]);

  return active_values;
}

static int initialize_exception_bf16_domain(std::int16_t *buf, int size) {
  if (size <= 0)
    throw std::runtime_error("Exception input size must be positive");

  static constexpr std::uint16_t kExceptionInputs[] = {
      0x0000u, // +0
      0x8000u, // -0
      0x7F80u, // +inf
      0xFF80u, // -inf
      0x7FC0u, // quiet NaN
      0x7F81u, // signaling NaN
      0x0001u, // min positive subnormal
      0x007Fu, // max positive subnormal
      0x8001u, // min negative subnormal
      0x807Fu, // max negative subnormal
      0x0080u, // min positive normal BF16
      0x8080u, // min negative normal BF16
      0x7F7Fu, // max positive finite BF16
      0xFF7Fu, // max negative finite BF16
  };

  constexpr int kNumExceptionInputs =
      static_cast<int>(sizeof(kExceptionInputs) / sizeof(kExceptionInputs[0]));
  const int active_values = std::min(size, kNumExceptionInputs);
  for (int i = 0; i < size; ++i)
    buf[i] = static_cast<std::int16_t>(
        kExceptionInputs[static_cast<size_t>(i % active_values)]);
  return active_values;
}

static std::uint16_t float_to_bf16_rne(float value);

static int initialize_linear_bf16_range(std::int16_t *buf, int size,
                                        float min_value, float max_value,
                                        bool exclude_specials_subnormals_zeros) {
  if (size <= 0)
    throw std::runtime_error("Range input size must be positive");

  std::vector<std::uint16_t> values;
  values.reserve(size);
  const double span =
      static_cast<double>(max_value) - static_cast<double>(min_value);
  for (int i = 0; i < size; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(size - 1);
    const float x =
        static_cast<float>(static_cast<double>(min_value) + t * span);
    const std::uint16_t raw = float_to_bf16_rne(x);
    if (exclude_specials_subnormals_zeros &&
        ((raw & 0x7F80u) == 0x7F80u || is_bf16_subnormal(raw) ||
         (raw & 0x7FFFu) == 0))
      continue;
    values.push_back(raw);
  }

  if (values.empty())
    throw std::runtime_error("No BF16 range inputs available after filtering");

  const int active_values = std::min<int>(size, values.size());
  for (int i = 0; i < size; ++i)
    buf[i] = static_cast<std::int16_t>(values[static_cast<size_t>(i % active_values)]);

  return active_values;
}

static int initialize_range16_domain(std::int16_t *buf, int size,
                                     bool exclude_specials_subnormals_zeros) {
  return initialize_linear_bf16_range(buf, size, -65536.0f, 65536.0f,
                                      exclude_specials_subnormals_zeros);
}

static float bf16_to_float(std::uint16_t value) {
  std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

static bool is_bf16_subnormal(std::uint16_t raw) {
  constexpr std::uint16_t kExpMask = 0x7F80u;
  constexpr std::uint16_t kMantMask = 0x007Fu;
  return (raw & kExpMask) == 0 && (raw & kMantMask) != 0;
}

static int initialize_filtered_bf16_range(std::int16_t *buf, int size,
                                          float min_value, float max_value,
                                          bool exclude_subnormals,
                                          bool exclude_specials_subnormals_zeros) {
  if (size <= 0)
    throw std::runtime_error("Range input size must be positive");

  std::vector<std::uint16_t> values;
  values.reserve(size);

  for (int raw_i = 0; raw_i < (1 << 16); ++raw_i) {
    const std::uint16_t raw = static_cast<std::uint16_t>(raw_i);
    if (exclude_specials_subnormals_zeros &&
        (((raw & 0x7F80u) == 0x7F80u) || is_bf16_subnormal(raw) ||
         (raw & 0x7FFFu) == 0))
      continue;
    if (exclude_subnormals && is_bf16_subnormal(raw))
      continue;

    const float x = bf16_to_float(raw);
    if (std::isnan(x) || x < min_value || x > max_value)
      continue;

    values.push_back(raw);
  }

  if (values.empty())
    throw std::runtime_error("No BF16 inputs available after filtering");

  const int active_values = std::min<int>(size, values.size());
  for (int i = 0; i < size; ++i)
    buf[i] = static_cast<std::int16_t>(values[static_cast<size_t>(i % active_values)]);

  return active_values;
}

static int initialize_range32_domain(std::int16_t *buf, int size,
                                     bool exclude_specials_subnormals_zeros) {
  return initialize_filtered_bf16_range(buf, size, -32.0f, 32.0f, true,
                                        exclude_specials_subnormals_zeros);
}

static constexpr std::uint32_t kFp32SignMask = 0x80000000u;
static constexpr std::uint32_t kFp32ExpMask = 0x7F800000u;
static constexpr std::uint32_t kFp32MantMask = 0x007FFFFFu;
static constexpr std::uint16_t kBf16QuietNaN = 0x7FC0u;

static std::uint32_t float_to_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static std::uint16_t canonicalize_bf16_nan(std::uint32_t bits) {
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  std::uint16_t payload = static_cast<std::uint16_t>((bits >> 16) & 0x007Fu);
  payload |= 0x0040u; // force quiet NaN in BF16
  if (payload == 0x0040u && (bits & kFp32MantMask) != 0)
    payload |= 0x0001u; // keep NaNs distinguishable from infinity
  return static_cast<std::uint16_t>(sign | 0x7F80u | payload);
}

static std::uint16_t float_to_bf16_trunc(float value) {
  const std::uint32_t bits = float_to_bits(value);
  const std::uint32_t exp = bits & kFp32ExpMask;
  const std::uint32_t mant = bits & kFp32MantMask;
  if (exp == kFp32ExpMask && mant != 0)
    return canonicalize_bf16_nan(bits);
  return static_cast<std::uint16_t>(bits >> 16);
}

static std::uint16_t float_to_bf16_rne(float value) {
  std::uint32_t bits = float_to_bits(value);
  const std::uint32_t exp = bits & kFp32ExpMask;
  const std::uint32_t mant = bits & kFp32MantMask;

  if (exp == kFp32ExpMask) {
    if (mant != 0)
      return canonicalize_bf16_nan(bits);
    return static_cast<std::uint16_t>(bits >> 16);
  }

  // BF16 conversion should round to nearest-even instead of truncating.
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(bits >> 16);
}

static int32_t bf16_to_ordered(std::uint16_t value) {
  int32_t ordered = static_cast<int32_t>(value);
  if (ordered & 0x8000)
    ordered = 0x8000 - ordered;
  return ordered;
}

static int32_t ulp_diff_bf16(float a, float b) {
  if (std::isnan(a) || std::isnan(b))
    return 0;
  std::uint32_t ai_bits, bi_bits;
  std::memcpy(&ai_bits, &a, sizeof(ai_bits));
  std::memcpy(&bi_bits, &b, sizeof(bi_bits));
  const std::uint16_t ai = static_cast<std::uint16_t>(ai_bits >> 16);
  const std::uint16_t bi = static_cast<std::uint16_t>(bi_bits >> 16);
  return std::abs(bf16_to_ordered(ai) - bf16_to_ordered(bi));
}

static float cpu_ref(float x, op_mode op, impl_mode impl) {
  switch (op) {
  case OP_GT:
    return x > 1.0f ? 1.0f : 0.0f;
  case OP_EQ:
    return x == 1.0f ? 1.0f : 0.0f;
  case OP_ROUND:
    return std::roundf(x);
  case OP_INV:
    return 1.0f / x;
  case OP_LOG2:
    if (impl == IMPL_DEFAULT)
      return x;
    return std::log2f(x);
  case OP_EXP2:
    return std::exp2(x);
  case OP_LN:
    if (impl == IMPL_DEFAULT)
      return x;
    return std::log(x);
  case OP_LOG10:
    if (impl == IMPL_DEFAULT)
      return x;
    return std::log10(x);
  case OP_EXP_E:
    return std::exp(x);
  case OP_EXP10:
    return std::pow(10.0f, x);
  default:
    return std::exp2(x);
  }
}

static const char *op_name(op_mode op) {
  switch (op) {
  case OP_GT:
    return "gt";
  case OP_EQ:
    return "eq";
  case OP_ROUND:
    return "round";
  case OP_INV:
    return "inv";
  case OP_LOG2:
    return "log2";
  case OP_EXP2:
    return "exp2";
  case OP_LN:
    return "ln";
  case OP_LOG10:
    return "log10";
  case OP_EXP_E:
    return "exp_e";
  case OP_EXP10:
    return "exp10";
  default:
    return "exp2";
  }
}

static const char *impl_name(impl_mode impl) {
  switch (impl) {
  case IMPL_DEFAULT:
    return "default";
  case IMPL_DAIE_UNSAFE:
    return "daie_unsafe";
  case IMPL_DAIE:
  default:
    return "daie";
  }
}

static void clear_output(std::int16_t *buf, int size) {
  std::memset(buf, 0, static_cast<size_t>(size) * sizeof(*buf));
}

static void write_error_csv_header(std::ofstream &csv) {
  csv << "impl,op,test,index,input_raw,input,expected_raw,expected,output_raw,"
         "output,ulp,is_error,raw_match,expected_is_finite,expected_is_nan,"
         "expected_is_inf,expected_signbit,got_is_nan,got_is_inf,got_signbit\n";
}

struct verify_summary {
  int errors = 0;
  int finite_samples = 0;
  int special_samples = 0;
  int exact_raw_matches = 0;
  int unexpected_nans = 0;
  bool has_ulps = false;
  double avg_ulp = 0.0;
  int32_t median_ulp = 0;
  int32_t min_ulp = 0;
  int32_t max_ulp = 0;
};

struct expected_result {
  float exact = 0.0f;
  std::uint16_t raw = 0;
  float bf16 = 0.0f;
  bool is_finite = false;
  bool is_nan = false;
  bool is_inf = false;
  bool signbit = false;
};

static expected_result compute_expected(float x, op_mode op, impl_mode impl) {
  expected_result result;
  result.exact = cpu_ref(x, op, impl);
  result.is_finite = std::isfinite(result.exact);
  result.is_nan = std::isnan(result.exact);
  result.is_inf = std::isinf(result.exact);
  result.signbit = std::signbit(result.exact);

  if (result.is_finite) {
    result.raw = float_to_bf16_rne(result.exact);
    result.bf16 = bf16_to_float(result.raw);
    return result;
  }

  if (result.is_inf) {
    result.raw = float_to_bf16_trunc(result.exact);
    result.bf16 = result.exact;
    return result;
  }

  result.raw = 0x7FC0u;
  result.bf16 = std::numeric_limits<float>::quiet_NaN();
  return result;
}

static bool expected_output_is_subnormal(std::uint16_t input_raw,
                                         op_mode op) {
  const float x = bf16_to_float(input_raw);
  const expected_result ref = compute_expected(x, op, IMPL_DAIE);
  return ref.is_finite && is_bf16_subnormal(ref.raw);
}

static int filter_inputs_for_op(const std::vector<std::int16_t> &base_inputs,
                                std::int16_t *buf_in, int in_volume,
                                op_mode op, const args &myargs) {
  if (!myargs.exclude_subnormal_outputs) {
    const int active_inputs = std::min<int>(in_volume, base_inputs.size());
    for (int i = 0; i < in_volume; ++i)
      buf_in[i] = base_inputs[static_cast<size_t>(i % active_inputs)];
    return active_inputs;
  }

  std::vector<std::int16_t> filtered;
  filtered.reserve(base_inputs.size());
  for (std::int16_t value : base_inputs) {
    const std::uint16_t raw = static_cast<std::uint16_t>(value);
    if (!expected_output_is_subnormal(raw, op))
      filtered.push_back(value);
  }

  if (filtered.empty())
    throw std::runtime_error("No inputs remain after excluding subnormal outputs for op " +
                             std::string(op_name(op)));

  const int active_inputs = std::min<int>(in_volume, filtered.size());
  for (int i = 0; i < in_volume; ++i)
    buf_in[i] = filtered[static_cast<size_t>(i % active_inputs)];

  return active_inputs;
}

static verify_summary verify_op(const std::int16_t *buf_in,
                                const std::int16_t *buf_out, int size,
                                const args &myargs, const char *test_name,
                                op_mode op, impl_mode impl,
                                std::ofstream *error_csv) {
  verify_summary summary;
  const int32_t kUlpThreshold =
      (op == OP_EXP2 || op == OP_EXP_E || op == OP_EXP10)
          ? 8
          : ((op == OP_GT || op == OP_EQ) ? 0 : 4);
  constexpr int32_t kPrintThreshold = 2;
  std::vector<int32_t> ulps;
  ulps.reserve(size);
  bool printed_header = false;
  bool printed_exception_failures = false;

  for (int i = 0; i < size; ++i) {
    std::uint16_t input_raw = static_cast<std::uint16_t>(buf_in[i]);
    std::uint16_t output_raw = static_cast<std::uint16_t>(buf_out[i]);
    float x = bf16_to_float(input_raw);
    const expected_result ref = compute_expected(x, op, impl);
    float got = bf16_to_float(output_raw);
    int32_t u = ref.is_finite ? ulp_diff_bf16(ref.bf16, got) : 0;
    const bool got_is_nan = std::isnan(got);
    const bool got_is_inf = std::isinf(got);
    const bool got_signbit = std::signbit(got);
    const bool raw_match = output_raw == ref.raw;
    const bool unexpected_nan = got_is_nan && !ref.is_nan;
    bool is_error = false;

    if (ref.is_finite) {
      ++summary.finite_samples;
      if (raw_match)
        ++summary.exact_raw_matches;
      is_error = u > kUlpThreshold || got_is_nan || got_is_inf;
    } else {
      ++summary.special_samples;
      if (ref.is_nan)
        is_error = !got_is_nan;
      else if (ref.is_inf)
        is_error = !got_is_inf || got_signbit != ref.signbit;

      if (!is_error && raw_match)
        ++summary.exact_raw_matches;
    }

    if (unexpected_nan) {
      ++summary.unexpected_nans;
      is_error = true;
    }

    if (error_csv) {
      *error_csv << impl_name(impl) << "," << op_name(op) << "," << test_name << ","
                 << i << "," << input_raw << "," << x << "," << ref.raw << ","
                 << ref.bf16 << "," << output_raw << "," << got << "," << u
                 << "," << (is_error ? 1 : 0) << "," << (raw_match ? 1 : 0)
                 << "," << (ref.is_finite ? 1 : 0) << ","
                 << (ref.is_nan ? 1 : 0) << "," << (ref.is_inf ? 1 : 0)
                 << "," << (ref.signbit ? 1 : 0) << ","
                 << (got_is_nan ? 1 : 0) << "," << (got_is_inf ? 1 : 0)
                 << "," << (got_signbit ? 1 : 0) << "\n";
    }

    if (is_error)
      ++summary.errors;

    if (is_error && std::string_view(test_name) == "exceptions") {
      if (!printed_exception_failures) {
        printed_exception_failures = true;
        std::cout << "\nFailing exception samples for [" << impl_name(impl)
                  << "][" << op_name(op) << "]:\n";
        std::cout << "index,input_raw,input,expected_raw,expected,output_raw,output,"
                     "expected_is_finite,expected_is_nan,expected_is_inf,ulp\n";
      }
      std::cout << i << "," << input_raw << "," << x << "," << ref.raw << ","
                << ref.bf16 << "," << output_raw << "," << got << ","
                << (ref.is_finite ? 1 : 0) << "," << (ref.is_nan ? 1 : 0)
                << "," << (ref.is_inf ? 1 : 0) << "," << u << "\n";
    }

    if (!ref.is_finite)
      continue;

    ulps.push_back(u);

    if (myargs.verbosity >= 2 && u > kPrintThreshold) {
      if (!printed_header) {
        printed_header = true;
        std::cout << "\nSamples with ULP > 2 for " << op_name(op) << ":\n";
        std::cout << "index,input,expected_out,output,ulp\n";
      }
      std::cout << i << "," << x << "," << ref.bf16 << "," << got << "," << u
                << "\n";
    }
  }

  if (myargs.verbosity >= 2 && !printed_header)
    std::cout << "\nNo samples with ULP > 2 for " << op_name(op) << "\n";

  if (!ulps.empty()) {
    std::sort(ulps.begin(), ulps.end());
    double sum = 0.0;
    for (int32_t u : ulps)
      sum += u;
    summary.has_ulps = true;
    summary.avg_ulp = sum / ulps.size();
    summary.median_ulp = ulps[ulps.size() / 2];
    summary.min_ulp = ulps.front();
    summary.max_ulp = ulps.back();
    std::cout << "ULP(bf16," << op_name(op) << "): avg=" << summary.avg_ulp
              << " median=" << summary.median_ulp
              << " min=" << summary.min_ulp
              << " max=" << summary.max_ulp << "\n";
  }
  std::cout << "Exact raw matches(" << op_name(op) << "): "
            << summary.exact_raw_matches << "/" << size << "\n";
  std::cout << "Unexpected NaNs(" << op_name(op) << "): "
            << summary.unexpected_nans << "\n";
  std::cout << "Finite samples(" << op_name(op) << "): "
            << summary.finite_samples << " special samples: "
            << summary.special_samples << "\n";


  return summary;
}

static void write_csv_header(std::ofstream &csv) {
  csv << "impl,op,test,avg_aie_us,avg_cpu_us,cpu_aie_speedup,"
         "dependent_iterations_per_element,active_chained_tiles,"
         "element_ops_per_s,vector_ops_per_s,errors,finite_samples,"
         "special_samples,exact_raw_matches,unexpected_nans,avg_ulp,median_ulp,min_ulp,"
         "max_ulp\n";
}

static void write_csv_row(std::ofstream &csv, impl_mode impl, op_mode op,
                          const char *test_name, float avg_aie_us,
                          float avg_cpu_us, double cpu_aie_speedup,
                          int dependent_iterations_per_element,
                          int active_chained_tiles, double element_ops_per_s,
                          double vector_ops_per_s,
                          const verify_summary *verify) {
  csv << impl_name(impl) << "," << op_name(op) << "," << test_name << ","
      << avg_aie_us << "," << avg_cpu_us << "," << cpu_aie_speedup << ","
      << dependent_iterations_per_element << "," << active_chained_tiles
      << "," << element_ops_per_s << "," << vector_ops_per_s << ",";

  if (verify) {
    csv << verify->errors << "," << verify->finite_samples << ","
        << verify->special_samples << "," << verify->exact_raw_matches << ","
        << verify->unexpected_nans << ",";
    if (verify->has_ulps) {
      csv << verify->avg_ulp << "," << verify->median_ulp << ","
          << verify->min_ulp << "," << verify->max_ulp;
    } else {
      csv << ",,,";
    }
  } else {
    csv << ",,,,,,";
  }
  csv << "\n";
}

static void fill_mode_buffer(std::int32_t *buf_mode, int in_volume, op_mode op,
                             impl_mode impl, test_kind kind, int chain_iters,
                             int active_chain_tiles = 0) {
  const int num_tiles = in_volume / kTileSize;
  active_chain_tiles = std::min(active_chain_tiles, num_tiles);
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int base = tile * kTileSize;
    const int tile_chain_iters =
        (kind == TEST_CHAINED && tile < active_chain_tiles) ? chain_iters : 0;
    buf_mode[kModeWordsPerTile * tile + 0] = static_cast<std::int32_t>(op);
    buf_mode[kModeWordsPerTile * tile + 1] = static_cast<std::int32_t>(impl);
    buf_mode[kModeWordsPerTile * tile + 2] = static_cast<std::int32_t>(kind);
    // Chained math latency should start from a stable, ordinary BF16 value.
    // 0x3F80 is +1.0; non-chained kernels do not consume this field.
    buf_mode[kModeWordsPerTile * tile + 3] =
        kind == TEST_CHAINED ? 0x3F80 : static_cast<std::int32_t>(base);
    buf_mode[kModeWordsPerTile * tile + 4] = static_cast<std::int32_t>(tile_chain_iters);
  }
}

static float cpu_time_us(const std::int16_t *buf_in, int size, op_mode op,
                         int iters) {
  volatile float sink = 0.0f;
  float total = 0.0f;
  for (int it = 0; it < iters; ++it) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < size; ++i) {
      float x = bf16_to_float(static_cast<std::uint16_t>(buf_in[i]));
      sink += cpu_ref(x, op, IMPL_DAIE);
    }
    auto stop = std::chrono::high_resolution_clock::now();
    total += std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
  }
  (void)sink;
  return total / iters;
}

static float run_kernel_timed(xrt::kernel &kernel, xrt::bo &bo_instr,
                              xrt::bo &bo_mode, xrt::bo &bo_in,
                              xrt::bo &bo_out,
                              xrt::bo &bo_tmp1, xrt::bo &bo_trace,
                              size_t instr_words, const args &myargs,
                              bool sync_output_each_iter) {
  unsigned num_iter =
      static_cast<unsigned>(myargs.n_iterations + myargs.n_warmup_iterations);
  float aie_total = 0.0f;

  bo_mode.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_in.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  for (unsigned iter = 0; iter < num_iter; ++iter) {
    auto start = std::chrono::high_resolution_clock::now();
    unsigned int opcode = 3;
    auto run = kernel(opcode, bo_instr, instr_words, bo_mode, bo_in, bo_out,
                      bo_tmp1, bo_trace);
    run.wait();
    auto stop = std::chrono::high_resolution_clock::now();

    if (sync_output_each_iter)
      bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    if (iter >= static_cast<unsigned>(myargs.n_warmup_iterations))
      aie_total +=
          std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
              .count();
  }

  if (!sync_output_each_iter)
    bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  return aie_total / myargs.n_iterations;
}

static verify_summary run_exhaustive_op(
    xrt::kernel &kernel, xrt::bo &bo_instr, xrt::bo &bo_mode, xrt::bo &bo_in,
    xrt::bo &bo_out, xrt::bo &bo_tmp1, xrt::bo &bo_trace, size_t instr_words,
    std::int16_t *buf_in, std::int16_t *buf_out, std::int32_t *buf_mode,
    int active_inputs, int in_volume, int out_volume, const args &myargs,
    const char *test_name, op_mode op, impl_mode impl, std::ofstream &csv,
    std::ofstream *error_csv) {
  fill_mode_buffer(buf_mode, in_volume, op, impl, TEST_EXHAUSTIVE, 0);
  clear_output(buf_out, out_volume);
  float avg_aie = run_kernel_timed(kernel, bo_instr, bo_mode, bo_in, bo_out,
                                   bo_tmp1, bo_trace, instr_words, myargs,
                                   true);

  verify_summary verify;
  if (myargs.do_verify)
    verify = verify_op(buf_in, buf_out, active_inputs, myargs, test_name, op,
                       impl, error_csv);

  float avg_cpu = cpu_time_us(buf_in, active_inputs, op, myargs.n_iterations);
  const double speedup = (avg_aie > 0.0f) ? (avg_cpu / avg_aie) : 0.0;

  std::cout << "\n[" << impl_name(impl) << "][" << op_name(op)
            << "][" << test_name << "] Avg AIE time (with output sync): " << avg_aie
            << " us\n";
  std::cout << "[" << impl_name(impl) << "][" << op_name(op)
            << "][" << test_name << "] Avg CPU time: " << avg_cpu
            << " us\n";
  if (avg_aie > 0.0f)
    std::cout << "[" << impl_name(impl) << "][" << op_name(op)
              << "][" << test_name << "] CPU/AIE speedup: " << speedup
              << "x\n";

  std::cout << "............................................\n\n";

  write_csv_row(csv, impl, op, test_name, avg_aie, avg_cpu, speedup, 0, 0,
                0.0, 0.0, myargs.do_verify ? &verify : nullptr);

  return verify;
}

static int run_accuracy_suite(xrt::kernel &kernel, xrt::bo &bo_instr,
                              xrt::bo &bo_mode, xrt::bo &bo_in,
                              xrt::bo &bo_out,
                              xrt::bo &bo_tmp1, xrt::bo &bo_trace,
                              size_t instr_words, std::int16_t *buf_in,
                              std::int16_t *buf_out, std::int32_t *buf_mode,
                              int active_inputs, int in_volume, int out_volume,
                              const args &myargs, const char *test_name,
                              std::ofstream &csv, std::ofstream *error_csv) {
  int errors = 0;
  const std::vector<std::int16_t> base_inputs(buf_in, buf_in + active_inputs);

  for (op_mode op : kAccuracyOps) {
    const int op_active_inputs =
        filter_inputs_for_op(base_inputs, buf_in, in_volume, op, myargs);
    if (myargs.exclude_subnormal_outputs)
      std::cout << "[inputs][" << op_name(op) << "] Excluding inputs with "
                   "BF16-subnormal expected outputs; verifying "
                << op_active_inputs << " samples\n";
    for (impl_mode impl : kImpls) {
      const verify_summary verify =
          run_exhaustive_op(kernel, bo_instr, bo_mode, bo_in, bo_out, bo_tmp1,
                            bo_trace, instr_words, buf_in, buf_out, buf_mode,
                            op_active_inputs, in_volume, out_volume, myargs,
                            test_name, op, impl, csv, error_csv);
      errors += verify.errors;
    }
  }

  return errors;
}

static void run_chained_benchmark(xrt::kernel &kernel, xrt::bo &bo_instr,
                                  xrt::bo &bo_mode, xrt::bo &bo_in,
                                  xrt::bo &bo_out,
                                  xrt::bo &bo_tmp1, xrt::bo &bo_trace,
                                  size_t instr_words, std::int16_t *buf_out,
                                  std::int32_t *buf_mode, int in_volume,
                                  int out_volume, const args &myargs,
                                  op_mode op, impl_mode impl,
                                  std::ofstream &csv) {
  fill_mode_buffer(buf_mode, in_volume, op, impl, TEST_CHAINED, myargs.chain_iters,
                   myargs.chain_tiles);
  clear_output(buf_out, out_volume);

  float avg_aie = run_kernel_timed(kernel, bo_instr, bo_mode, bo_in, bo_out,
                                   bo_tmp1, bo_trace, instr_words, myargs,
                                   false);
  const double total_element_ops =
      static_cast<double>(std::min(myargs.chain_tiles, in_volume / kTileSize)) *
      32.0 * myargs.chain_iters;
  const double total_vector_ops =
      static_cast<double>(std::min(myargs.chain_tiles, in_volume / kTileSize)) *
      myargs.chain_iters;

  std::cout << "\n[" << impl_name(impl) << "][" << op_name(op)
            << "][chained] Avg AIE time (device-resident): " << avg_aie
            << " us\n";
  std::cout << "[" << impl_name(impl) << "][" << op_name(op)
            << "][chained] Dependent iterations per element: "
            << myargs.chain_iters << "\n";
  std::cout << "[" << impl_name(impl) << "][" << op_name(op)
            << "][chained] Active chained tiles: " << myargs.chain_tiles
            << "\n";
  if (avg_aie > 0.0f) {
    const double seconds = avg_aie * 1e-6;
    const double element_ops_per_s = total_element_ops / seconds;
    const double vector_ops_per_s = total_vector_ops / seconds;
    std::cout << "[" << impl_name(impl) << "][" << op_name(op)
              << "][chained] Element ops/s: " << element_ops_per_s
              << "\n";
    std::cout << "[" << impl_name(impl) << "][" << op_name(op)
              << "][chained] Vector ops/s: " << vector_ops_per_s
              << "\n";
    write_csv_row(csv, impl, op, "chained", avg_aie, 0.0f, 0.0,
                  myargs.chain_iters, myargs.chain_tiles, element_ops_per_s,
                  vector_ops_per_s, nullptr);
  } else {
    write_csv_row(csv, impl, op, "chained", avg_aie, 0.0f, 0.0,
                  myargs.chain_iters, myargs.chain_tiles, 0.0, 0.0, nullptr);
  }
}

int main(int argc, const char *argv[]) {
  static_assert(IN1_SIZE % sizeof(std::int16_t) == 0, "IN1_SIZE must be multiple of int16");
  static_assert(OUT_SIZE % sizeof(std::int16_t) == 0, "OUT_SIZE must be multiple of int16");

  constexpr int IN_VOLUME = IN1_SIZE / sizeof(std::int16_t);
  constexpr int NUM_TILES = IN_VOLUME / kTileSize;
  static_assert(IN_VOLUME % kTileSize == 0, "IN_VOLUME must be divisible by tile size");
  static_assert(IN2_SIZE == NUM_TILES * kModeWordsPerTile * sizeof(std::int32_t),
                "IN2_SIZE must hold five int32 values per tile");
  constexpr int OUT_VOLUME = OUT_SIZE / sizeof(std::int16_t);

  args myargs = parse_args(argc, argv);
  std::ofstream csv(myargs.csv);
  if (!csv) {
    std::cerr << "ERROR: failed to open CSV output '" << myargs.csv << "'\n";
    return 1;
  }
  write_csv_header(csv);
  std::ofstream error_csv;
  if (myargs.do_verify) {
    error_csv.open(myargs.error_csv);
    if (!error_csv) {
      std::cerr << "ERROR: failed to open error CSV output '" << myargs.error_csv
                << "'\n";
      return 1;
    }
    write_error_csv_header(error_csv);
  }

  std::vector<uint32_t> instr_v = utils::load_instr_binary(myargs.instr);

  xrt::device device;
  xrt::kernel kernel;
  utils::init_xrt_load_kernel(device, kernel, myargs.verbosity, myargs.xclbin, myargs.kernel);

  auto bo_instr = xrt::bo(device, instr_v.size() * sizeof(int), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  auto bo_mode = xrt::bo(device, IN2_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_in = xrt::bo(device, IN1_SIZE, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
  auto bo_out = xrt::bo(device, OUT_VOLUME * sizeof(std::int16_t), XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
  auto bo_tmp1 = xrt::bo(device, 1, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
  int tmp_trace_size = (myargs.trace_size > 0) ? myargs.trace_size : 1;
  auto bo_trace = xrt::bo(device, tmp_trace_size, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(7));

  void *buf_instr = bo_instr.map<void *>();
  std::memcpy(buf_instr, instr_v.data(), instr_v.size() * sizeof(int));

  auto *buf_mode = bo_mode.map<std::int32_t *>();
  auto *buf_in = bo_in.map<std::int16_t *>();
  auto *buf_out = bo_out.map<std::int16_t *>();
  if (!buf_in || !buf_mode || !buf_out) {
    std::cerr << "ERROR: failed to map buffers\n";
    return 1;
  }

  bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  int errors = 0;
  int active_inputs = 0;
  if (myargs.run_exhaustive) {
    active_inputs =
        initialize_full_bf16_domain(buf_in, IN_VOLUME, myargs.exclude_exp_128,
                                    myargs.normal_inputs,
                                    myargs.exclude_specials_subnormals_zeros);
    const char *test_name =
        myargs.exclude_subnormal_outputs
            ? (myargs.normal_inputs ? "normal-nosubout" : "nosubout")
            : (myargs.normal_inputs ? "normal" : "exhaustive");
    if (myargs.normal_inputs)
      std::cout << "[inputs] Keeping only finite normal BF16 values "
                   "(excluding exponent field 0 and all-ones exponent field); verifying "
                << active_inputs << " unique normal samples\n";
    if (myargs.exclude_exp_128)
      std::cout << "[inputs] Excluding BF16 values with all-ones exponent field; verifying "
                << active_inputs << " unique non-special samples\n";
    if (myargs.exclude_specials_subnormals_zeros)
      std::cout << "[inputs] Excluding NaNs, infinities, signed zeros, and "
                   "BF16 subnormals; verifying "
                << active_inputs << " unique filtered samples\n";
    if (myargs.exclude_subnormal_outputs)
      std::cout << "[inputs] Per-op filtering will also exclude inputs whose "
                   "BF16-rounded CPU reference output is subnormal\n";
    errors += run_accuracy_suite(
        kernel, bo_instr, bo_mode, bo_in, bo_out, bo_tmp1, bo_trace,
        instr_v.size(), buf_in, buf_out, buf_mode, active_inputs, IN_VOLUME,
        OUT_VOLUME, myargs, test_name,
        csv, myargs.do_verify ? &error_csv : nullptr);
  }

  if (myargs.run_exceptions) {
    active_inputs = initialize_exception_bf16_domain(buf_in, IN_VOLUME);
    std::cout << "[inputs] Verifying " << active_inputs
              << " BF16 exception-focused samples"
              << " (+/-0, +/-inf, qNaN, sNaN, subnormals, finite extremes)\n";
    errors += run_accuracy_suite(
        kernel, bo_instr, bo_mode, bo_in, bo_out, bo_tmp1, bo_trace,
        instr_v.size(), buf_in, buf_out, buf_mode, active_inputs, IN_VOLUME,
        OUT_VOLUME, myargs, "exceptions",
        csv, myargs.do_verify ? &error_csv : nullptr);
  }

  if (myargs.run_range16) {
    active_inputs = initialize_range16_domain(
        buf_in, IN_VOLUME, myargs.exclude_specials_subnormals_zeros);
    std::cout << "[inputs] Verifying " << active_inputs
              << " BF16-quantized samples across [-2^16, 2^16]\n";
    errors += run_accuracy_suite(
        kernel, bo_instr, bo_mode, bo_in, bo_out, bo_tmp1, bo_trace,
        instr_v.size(), buf_in, buf_out, buf_mode, active_inputs, IN_VOLUME,
        OUT_VOLUME, myargs, "range16",
        csv, myargs.do_verify ? &error_csv : nullptr);
  }

  if (myargs.run_range32) {
    active_inputs = initialize_range32_domain(
        buf_in, IN_VOLUME, myargs.exclude_specials_subnormals_zeros);
    std::cout << "[inputs] Verifying " << active_inputs
              << " BF16-quantized normalized samples across [-32, 32]"
              << " (subnormals excluded)\n";
    std::cout << "[inputs] This keeps exp2/exp_e/exp10 mostly within finite "
                 "BF16 range; log/log10/log2/inv may still have legitimate "
                 "specials near invalid inputs\n";
    errors += run_accuracy_suite(
        kernel, bo_instr, bo_mode, bo_in, bo_out, bo_tmp1, bo_trace,
        instr_v.size(), buf_in, buf_out, buf_mode, active_inputs, IN_VOLUME,
        OUT_VOLUME, myargs, "range32",
        csv, myargs.do_verify ? &error_csv : nullptr);
  }

  if (myargs.run_chained) {
    if (myargs.do_verify)
      std::cout << "\n[chained] Verification is only applied to exhaustive mode\n";
    for (impl_mode impl : kImpls) {
      for (op_mode op : kAccuracyOps) {
        run_chained_benchmark(kernel, bo_instr, bo_mode, bo_in, bo_out,
                              bo_tmp1, bo_trace, instr_v.size(), buf_out,
                              buf_mode, IN_VOLUME, OUT_VOLUME, myargs, op,
                              impl, csv);
      }
    }
  }

  if (errors == 0) {
    std::cout << "\nPASS!\n";
    return 0;
  }

  std::cout << "\nError count: " << errors << "\nFailed.\n";
  return 1;
}
