#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "experimental/xrt_kernel.h"
#include "experimental/xrt_uuid.h"

namespace {

constexpr unsigned int kDefaultDeviceId = 0;
constexpr uint64_t kFp32SweepEnd = 0x100000000ull;

enum class FunctionId {
    inv,
    log2,
    exp2,
    log,
    log10,
    exp,
    exp10,
};

enum class ValueClass {
    neg_inf,
    neg_finite,
    neg_zero,
    pos_zero,
    pos_finite,
    pos_inf,
    nan,
};

struct Stats {
    uint64_t total = 0;
    uint64_t finite_pairs = 0;
    uint64_t exact_bit_matches = 0;
    uint64_t exact_value_matches = 0;
    uint64_t class_mismatches = 0;
    uint64_t finite_unequal = 0;
    uint64_t nan_payload_mismatches = 0;
    uint64_t zero_sign_mismatches = 0;
    uint64_t inf_sign_mismatches = 0;
    uint64_t finite_sign_mismatches = 0;
    unsigned __int128 ulp_sum = 0;
    unsigned __int128 bf16_ulp_sum = 0;
    uint32_t max_ulp = 0;
    uint32_t max_bf16_ulp = 0;
    uint32_t worst_input_bits = 0;
    uint32_t worst_candidate_bits = 0;
    uint32_t worst_reference_bits = 0;
};

struct ChunkStats {
    Stats all;
    Stats non_subnormal;
};

struct Options {
    std::string xclbin = "overlay_hw.xclbin";
    std::string csv = "accuracy_hardware_results.csv";
    FunctionId function = FunctionId::inv;
    std::string function_name = "inv";
    std::string implementation = "unknown";
    std::string library = "unknown";
    std::string variant = "hardware";
    uint64_t start = 0;
    uint64_t total = 1048576;
    uint64_t count = 1048576;
    unsigned int device_id = kDefaultDeviceId;
    bool overwrite = false;
};

uint64_t parse_u64(const std::string& text) {
    char* end = nullptr;
    errno = 0;
    unsigned long long value = std::strtoull(text.c_str(), &end, 0);
    if (errno || end == text.c_str() || *end != '\0') {
        throw std::runtime_error("bad integer: " + text);
    }
    return static_cast<uint64_t>(value);
}

uint32_t float_to_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_to_float(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

int32_t bits_to_i32(uint32_t bits) {
    int32_t value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t i32_to_bits(int32_t value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

uint32_t float_to_ordered_uint(float value) {
    uint32_t bits = float_to_bits(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

uint32_t ulp_diff(float a, float b) {
    uint32_t oa = float_to_ordered_uint(a);
    uint32_t ob = float_to_ordered_uint(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

uint32_t round_fp32_to_bf16_bits(uint32_t bits) {
    uint32_t exp = bits & 0x7f800000u;
    if (exp == 0x7f800000u) {
        uint32_t mant = bits & 0x007fffffu;
        if (mant != 0) {
            return (bits & 0xffff0000u) | 0x00400000u;
        }
        return bits & 0xffff0000u;
    }
    uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return (bits + rounding_bias) & 0xffff0000u;
}

uint32_t bf16_ulp_diff(float a, float b) {
    uint32_t ab = round_fp32_to_bf16_bits(float_to_bits(a)) >> 16;
    uint32_t bb = round_fp32_to_bf16_bits(float_to_bits(b)) >> 16;
    uint32_t oa = (ab & 0x8000u) ? (~ab & 0xffffu) : (ab ^ 0x8000u);
    uint32_t ob = (bb & 0x8000u) ? (~bb & 0xffffu) : (bb ^ 0x8000u);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

ValueClass classify(float value) {
    if (std::isnan(value)) return ValueClass::nan;
    if (std::isinf(value)) return value < 0 ? ValueClass::neg_inf : ValueClass::pos_inf;
    if (value == 0.0f) {
        return (float_to_bits(value) & 0x80000000u) ? ValueClass::neg_zero : ValueClass::pos_zero;
    }
    return value < 0.0f ? ValueClass::neg_finite : ValueClass::pos_finite;
}

bool is_subnormal_fp32_bits(uint32_t bits) {
    return (bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0;
}

float reference_value(FunctionId function, float x) {
    switch (function) {
    case FunctionId::inv:
        return 1.0f / x;
    case FunctionId::log2:
        return std::log2(x);
    case FunctionId::exp2:
        return std::exp2(x);
    case FunctionId::log:
        return std::log(x);
    case FunctionId::log10:
        return std::log10(x);
    case FunctionId::exp:
        return std::exp(x);
    case FunctionId::exp10:
        return std::pow(10.0f, x);
    }
    return std::numeric_limits<float>::quiet_NaN();
}

void update_stats(Stats& stats, FunctionId function, uint32_t input_bits, uint32_t candidate_bits) {
    float cand = bits_to_float(candidate_bits);
    float ref = reference_value(function, bits_to_float(input_bits));
    uint32_t reference_bits = float_to_bits(ref);

    stats.total++;
    if (candidate_bits == reference_bits) stats.exact_bit_matches++;
    if (cand == ref) stats.exact_value_matches++;

    ValueClass cc = classify(cand);
    ValueClass rc = classify(ref);
    if (cc != rc) {
        stats.class_mismatches++;
        if ((cc == ValueClass::neg_zero && rc == ValueClass::pos_zero) ||
            (cc == ValueClass::pos_zero && rc == ValueClass::neg_zero)) {
            stats.zero_sign_mismatches++;
        } else if ((cc == ValueClass::neg_inf && rc == ValueClass::pos_inf) ||
                   (cc == ValueClass::pos_inf && rc == ValueClass::neg_inf)) {
            stats.inf_sign_mismatches++;
        }
        return;
    }

    if (cc == ValueClass::nan) {
        if (candidate_bits != reference_bits) stats.nan_payload_mismatches++;
        return;
    }
    if (cc == ValueClass::neg_inf || cc == ValueClass::pos_inf ||
        cc == ValueClass::neg_zero || cc == ValueClass::pos_zero) {
        return;
    }

    stats.finite_pairs++;
    if ((candidate_bits & 0x80000000u) != (reference_bits & 0x80000000u)) {
        stats.finite_sign_mismatches++;
    }
    if (cand != ref) stats.finite_unequal++;

    uint32_t ulp = ulp_diff(cand, ref);
    stats.ulp_sum += ulp;
    if (ulp > stats.max_ulp) {
        stats.max_ulp = ulp;
        stats.worst_input_bits = input_bits;
        stats.worst_candidate_bits = candidate_bits;
        stats.worst_reference_bits = reference_bits;
    }

    uint32_t bf16_ulp = bf16_ulp_diff(cand, ref);
    stats.bf16_ulp_sum += bf16_ulp;
    if (bf16_ulp > stats.max_bf16_ulp) {
        stats.max_bf16_ulp = bf16_ulp;
    }
}

std::string hex32(uint32_t value) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setfill('0') << std::setw(8) << value;
    return os.str();
}

double mean_ulp(const Stats& stats) {
    return stats.finite_pairs ? static_cast<double>(stats.ulp_sum) / stats.finite_pairs : 0.0;
}

double mean_bf16_ulp(const Stats& stats) {
    return stats.finite_pairs ? static_cast<double>(stats.bf16_ulp_sum) / stats.finite_pairs : 0.0;
}

void mkdir_p_for_file(const std::string& path) {
    std::string::size_type pos = 0;
    while (true) {
        pos = path.find('/', pos + 1);
        if (pos == std::string::npos) break;
        std::string dir = path.substr(0, pos);
        if (!dir.empty()) {
            mkdir(dir.c_str(), 0775);
        }
    }
}

bool file_exists_and_nonempty(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && st.st_size > 0;
}

void append_stats_columns(std::ostream& os, const Stats& stats) {
    os << ',' << stats.total
       << ',' << stats.finite_pairs
       << ',' << stats.exact_bit_matches
       << ',' << stats.exact_value_matches
       << ',' << stats.class_mismatches
       << ',' << stats.finite_unequal
       << ',' << stats.finite_sign_mismatches
       << ',' << stats.nan_payload_mismatches
       << ',' << stats.zero_sign_mismatches
       << ',' << stats.inf_sign_mismatches
       << ',' << std::fixed << std::setprecision(6) << mean_ulp(stats)
       << ',' << stats.max_ulp
       << ',' << std::fixed << std::setprecision(6) << mean_bf16_ulp(stats)
       << ',' << stats.max_bf16_ulp
       << ',' << hex32(stats.worst_input_bits)
       << ',' << hex32(stats.worst_candidate_bits)
       << ',' << hex32(stats.worst_reference_bits);
}

void append_csv_row(const Options& options,
                    uint64_t chunk_start,
                    uint64_t chunk_count,
                    double load_seconds,
                    double run_seconds,
                    double check_seconds,
                    const ChunkStats& stats) {
    mkdir_p_for_file(options.csv);
    bool need_header = !file_exists_and_nonempty(options.csv);
    std::ofstream out(options.csv, std::ios::app);
    if (!out) {
        throw std::runtime_error("cannot open CSV: " + options.csv);
    }
    if (need_header) {
        out << "machine,mode,function,implementation,library,variant,xclbin,start_bits,count,"
            << "load_seconds,run_seconds,check_seconds,"
            << "total_values,finite_pairs,exact_bit_matches,exact_value_matches,class_mismatches,"
            << "finite_unequal,finite_sign_mismatches,nan_payload_mismatches,zero_sign_mismatches,"
            << "inf_sign_mismatches,mean_ulp_finite,max_ulp,mean_bf16_ulp_finite,max_bf16_ulp,"
            << "worst_input_bits,worst_candidate_bits,worst_reference_bits,subnormal_input_values,"
            << "non_subnormal_total_values,non_subnormal_finite_pairs,non_subnormal_exact_bit_matches,"
            << "non_subnormal_exact_value_matches,non_subnormal_class_mismatches,"
            << "non_subnormal_finite_unequal,non_subnormal_finite_sign_mismatches,"
            << "non_subnormal_nan_payload_mismatches,non_subnormal_zero_sign_mismatches,"
            << "non_subnormal_inf_sign_mismatches,non_subnormal_mean_ulp_finite,"
            << "non_subnormal_max_ulp,non_subnormal_mean_bf16_ulp_finite,"
            << "non_subnormal_max_bf16_ulp,non_subnormal_worst_input_bits,"
            << "non_subnormal_worst_candidate_bits,non_subnormal_worst_reference_bits\n";
    }

    const char* host = std::getenv("HOSTNAME");
    out << (host ? host : "unknown")
        << ",xrt-hw"
        << ',' << options.function_name
        << ',' << options.implementation
        << ',' << options.library
        << ',' << options.variant
        << ',' << options.xclbin
        << ',' << hex32(static_cast<uint32_t>(chunk_start))
        << ',' << chunk_count
        << ',' << std::fixed << std::setprecision(6) << load_seconds
        << ',' << std::fixed << std::setprecision(6) << run_seconds
        << ',' << std::fixed << std::setprecision(6) << check_seconds;
    append_stats_columns(out, stats.all);
    out << ',' << (stats.all.total - stats.non_subnormal.total);
    append_stats_columns(out, stats.non_subnormal);
    out << '\n';
}

FunctionId parse_function(const std::string& name) {
    if (name == "inv") return FunctionId::inv;
    if (name == "log2") return FunctionId::log2;
    if (name == "exp2") return FunctionId::exp2;
    if (name == "log") return FunctionId::log;
    if (name == "log10") return FunctionId::log10;
    if (name == "exp") return FunctionId::exp;
    if (name == "exp10") return FunctionId::exp10;
    throw std::runtime_error(
        "--function must be one of inv, log2, log10, log, exp2, exp, exp10");
}

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0
        << " --function <inv|log2|log|log10|exp2|exp|exp10> [options]\n"
        << "Options:\n"
        << "  --xclbin PATH          xclbin path, default overlay_hw.xclbin\n"
        << "  --csv PATH             output CSV, default accuracy_hardware_results.csv\n"
        << "  --start N              first FP32 bit pattern, default 0\n"
        << "  --total N              total bit patterns to test, default 1048576\n"
        << "  --count N              values per hardware run; must match AIE build count\n"
        << "  --device N             XRT device index; default DEVICE_ID or 0\n"
        << "  --implementation NAME  label for CSV\n"
        << "  --library NAME         label for CSV\n"
        << "  --variant NAME         label for CSV\n"
        << "  --overwrite            replace CSV before writing\n";
}

Options parse_args(int argc, char** argv) {
    Options options;
    if (const char* device = std::getenv("DEVICE_ID")) {
        const uint64_t value = parse_u64(device);
        if (value > std::numeric_limits<unsigned int>::max()) {
            throw std::runtime_error("DEVICE_ID is outside the unsigned-int range");
        }
        options.device_id = static_cast<unsigned int>(value);
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](const std::string& opt) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(opt + " requires a value");
            return argv[++i];
        };

        if (arg == "--xclbin") {
            options.xclbin = require_value(arg);
        } else if (arg == "--csv") {
            options.csv = require_value(arg);
        } else if (arg == "--function") {
            options.function_name = require_value(arg);
            options.function = parse_function(options.function_name);
        } else if (arg == "--start") {
            options.start = parse_u64(require_value(arg));
        } else if (arg == "--total") {
            options.total = parse_u64(require_value(arg));
        } else if (arg == "--count") {
            options.count = parse_u64(require_value(arg));
        } else if (arg == "--device") {
            const uint64_t value = parse_u64(require_value(arg));
            if (value > std::numeric_limits<unsigned int>::max()) {
                throw std::runtime_error("--device is outside the unsigned-int range");
            }
            options.device_id = static_cast<unsigned int>(value);
        } else if (arg == "--implementation") {
            options.implementation = require_value(arg);
        } else if (arg == "--library") {
            options.library = require_value(arg);
        } else if (arg == "--variant") {
            options.variant = require_value(arg);
        } else if (arg == "--overwrite") {
            options.overwrite = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    if (options.start >= kFp32SweepEnd) {
        throw std::runtime_error("--start must be below 0x100000000");
    }
    if (options.total == 0 || options.start + options.total > kFp32SweepEnd) {
        throw std::runtime_error("--total must keep the range inside FP32 bit-pattern space");
    }
    if (options.count == 0 || options.count > std::numeric_limits<unsigned int>::max()) {
        throw std::runtime_error("--count must be in 1..0xffffffff");
    }
    if (options.total % options.count != 0) {
        throw std::runtime_error("--total must be an exact multiple of --count for this fixed-count AIE graph");
    }
    if (options.implementation == "unknown") {
        options.implementation = options.function_name;
    }
    return options;
}

ChunkStats run_chunk(const Options& options, uint64_t chunk_start, uint64_t chunk_count,
                     double& load_seconds, double& run_seconds, double& check_seconds) {
    size_t count = static_cast<size_t>(chunk_count);
    size_t bytes = count * sizeof(int32_t);

    auto t0 = std::chrono::steady_clock::now();
    xrt::device device(options.device_id);
    xrt::uuid uuid = device.load_xclbin(options.xclbin);
    xrt::kernel input_kernel(device, uuid, "input_to_aie");
    xrt::kernel sink_kernel(device, uuid, "sink_from_aie");
    auto t1 = std::chrono::steady_clock::now();

    xrtMemoryGroup input_bank = input_kernel.group_id(0);
    xrtMemoryGroup output_bank = sink_kernel.group_id(1);
    xrt::bo input_bo(device, bytes, xrt::bo::flags::normal, input_bank);
    xrt::bo output_bo(device, bytes, xrt::bo::flags::normal, output_bank);

    auto* input = input_bo.map<int32_t*>();
    for (size_t i = 0; i < count; ++i) {
        input[i] = bits_to_i32(static_cast<uint32_t>(chunk_start + i));
    }
    input_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    xrt::run sink_run(sink_kernel);
    xrt::run input_run(input_kernel);
    sink_run.set_arg(1, output_bo);
    sink_run.set_arg(2, static_cast<unsigned int>(chunk_count));
    input_run.set_arg(0, input_bo);
    input_run.set_arg(2, static_cast<unsigned int>(chunk_count));

    auto t2 = std::chrono::steady_clock::now();
    sink_run.start();
    input_run.start();
    input_run.wait();
    sink_run.wait();
    output_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    auto t3 = std::chrono::steady_clock::now();

    auto* output = output_bo.map<int32_t*>();
    ChunkStats stats;
    for (size_t i = 0; i < count; ++i) {
        uint32_t input_bits = static_cast<uint32_t>(chunk_start + i);
        uint32_t candidate_bits = i32_to_bits(output[i]);
        update_stats(stats.all, options.function, input_bits, candidate_bits);
        if (!is_subnormal_fp32_bits(input_bits)) {
            update_stats(stats.non_subnormal, options.function, input_bits, candidate_bits);
        }
    }
    auto t4 = std::chrono::steady_clock::now();

    load_seconds = std::chrono::duration<double>(t1 - t0).count();
    run_seconds = std::chrono::duration<double>(t3 - t2).count();
    check_seconds = std::chrono::duration<double>(t4 - t3).count();
    return stats;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options = parse_args(argc, argv);
        if (options.overwrite) {
            std::remove(options.csv.c_str());
        }

        uint64_t done = 0;
        while (done < options.total) {
            uint64_t chunk_start = options.start + done;
            std::cout << "[hw] " << options.function_name
                      << " device=" << options.device_id
                      << " start=" << hex32(static_cast<uint32_t>(chunk_start))
                      << " count=" << options.count << std::endl;

            double load_seconds = 0.0;
            double run_seconds = 0.0;
            double check_seconds = 0.0;
            ChunkStats stats = run_chunk(options, chunk_start, options.count,
                                         load_seconds, run_seconds, check_seconds);
            append_csv_row(options, chunk_start, options.count,
                           load_seconds, run_seconds, check_seconds, stats);

            std::cout << "[chunk] max_ulp=" << stats.all.max_ulp
                      << " mean_ulp=" << std::fixed << std::setprecision(6) << mean_ulp(stats.all)
                      << " non_subnormal_max_ulp=" << stats.non_subnormal.max_ulp
                      << " non_subnormal_mean_ulp=" << std::fixed << std::setprecision(6)
                      << mean_ulp(stats.non_subnormal)
                      << " run_seconds=" << std::fixed << std::setprecision(6) << run_seconds
                      << std::endl;

            done += options.count;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << std::endl;
        print_usage(argv[0]);
        return 1;
    }
}
