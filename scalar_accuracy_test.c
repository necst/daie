#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "DAIE.h"

#if defined(DAIE_ENABLE_SLEEF)
#include <sleef.h>
#endif

#define VECTOR_SIZE DAIE_VECTOR_SIZE
#define DEFAULT_PROGRESS_INTERVAL (1u << 26)
#define MAX_IMPLEMENTATIONS 4
#define FUNC_COUNT 3

typedef __m512 (*vec_impl_t)(__m512);
typedef float (*scalar_impl_t)(float);

typedef enum {
    FUNC_INV = 0,
    FUNC_EXP2 = 1,
    FUNC_LOG2 = 2,
} function_id_t;

typedef enum {
    VARIANT_SAFE = 0,
    VARIANT_UNSAFE = 1,
    VARIANT_BOTH = 2,
} impl_variant_t;

typedef enum {
    CLASS_NEG_INF = 0,
    CLASS_NEG_FINITE = 1,
    CLASS_NEG_ZERO = 2,
    CLASS_POS_ZERO = 3,
    CLASS_POS_FINITE = 4,
    CLASS_POS_INF = 5,
    CLASS_NAN = 6,
} value_class_t;

typedef struct {
    const char *name;
    vec_impl_t impl;
} implementation_t;

typedef struct {
    uint64_t total;
    uint64_t finite_pairs;
    uint64_t exact_bit_matches;
    uint64_t exact_value_matches;
    uint64_t class_mismatches;
    uint64_t nan_payload_mismatches;
    uint64_t zero_sign_mismatches;
    uint64_t inf_sign_mismatches;
    uint64_t finite_sign_mismatches;
    uint64_t finite_nonzero_mismatches;
    uint64_t ulp_sum;
    uint64_t bf16_ulp_sum;
    uint32_t max_ulp;
    uint32_t max_bf16_ulp;
    uint32_t worst_input_bits;
    uint32_t worst_result_bits;
    uint32_t worst_reference_bits;
    uint32_t worst_bf16_input_bits;
    uint32_t worst_bf16_result_bits;
    uint32_t worst_bf16_reference_bits;
} stats_t;

typedef struct {
    stats_t stats;
    uint64_t vectors;
    double elapsed_s;
    uint32_t checksum;
} result_t;

static inline float bits_to_float(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline uint32_t float_to_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static inline uint32_t float_to_ordered_uint(float value) {
    uint32_t bits = float_to_bits(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static inline uint32_t ulp_diff(float a, float b) {
    uint32_t oa = float_to_ordered_uint(a);
    uint32_t ob = float_to_ordered_uint(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

static inline uint32_t bf16_ulp_diff(float a, float b) {
    uint32_t oa = float_to_ordered_uint(a) >> 16;
    uint32_t ob = float_to_ordered_uint(b) >> 16;
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

static inline value_class_t classify_float(float value) {
    uint32_t bits = float_to_bits(value);
    uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return CLASS_NAN;
    if (abs_bits == 0x7f800000u) return (bits >> 31) ? CLASS_NEG_INF : CLASS_POS_INF;
    if (abs_bits == 0) return (bits >> 31) ? CLASS_NEG_ZERO : CLASS_POS_ZERO;
    return (bits >> 31) ? CLASS_NEG_FINITE : CLASS_POS_FINITE;
}

static inline int is_zero_class(value_class_t cls) {
    return cls == CLASS_NEG_ZERO || cls == CLASS_POS_ZERO;
}

static inline int is_inf_class(value_class_t cls) {
    return cls == CLASS_NEG_INF || cls == CLASS_POS_INF;
}

static inline int is_finite_class(value_class_t cls) {
    return cls == CLASS_NEG_FINITE || cls == CLASS_NEG_ZERO ||
           cls == CLASS_POS_ZERO || cls == CLASS_POS_FINITE;
}

static inline const char *class_name(value_class_t cls) {
    switch (cls) {
    case CLASS_NEG_INF: return "-inf";
    case CLASS_NEG_FINITE: return "neg finite";
    case CLASS_NEG_ZERO: return "-0";
    case CLASS_POS_ZERO: return "+0";
    case CLASS_POS_FINITE: return "pos finite";
    case CLASS_POS_INF: return "+inf";
    case CLASS_NAN: return "nan";
    }
    return "unknown";
}

static __m512 daie_inv_safe(__m512 x) { return inv_avx512(x); }
static __m512 daie_inv_unsafe(__m512 x) { return inv_avx512_unsafe(x); }
#if DAIE_VECTOR_SIZE == 16u
static __m512 avx512_inv(__m512 x) {
    return _mm512_div_ps(_mm512_set1_ps(1.0f), x);
}
#endif
static __m512 daie_exp2_safe(__m512 x) { return exp2_avx512(x); }
static __m512 daie_exp2_unsafe(__m512 x) { return exp2_avx512_unsafe(x); }
static __m512 daie_log2_safe(__m512 x) { return log2_avx512(x); }
static __m512 daie_log2_unsafe(__m512 x) { return log2_avx512_unsafe(x); }

#if defined(DAIE_ENABLE_SLEEF)
static __m512 sleef_exp2_u35(__m512 x) {
#if DAIE_VECTOR_SIZE == 16u
    return Sleef_exp2f16_u35avx512f(x);
#else
    return Sleef_exp2f4_u35advsimd(x);
#endif
}

static __m512 sleef_exp2_u10(__m512 x) {
#if DAIE_VECTOR_SIZE == 16u
    return Sleef_exp2f16_u10avx512f(x);
#else
    return Sleef_exp2f4_u10advsimd(x);
#endif
}

static __m512 sleef_log2_u35(__m512 x) {
#if DAIE_VECTOR_SIZE == 16u
    return Sleef_log2f16_u35avx512f(x);
#else
    return Sleef_log2f4_u35advsimd(x);
#endif
}

static __m512 sleef_log2_u10(__m512 x) {
#if DAIE_VECTOR_SIZE == 16u
    return Sleef_log2f16_u10avx512f(x);
#else
    return Sleef_log2f4_u10advsimd(x);
#endif
}
#endif

static float scalar_inv(float x) { return 1.0f / x; }
static float scalar_exp2(float x) { return exp2f(x); }
static float scalar_log2(float x) { return log2f(x); }

static const char *function_name(function_id_t id) {
    switch (id) {
    case FUNC_INV: return "inv";
    case FUNC_EXP2: return "exp2";
    case FUNC_LOG2: return "log2";
    }
    return "unknown";
}

static const char *reference_name(function_id_t id) {
    switch (id) {
    case FUNC_INV: return "math.h scalar 1.0f / x";
    case FUNC_EXP2: return "math.h scalar exp2f";
    case FUNC_LOG2: return "math.h scalar log2f";
    }
    return "unknown";
}

static scalar_impl_t scalar_impl(function_id_t id) {
    switch (id) {
    case FUNC_INV: return scalar_inv;
    case FUNC_EXP2: return scalar_exp2;
    case FUNC_LOG2: return scalar_log2;
    }
    return NULL;
}

static int add_implementations(function_id_t id,
                               impl_variant_t requested,
                               implementation_t *implementations) {
    int count = 0;
    if (requested == VARIANT_SAFE || requested == VARIANT_BOTH) {
        switch (id) {
        case FUNC_INV:
            implementations[count++] = (implementation_t){"DAIE inv_avx512", daie_inv_safe};
            break;
        case FUNC_EXP2:
            implementations[count++] = (implementation_t){"DAIE exp2_avx512", daie_exp2_safe};
            break;
        case FUNC_LOG2:
            implementations[count++] = (implementation_t){"DAIE log2_avx512", daie_log2_safe};
            break;
        }
    }
    if (requested == VARIANT_UNSAFE || requested == VARIANT_BOTH) {
        switch (id) {
        case FUNC_INV:
            implementations[count++] =
                (implementation_t){"DAIE inv_avx512_unsafe", daie_inv_unsafe};
            break;
        case FUNC_EXP2:
            implementations[count++] =
                (implementation_t){"DAIE exp2_avx512_unsafe", daie_exp2_unsafe};
            break;
        case FUNC_LOG2:
            implementations[count++] =
                (implementation_t){"DAIE log2_avx512_unsafe", daie_log2_unsafe};
            break;
        }
    }
#if DAIE_VECTOR_SIZE == 16u
    if (id == FUNC_INV) {
        implementations[count++] =
            (implementation_t){"_mm512_div_ps(1.0f, x)", avx512_inv};
    }
#endif
#if defined(DAIE_ENABLE_SLEEF)
    if (id == FUNC_EXP2) {
#if DAIE_VECTOR_SIZE == 16u
        implementations[count++] =
            (implementation_t){"SLEEF exp2f16_u35avx512f", sleef_exp2_u35};
        implementations[count++] =
            (implementation_t){"SLEEF exp2f16_u10avx512f", sleef_exp2_u10};
#else
        implementations[count++] =
            (implementation_t){"SLEEF exp2f4_u35advsimd", sleef_exp2_u35};
        implementations[count++] =
            (implementation_t){"SLEEF exp2f4_u10advsimd", sleef_exp2_u10};
#endif
    } else if (id == FUNC_LOG2) {
#if DAIE_VECTOR_SIZE == 16u
        implementations[count++] =
            (implementation_t){"SLEEF log2f16_u35avx512f", sleef_log2_u35};
        implementations[count++] =
            (implementation_t){"SLEEF log2f16_u10avx512f", sleef_log2_u10};
#else
        implementations[count++] =
            (implementation_t){"SLEEF log2f4_u35advsimd", sleef_log2_u35};
        implementations[count++] =
            (implementation_t){"SLEEF log2f4_u10advsimd", sleef_log2_u10};
#endif
    }
#endif
    return count;
}

static function_id_t parse_function(const char *name) {
    if (strcmp(name, "inv") == 0) return FUNC_INV;
    if (strcmp(name, "exp2") == 0) return FUNC_EXP2;
    if (strcmp(name, "log2") == 0) return FUNC_LOG2;
    fprintf(stderr, "Unknown function '%s'. Expected inv, exp2, log2, or all.\n", name);
    exit(2);
}

static int parse_variant(const char *name, impl_variant_t *variant) {
    if (strcmp(name, "safe") == 0 || strcmp(name, "checked") == 0) {
        *variant = VARIANT_SAFE;
        return 1;
    }
    if (strcmp(name, "unsafe") == 0 || strcmp(name, "fast") == 0) {
        *variant = VARIANT_UNSAFE;
        return 1;
    }
    if (strcmp(name, "both") == 0) {
        *variant = VARIANT_BOTH;
        return 1;
    }
    return 0;
}

static uint32_t parse_u32_arg(const char *text) {
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' || parsed > 0xffffffffull) {
        fprintf(stderr, "Invalid 32-bit value: '%s'\n", text);
        exit(2);
    }
    return (uint32_t)parsed;
}

static uint64_t parse_end_arg(const char *text) {
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0' || parsed > 0x100000000ull) {
        fprintf(stderr, "Invalid end value: '%s'\n", text);
        exit(2);
    }
    return (uint64_t)parsed;
}

static double elapsed_seconds(const struct timespec *start_time,
                              const struct timespec *end_time) {
    return (double)(end_time->tv_sec - start_time->tv_sec) +
           (double)(end_time->tv_nsec - start_time->tv_nsec) / 1e9;
}

static void update_stats(stats_t *stats,
                         uint32_t input_bits,
                         float result,
                         float reference) {
    uint32_t result_bits = float_to_bits(result);
    uint32_t reference_bits = float_to_bits(reference);
    value_class_t result_cls = classify_float(result);
    value_class_t reference_cls = classify_float(reference);

    stats->total++;
    if (result_bits == reference_bits) stats->exact_bit_matches++;
    if (result == reference) stats->exact_value_matches++;
    if (result_cls != reference_cls) stats->class_mismatches++;

    if (result_cls == CLASS_NAN && reference_cls == CLASS_NAN) {
        if (result_bits != reference_bits) stats->nan_payload_mismatches++;
        return;
    }
    if (is_zero_class(result_cls) && is_zero_class(reference_cls)) {
        if (result_bits != reference_bits) stats->zero_sign_mismatches++;
        return;
    }
    if (is_inf_class(result_cls) && is_inf_class(reference_cls)) {
        if (result_bits != reference_bits) stats->inf_sign_mismatches++;
        return;
    }
    if (!is_finite_class(result_cls) || !is_finite_class(reference_cls)) return;

    stats->finite_pairs++;
    if (((result_bits ^ reference_bits) & 0x80000000u) != 0u) {
        stats->finite_sign_mismatches++;
    }
    if (result == reference) return;

    stats->finite_nonzero_mismatches++;
    uint32_t ulp = ulp_diff(result, reference);
    uint32_t bf16_ulp = bf16_ulp_diff(result, reference);
    stats->ulp_sum += ulp;
    stats->bf16_ulp_sum += bf16_ulp;
    if (ulp > stats->max_ulp) {
        stats->max_ulp = ulp;
        stats->worst_input_bits = input_bits;
        stats->worst_result_bits = result_bits;
        stats->worst_reference_bits = reference_bits;
    }
    if (bf16_ulp > stats->max_bf16_ulp) {
        stats->max_bf16_ulp = bf16_ulp;
        stats->worst_bf16_input_bits = input_bits;
        stats->worst_bf16_result_bits = result_bits;
        stats->worst_bf16_reference_bits = reference_bits;
    }
}

static void print_progress(function_id_t func,
                           const char *implementation,
                           uint64_t current_bits,
                           uint64_t end_bits,
                           uint64_t processed,
                           const struct timespec *start_time) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed_s = elapsed_seconds(start_time, &now);
    double rate = elapsed_s > 0.0 ? (double)processed / elapsed_s : 0.0;
    fprintf(stderr,
            "[%s/%s] bits=0x%08" PRIx64 "/0x%08" PRIx64
            " processed=%" PRIu64 " elapsed=%.1fs rate=%.0f values/s\n",
            function_name(func), implementation, current_bits, end_bits,
            processed, elapsed_s, rate);
}

static result_t run_implementation(function_id_t func,
                                   const implementation_t *implementation,
                                   scalar_impl_t reference,
                                   uint32_t start_bits,
                                   uint64_t effective_end,
                                   uint32_t progress_interval) {
    result_t result;
    memset(&result, 0, sizeof(result));

    uint64_t cursor = start_bits;
    uint64_t next_progress = progress_interval;
    struct timespec start_time;
    struct timespec end_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    while (cursor < effective_end) {
        float input[VECTOR_SIZE];
        uint32_t input_bits[VECTOR_SIZE];
        unsigned lane_count = 0;
        for (; lane_count < VECTOR_SIZE && cursor < effective_end; ++lane_count, ++cursor) {
            input_bits[lane_count] = (uint32_t)cursor;
            input[lane_count] = bits_to_float(input_bits[lane_count]);
        }
        for (unsigned lane = lane_count; lane < VECTOR_SIZE; ++lane) {
            input_bits[lane] = 0u;
            input[lane] = 0.0f;
        }

        float output[VECTOR_SIZE];
        _mm512_storeu_ps(output, implementation->impl(_mm512_loadu_ps(input)));
        for (unsigned lane = 0; lane < lane_count; ++lane) {
            float expected = reference(input[lane]);
            update_stats(&result.stats, input_bits[lane], output[lane], expected);
            uint32_t bits = float_to_bits(output[lane]);
            result.checksum ^= bits + 0x9e3779b9u +
                               (result.checksum << 6) + (result.checksum >> 2);
        }
        result.vectors++;

        if (result.stats.total >= next_progress) {
            print_progress(func, implementation->name, cursor, effective_end,
                           result.stats.total, &start_time);
            next_progress += progress_interval;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &end_time);
    result.elapsed_s = elapsed_seconds(&start_time, &end_time);
    return result;
}

static void print_stats(function_id_t func,
                        const implementation_t *implementation,
                        const result_t *result) {
    const stats_t *stats = &result->stats;
    double values_per_s = result->elapsed_s > 0.0
                              ? (double)stats->total / result->elapsed_s
                              : 0.0;
    double mean_ulp = stats->finite_pairs > 0
                          ? (double)stats->ulp_sum / (double)stats->finite_pairs
                          : 0.0;
    double mean_bf16_ulp = stats->finite_pairs > 0
                               ? (double)stats->bf16_ulp_sum / (double)stats->finite_pairs
                               : 0.0;

    printf("=== %s vs %s ===\n", implementation->name, reference_name(func));
    printf("%-28s %.6f\n", "Single-pass seconds:", result->elapsed_s);
    printf("%-28s %.3f\n", "Values/s:", values_per_s);
    printf("%-28s 0x%08" PRIx32 "\n", "Checksum:", result->checksum);
    printf("%-28s %" PRIu64 "\n", "Total values:", stats->total);
    printf("%-28s %" PRIu64 "\n", "Exact bit matches:", stats->exact_bit_matches);
    printf("%-28s %" PRIu64 "\n", "Exact value matches:", stats->exact_value_matches);
    printf("%-28s %" PRIu64 "\n", "Class mismatches:", stats->class_mismatches);
    printf("%-28s %" PRIu64 "\n", "Finite pairs:", stats->finite_pairs);
    printf("%-28s %" PRIu64 "\n", "Finite unequal values:", stats->finite_nonzero_mismatches);
    printf("%-28s %.6f\n", "Mean ULP finite:", mean_ulp);
    printf("%-28s %" PRIu32 "\n", "Max ULP:", stats->max_ulp);
    printf("%-28s %.6f\n", "Mean bf16 ULP finite:", mean_bf16_ulp);
    printf("%-28s %" PRIu32 "\n", "Max bf16 ULP:", stats->max_bf16_ulp);
    printf("%-28s %" PRIu64 "\n", "NaN payload mismatches:", stats->nan_payload_mismatches);
    printf("%-28s %" PRIu64 "\n", "Zero sign mismatches:", stats->zero_sign_mismatches);
    printf("%-28s %" PRIu64 "\n", "Inf sign mismatches:", stats->inf_sign_mismatches);
    printf("%-28s %" PRIu64 "\n", "Finite sign mismatches:", stats->finite_sign_mismatches);

    if (stats->finite_nonzero_mismatches > 0) {
        printf("\nWorst ULP case:\n");
        printf("  input     = 0x%08" PRIx32 " (% .9e)\n",
               stats->worst_input_bits, bits_to_float(stats->worst_input_bits));
        printf("  result    = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_result_bits, bits_to_float(stats->worst_result_bits),
               class_name(classify_float(bits_to_float(stats->worst_result_bits))));
        printf("  reference = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_reference_bits, bits_to_float(stats->worst_reference_bits),
               class_name(classify_float(bits_to_float(stats->worst_reference_bits))));

        printf("\nWorst bfloat16 ULP case:\n");
        printf("  input     = 0x%08" PRIx32 " (% .9e)\n",
               stats->worst_bf16_input_bits, bits_to_float(stats->worst_bf16_input_bits));
        printf("  result    = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_bf16_result_bits, bits_to_float(stats->worst_bf16_result_bits),
               class_name(classify_float(bits_to_float(stats->worst_bf16_result_bits))));
        printf("  reference = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_bf16_reference_bits,
               bits_to_float(stats->worst_bf16_reference_bits),
               class_name(classify_float(bits_to_float(stats->worst_bf16_reference_bits))));
    }
    printf("\n");
}

static int run_function(function_id_t func,
                        impl_variant_t requested,
                        uint32_t start_bits,
                        uint64_t effective_end,
                        uint32_t progress_interval) {
    implementation_t implementations[MAX_IMPLEMENTATIONS];
    int implementation_count = add_implementations(func, requested, implementations);
    scalar_impl_t reference = scalar_impl(func);
    if (implementation_count == 0 || reference == NULL) return 2;

    printf("Function: %s\n", function_name(func));
    printf("Reference: %s\n", reference_name(func));
    if (effective_end == 0x100000000ull) {
        printf("Range: [0x%08" PRIx32 ", 0x100000000)\n", start_bits);
    } else {
        printf("Range: [0x%08" PRIx32 ", 0x%08" PRIx64 ")\n", start_bits, effective_end);
    }
    printf("Implementations: %d\n", implementation_count);
    printf("Vector lanes: %u\n\n", (unsigned)VECTOR_SIZE);

    for (int i = 0; i < implementation_count; ++i) {
        result_t result = run_implementation(func, &implementations[i], reference,
                                             start_bits, effective_end, progress_interval);
        print_stats(func, &implementations[i], &result);
    }
    return 0;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s <inv|exp2|log2|all> [safe|unsafe|both] [options]\n"
            "\n"
            "Each selected DAIE and SLEEF implementation runs once and is compared\n"
            "only against the corresponding math.h scalar reference.\n"
            "\n"
            "Options:\n"
            "  --range START END     Test half-open FP32 bit-pattern range [START, END).\n"
            "                        END may be 0x100000000 for all FP32 values.\n"
            "  --progress N          Print progress every N scalar values. Use 0 for default.\n"
            "\n"
            "Defaults: variant=both, range=[0x00000000, 0x100000000).\n",
            argv0);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }

    int run_all = strcmp(argv[1], "all") == 0;
    function_id_t func = run_all ? FUNC_INV : parse_function(argv[1]);
    impl_variant_t requested = VARIANT_BOTH;
    uint32_t start_bits = 0u;
    uint64_t effective_end = 0x100000000ull;
    uint32_t progress_interval = DEFAULT_PROGRESS_INTERVAL;
    int argi = 2;

    if (argi < argc && parse_variant(argv[argi], &requested)) argi++;

    int positional_count = 0;
    while (argi < argc) {
        if (strcmp(argv[argi], "--range") == 0) {
            if (argi + 2 >= argc) {
                fprintf(stderr, "--range requires START and END.\n");
                return 2;
            }
            start_bits = parse_u32_arg(argv[argi + 1]);
            effective_end = parse_end_arg(argv[argi + 2]);
            argi += 3;
        } else if (strcmp(argv[argi], "--progress") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "--progress requires N.\n");
                return 2;
            }
            progress_interval = parse_u32_arg(argv[argi + 1]);
            argi += 2;
        } else if (strncmp(argv[argi], "--", 2) == 0) {
            fprintf(stderr, "Unknown option '%s'.\n", argv[argi]);
            return 2;
        } else {
            if (positional_count == 0) start_bits = parse_u32_arg(argv[argi]);
            else if (positional_count == 1) effective_end = parse_end_arg(argv[argi]);
            else if (positional_count == 2) progress_interval = parse_u32_arg(argv[argi]);
            else {
                print_usage(argv[0]);
                return 2;
            }
            positional_count++;
            argi++;
        }
    }

    if (progress_interval == 0u) progress_interval = DEFAULT_PROGRESS_INTERVAL;
    if ((uint64_t)start_bits >= effective_end) {
        fprintf(stderr,
                "Empty or invalid range: start=0x%08" PRIx32 ", end=0x%08" PRIx64 "\n",
                start_bits, effective_end);
        return 2;
    }

    if (run_all) {
        int status = 0;
        for (int i = 0; i < FUNC_COUNT; ++i) {
            if (i > 0) printf("\n");
            int rc = run_function((function_id_t)i, requested, start_bits,
                                  effective_end, progress_interval);
            if (rc != 0) status = rc;
        }
        return status;
    }
    return run_function(func, requested, start_bits, effective_end, progress_interval);
}
