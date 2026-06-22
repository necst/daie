#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "DAIE.h"

#if defined(DAIE_ENABLE_SVML)
#if DAIE_VECTOR_SIZE != 16u
#error "DAIE_ENABLE_SVML is supported only for the AVX-512 FP32 implementation"
#endif
extern __m512 __svml_exp2f16(__m512);
extern __m512 __svml_exp2f16_ha(__m512);
extern __m512 __svml_log2f16(__m512);
extern __m512 __svml_log2f16_ha(__m512);
#endif

#define VECTOR_SIZE DAIE_VECTOR_SIZE
#define DEFAULT_PROGRESS_INTERVAL (1u << 26)
#define MAX_DAIE_VARIANTS 2
#define MAX_REFERENCES 2
#define FUNC_COUNT 3

typedef __m512 (*vec_impl_t)(__m512);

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
    uint64_t total;
    uint64_t finite_pairs;
    uint64_t exact_bit_matches;
    uint64_t exact_value_matches;
    uint64_t class_matches;
    uint64_t nan_pairs;
    uint64_t zero_sign_matches;
    uint64_t inf_sign_matches;
    uint64_t class_mismatches;
    uint64_t nan_payload_mismatches;
    uint64_t zero_sign_mismatches;
    uint64_t inf_sign_mismatches;
    uint64_t finite_sign_mismatches;
    uint64_t finite_nonzero_mismatches;
    uint64_t finite_equal_but_bits_differ;
    uint64_t ulp_sum;
    uint64_t bf16_ulp_sum;
    uint32_t max_ulp;
    uint32_t max_bf16_ulp;
    uint32_t worst_input_bits;
    uint32_t worst_daie_bits;
    uint32_t worst_svml_bits;
    uint32_t worst_bf16_input_bits;
    uint32_t worst_bf16_daie_bits;
    uint32_t worst_bf16_svml_bits;
} stats_t;

typedef struct {
    const char *name;
    uint64_t vectors;
    uint64_t elements;
    double elapsed_s;
    uint32_t checksum;
} throughput_t;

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
    if (abs_bits > 0x7f800000u) {
        return CLASS_NAN;
    }
    if (abs_bits == 0x7f800000u) {
        return (bits >> 31) ? CLASS_NEG_INF : CLASS_POS_INF;
    }
    if (abs_bits == 0) {
        return (bits >> 31) ? CLASS_NEG_ZERO : CLASS_POS_ZERO;
    }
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
static __m512 svml_inv(__m512 x) {
#if defined(DAIE_ENABLE_SVML) && DAIE_VECTOR_SIZE == 16u
    return _mm512_div_ps(_mm512_set1_ps(1.0f), x);
#else
    float in[VECTOR_SIZE];
    float out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (unsigned i = 0; i < VECTOR_SIZE; ++i) {
        out[i] = 1.0f / in[i];
    }
    return _mm512_loadu_ps(out);
#endif
}
static __m512 daie_exp2_safe(__m512 x) { return exp2_avx512(x); }
static __m512 daie_exp2_unsafe(__m512 x) { return exp2_avx512_unsafe(x); }
static __m512 svml_exp2_default(__m512 x) {
#if defined(DAIE_ENABLE_SVML) && DAIE_VECTOR_SIZE == 16u
    return __svml_exp2f16(x);
#else
    float in[VECTOR_SIZE];
    float out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (unsigned i = 0; i < VECTOR_SIZE; ++i) {
        out[i] = exp2f(in[i]);
    }
    return _mm512_loadu_ps(out);
#endif
}
static __m512 svml_exp2_ha(__m512 x) {
#if defined(DAIE_ENABLE_SVML) && DAIE_VECTOR_SIZE == 16u
    return __svml_exp2f16_ha(x);
#else
    return svml_exp2_default(x);
#endif
}
static __m512 daie_log2_safe(__m512 x) { return log2_avx512(x); }
static __m512 daie_log2_unsafe(__m512 x) { return log2_avx512_unsafe(x); }
static __m512 svml_log2_default(__m512 x) {
#if defined(DAIE_ENABLE_SVML) && DAIE_VECTOR_SIZE == 16u
    return __svml_log2f16(x);
#else
    float in[VECTOR_SIZE];
    float out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (unsigned i = 0; i < VECTOR_SIZE; ++i) {
        out[i] = log2f(in[i]);
    }
    return _mm512_loadu_ps(out);
#endif
}
static __m512 svml_log2_ha(__m512 x) {
#if defined(DAIE_ENABLE_SVML) && DAIE_VECTOR_SIZE == 16u
    return __svml_log2f16_ha(x);
#else
    return svml_log2_default(x);
#endif
}

static const char *function_name(function_id_t id) {
    switch (id) {
    case FUNC_INV: return "inv";
    case FUNC_EXP2: return "exp2";
    case FUNC_LOG2: return "log2";
    }
    return "unknown";
}

static const char *variant_name(impl_variant_t variant) {
    switch (variant) {
    case VARIANT_SAFE: return "safe";
    case VARIANT_UNSAFE: return "unsafe";
    case VARIANT_BOTH: return "both";
    }
    return "unknown";
}

static const char *daie_name(function_id_t id, impl_variant_t variant) {
    switch (variant) {
    case VARIANT_SAFE:
        switch (id) {
        case FUNC_INV: return "inv_avx512";
        case FUNC_EXP2: return "exp2_avx512";
        case FUNC_LOG2: return "log2_avx512";
        }
        break;
    case VARIANT_UNSAFE:
        switch (id) {
        case FUNC_INV: return "inv_avx512_unsafe";
        case FUNC_EXP2: return "exp2_avx512_unsafe";
        case FUNC_LOG2: return "log2_avx512_unsafe";
        }
        break;
    case VARIANT_BOTH:
        break;
    }
    return "unknown";
}

static int baseline_count(function_id_t id) {
#if defined(DAIE_ENABLE_SVML)
    return id == FUNC_INV ? 1 : 2;
#else
    (void)id;
    return 1;
#endif
}

static const char *baseline_name(function_id_t id, int reference) {
    switch (id) {
#if defined(DAIE_ENABLE_SVML) && DAIE_VECTOR_SIZE == 16u
    case FUNC_INV: return "_mm512_div_ps(1.0f, x)";
    case FUNC_EXP2: return reference == 0 ? "__svml_exp2f16"
                                         : "__svml_exp2f16_ha";
    case FUNC_LOG2: return reference == 0 ? "__svml_log2f16"
                                         : "__svml_log2f16_ha";
#else
    case FUNC_INV: return "scalar 1.0f / x";
    case FUNC_EXP2: return "scalar exp2f";
    case FUNC_LOG2: return "scalar log2f";
#endif
    }
    (void)reference;
    return "unknown";
}

static vec_impl_t daie_impl(function_id_t id, impl_variant_t variant) {
    switch (variant) {
    case VARIANT_SAFE:
        switch (id) {
        case FUNC_INV: return daie_inv_safe;
        case FUNC_EXP2: return daie_exp2_safe;
        case FUNC_LOG2: return daie_log2_safe;
        }
        break;
    case VARIANT_UNSAFE:
        switch (id) {
        case FUNC_INV: return daie_inv_unsafe;
        case FUNC_EXP2: return daie_exp2_unsafe;
        case FUNC_LOG2: return daie_log2_unsafe;
        }
        break;
    case VARIANT_BOTH:
        break;
    }
    return NULL;
}

static vec_impl_t baseline_impl(function_id_t id, int reference) {
    switch (id) {
    case FUNC_INV: return svml_inv;
    case FUNC_EXP2: return reference == 0 ? svml_exp2_default : svml_exp2_ha;
    case FUNC_LOG2: return reference == 0 ? svml_log2_default : svml_log2_ha;
    }
    return NULL;
}

static function_id_t parse_function(const char *name) {
    if (strcmp(name, "inv") == 0) return FUNC_INV;
    if (strcmp(name, "exp2") == 0) return FUNC_EXP2;
    if (strcmp(name, "log2") == 0) return FUNC_LOG2;
    fprintf(stderr, "Unknown function '%s'. Expected inv, exp2, or log2.\n", name);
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

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s <inv|exp2|log2|all> [safe|unsafe|both] [options]\n"
            "\n"
            "Options:\n"
            "  --range START END     Test half-open bit-pattern range [START, END).\n"
            "                        END may be 0x100000000 for all FP32 values.\n"
            "  --progress N          Print progress every N scalar values. Use 0 for default.\n"
            "\n"
            "Defaults: variant=both, range=[0x00000000, 0x100000000).\n"
            "Legacy positional range is still accepted: START END [PROGRESS].\n"
            "\n"
            "Examples:\n"
            "  %s inv\n"
            "  %s inv unsafe\n"
            "  %s all both --range 0x3f800000 0x3f801000 --progress 1000000\n"
            "  %s exp2 safe 0x3f800000 0x40000000 1000000\n",
            argv0, argv0, argv0, argv0, argv0);
}

static void print_progress(function_id_t func,
                           uint64_t current_bits,
                           uint64_t end_bits,
                           uint64_t processed,
                           const struct timespec *start_time) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed_s = (double)(now.tv_sec - start_time->tv_sec) +
                       (double)(now.tv_nsec - start_time->tv_nsec) / 1e9;
    double rate = (elapsed_s > 0.0) ? ((double)processed / elapsed_s) : 0.0;
    fprintf(stderr,
            "[%s] progress bits=0x%08" PRIx64 "/0x%08" PRIx64
            " processed=%" PRIu64 " elapsed=%.1fs rate=%.0f values/s\n",
            function_name(func), current_bits, end_bits, processed, elapsed_s, rate);
}

static void update_stats(stats_t *stats,
                         uint32_t input_bits,
                         float daie_value,
                         float svml_value) {
    uint32_t daie_bits = float_to_bits(daie_value);
    uint32_t svml_bits = float_to_bits(svml_value);
    value_class_t daie_cls = classify_float(daie_value);
    value_class_t svml_cls = classify_float(svml_value);

    stats->total++;

    if (daie_bits == svml_bits) {
        stats->exact_bit_matches++;
    }
    if (daie_value == svml_value) {
        stats->exact_value_matches++;
    }
    if (daie_cls == svml_cls) {
        stats->class_matches++;
    } else {
        stats->class_mismatches++;
    }

    if (daie_cls == CLASS_NAN && svml_cls == CLASS_NAN) {
        stats->nan_pairs++;
        if (daie_bits != svml_bits) {
            stats->nan_payload_mismatches++;
        }
        return;
    }

    if (is_zero_class(daie_cls) && is_zero_class(svml_cls)) {
        if (daie_bits == svml_bits) {
            stats->zero_sign_matches++;
        } else {
            stats->zero_sign_mismatches++;
        }
        return;
    }

    if (is_inf_class(daie_cls) && is_inf_class(svml_cls)) {
        if (daie_bits == svml_bits) {
            stats->inf_sign_matches++;
        } else {
            stats->inf_sign_mismatches++;
        }
        return;
    }

    if (!is_finite_class(daie_cls) || !is_finite_class(svml_cls)) {
        return;
    }

    stats->finite_pairs++;

    if (((daie_bits ^ svml_bits) & 0x80000000u) != 0u) {
        stats->finite_sign_mismatches++;
    }

    if (daie_value == svml_value) {
        if (daie_bits != svml_bits) {
            stats->finite_equal_but_bits_differ++;
        }
        return;
    }

    stats->finite_nonzero_mismatches++;

    uint32_t ulp = ulp_diff(daie_value, svml_value);
    uint32_t bf16_ulp = bf16_ulp_diff(daie_value, svml_value);
    stats->ulp_sum += ulp;
    stats->bf16_ulp_sum += bf16_ulp;

    if (ulp > stats->max_ulp) {
        stats->max_ulp = ulp;
        stats->worst_input_bits = input_bits;
        stats->worst_daie_bits = daie_bits;
        stats->worst_svml_bits = svml_bits;
    }
    if (bf16_ulp > stats->max_bf16_ulp) {
        stats->max_bf16_ulp = bf16_ulp;
        stats->worst_bf16_input_bits = input_bits;
        stats->worst_bf16_daie_bits = daie_bits;
        stats->worst_bf16_svml_bits = svml_bits;
    }
}

static void print_comparison_header(function_id_t func,
                                    const impl_variant_t *variants,
                                    int variant_count,
                                    int reference_count,
                                    uint32_t start_bits,
                                    uint64_t end_bits,
                                    uint64_t total) {
    printf("Function: %s\n", function_name(func));
    if (end_bits == 0x100000000ull) {
        printf("Range: [0x%08" PRIx32 ", 0x100000000)\n", start_bits);
    } else {
        printf("Range: [0x%08" PRIx32 ", 0x%08" PRIx64 ")\n", start_bits, end_bits);
    }
    for (int i = 0; i < variant_count; ++i) {
        printf("DAIE %d: %s (%s)\n",
               i + 1, daie_name(func, variants[i]), variant_name(variants[i]));
    }
    for (int i = 0; i < reference_count; ++i) {
        printf("Base %d: %s\n", i + 1, baseline_name(func, i));
    }
    printf("Total values: %" PRIu64 "\n", total);
    printf("Vector lanes:  %u\n", (unsigned)VECTOR_SIZE);
    printf("\n");
}

static void print_throughput_summary(const throughput_t *throughputs, int count) {
    printf("=== Throughput ===\n");
    printf("%-28s %12s %16s %16s %12s\n",
           "implementation", "seconds", "vectors/s", "elements/s", "checksum");
    for (int i = 0; i < count; ++i) {
        double vectors_per_s = throughputs[i].elapsed_s > 0.0
                                   ? (double)throughputs[i].vectors / throughputs[i].elapsed_s
                                   : 0.0;
        double elements_per_s = throughputs[i].elapsed_s > 0.0
                                    ? (double)throughputs[i].elements / throughputs[i].elapsed_s
                                    : 0.0;
        printf("%-28s %12.6f %16.3f %16.3f   0x%08" PRIx32 "\n",
               throughputs[i].name,
               throughputs[i].elapsed_s,
               vectors_per_s,
               elements_per_s,
               throughputs[i].checksum);
    }
    printf("\n");
}

static void print_stats_summary(const char *label,
                                const char *baseline,
                                const stats_t *stats) {
    printf("=== Accuracy: %s vs %s ===\n", label, baseline);
    double avg_ulp_mismatch = stats->finite_nonzero_mismatches > 0
                                  ? (double)stats->ulp_sum / (double)stats->finite_nonzero_mismatches
                                  : 0.0;
    double mean_ulp_finite = stats->finite_pairs > 0
                                 ? (double)stats->ulp_sum / (double)stats->finite_pairs
                                 : 0.0;
    double avg_bf16_ulp_mismatch = stats->finite_nonzero_mismatches > 0
                                       ? (double)stats->bf16_ulp_sum /
                                             (double)stats->finite_nonzero_mismatches
                                       : 0.0;
    double mean_bf16_ulp_finite = stats->finite_pairs > 0
                                      ? (double)stats->bf16_ulp_sum /
                                            (double)stats->finite_pairs
                                      : 0.0;

    printf("%-28s %" PRIu64 "\n", "Exact bit matches:", stats->exact_bit_matches);
    printf("%-28s %" PRIu64 "\n", "Exact value matches:", stats->exact_value_matches);
    printf("%-28s %" PRIu64 "\n", "Class mismatches:", stats->class_mismatches);
    printf("%-28s %" PRIu64 "\n", "Finite pairs:", stats->finite_pairs);
    printf("%-28s %" PRIu64 "\n", "Finite unequal values:", stats->finite_nonzero_mismatches);
    printf("%-28s %.6f\n", "Average ULP mismatch:", avg_ulp_mismatch);
    printf("%-28s %.6f\n", "Mean ULP finite:", mean_ulp_finite);
    printf("%-28s %" PRIu32 "\n", "Max ULP:", stats->max_ulp);
    printf("%-28s %.6f\n", "Average bf16 ULP mismatch:", avg_bf16_ulp_mismatch);
    printf("%-28s %.6f\n", "Mean bf16 ULP finite:", mean_bf16_ulp_finite);
    printf("%-28s %" PRIu32 "\n", "Max bf16 ULP:", stats->max_bf16_ulp);
    printf("%-28s %" PRIu64 "\n", "NaN payload mismatches:", stats->nan_payload_mismatches);
    printf("%-28s %" PRIu64 "\n", "Zero sign mismatches:", stats->zero_sign_mismatches);
    printf("%-28s %" PRIu64 "\n", "Inf sign mismatches:", stats->inf_sign_mismatches);
    printf("%-28s %" PRIu64 "\n", "Finite sign mismatches:", stats->finite_sign_mismatches);

    if (stats->finite_nonzero_mismatches > 0) {
        printf("\n");
        printf("Worst ULP case:\n");
        printf("  input = 0x%08" PRIx32 " (% .9e)\n",
               stats->worst_input_bits, bits_to_float(stats->worst_input_bits));
        printf("  daie  = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_daie_bits,
               bits_to_float(stats->worst_daie_bits),
               class_name(classify_float(bits_to_float(stats->worst_daie_bits))));
        printf("  svml = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_svml_bits,
               bits_to_float(stats->worst_svml_bits),
               class_name(classify_float(bits_to_float(stats->worst_svml_bits))));
        printf("\n");

        printf("Worst bfloat16 ULP case:\n");
        printf("  input = 0x%08" PRIx32 " (% .9e)\n",
               stats->worst_bf16_input_bits, bits_to_float(stats->worst_bf16_input_bits));
        printf("  daie  = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_bf16_daie_bits,
               bits_to_float(stats->worst_bf16_daie_bits),
               class_name(classify_float(bits_to_float(stats->worst_bf16_daie_bits))));
        printf("  svml = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_bf16_svml_bits,
               bits_to_float(stats->worst_bf16_svml_bits),
               class_name(classify_float(bits_to_float(stats->worst_bf16_svml_bits))));
    }
    printf("\n");
}

static throughput_t benchmark_impl(const char *name,
                                   vec_impl_t impl,
                                   uint32_t start_bits,
                                   uint64_t effective_end) {
    throughput_t result;
    memset(&result, 0, sizeof(result));
    result.name = name;

    uint64_t cursor = start_bits;
    struct timespec start_time;
    struct timespec end_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    while (cursor < effective_end) {
        float input[VECTOR_SIZE];
        unsigned lane_count = 0;

        for (; lane_count < VECTOR_SIZE && cursor < effective_end; ++lane_count, ++cursor) {
            input[lane_count] = bits_to_float((uint32_t)cursor);
        }
        for (unsigned lane = lane_count; lane < VECTOR_SIZE; ++lane) {
            input[lane] = bits_to_float(0u);
        }

        __m512 vx = _mm512_loadu_ps(input);
        __m512 vy = impl(vx);
        float out[VECTOR_SIZE];
        _mm512_storeu_ps(out, vy);
        for (unsigned lane = 0; lane < lane_count; ++lane) {
            uint32_t bits = float_to_bits(out[lane]);
            result.checksum ^= bits + 0x9e3779b9u + (result.checksum << 6) + (result.checksum >> 2);
        }
        result.vectors++;
        result.elements += lane_count;
    }

    clock_gettime(CLOCK_MONOTONIC, &end_time);
    result.elapsed_s = elapsed_seconds(&start_time, &end_time);
    return result;
}

static int run_comparison(function_id_t func,
                          const impl_variant_t *variants,
                          int variant_count,
                          uint32_t start_bits,
                          uint64_t effective_end,
                          uint32_t progress_interval) {
    vec_impl_t daie[MAX_DAIE_VARIANTS];
    for (int i = 0; i < variant_count; ++i) {
        daie[i] = daie_impl(func, variants[i]);
        if (daie[i] == NULL) {
            fprintf(stderr,
                    "Failed to resolve DAIE implementation for %s/%s\n",
                    function_name(func), variant_name(variants[i]));
            return 2;
        }
    }

    int reference_count = baseline_count(func);
    vec_impl_t references[MAX_REFERENCES];
    for (int reference = 0; reference < reference_count; ++reference) {
        references[reference] = baseline_impl(func, reference);
        if (references[reference] == NULL) {
            fprintf(stderr,
                    "Failed to resolve baseline implementation %d for %s\n",
                    reference + 1, function_name(func));
            return 2;
        }
    }

    stats_t stats[MAX_REFERENCES][MAX_DAIE_VARIANTS];
    memset(stats, 0, sizeof(stats));

    throughput_t throughputs[MAX_DAIE_VARIANTS + MAX_REFERENCES];
    int throughput_count = 0;
    for (int reference = 0; reference < reference_count; ++reference) {
        throughputs[throughput_count++] =
            benchmark_impl(baseline_name(func, reference), references[reference],
                           start_bits, effective_end);
    }
    for (int i = 0; i < variant_count; ++i) {
        throughputs[throughput_count++] = benchmark_impl(daie_name(func, variants[i]), daie[i],
                                                         start_bits, effective_end);
    }

    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    uint64_t processed = 0;
    uint64_t next_progress = (uint64_t)progress_interval;
    uint64_t cursor = start_bits;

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
            input[lane] = bits_to_float(0u);
        }

        __m512 vx = _mm512_loadu_ps(input);

        float out_daie[MAX_DAIE_VARIANTS][VECTOR_SIZE];
        float out_reference[MAX_REFERENCES][VECTOR_SIZE];
        for (int i = 0; i < variant_count; ++i) {
            _mm512_storeu_ps(out_daie[i], daie[i](vx));
        }
        for (int reference = 0; reference < reference_count; ++reference) {
            _mm512_storeu_ps(out_reference[reference], references[reference](vx));
        }

        for (unsigned lane = 0; lane < lane_count; ++lane) {
            for (int reference = 0; reference < reference_count; ++reference) {
                for (int i = 0; i < variant_count; ++i) {
                    update_stats(&stats[reference][i], input_bits[lane],
                                 out_daie[i][lane], out_reference[reference][lane]);
                }
            }
            processed++;
        }

        if (processed >= next_progress) {
            print_progress(func, cursor, effective_end, processed, &start_time);
            next_progress += (uint64_t)progress_interval;
        }
    }

    print_comparison_header(func, variants, variant_count, reference_count,
                            start_bits, effective_end, stats[0][0].total);
    print_throughput_summary(throughputs, throughput_count);
    for (int reference = 0; reference < reference_count; ++reference) {
        for (int i = 0; i < variant_count; ++i) {
            print_stats_summary(daie_name(func, variants[i]),
                                baseline_name(func, reference),
                                &stats[reference][i]);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }

    int run_all = strcmp(argv[1], "all") == 0;
    function_id_t func = run_all ? FUNC_INV : parse_function(argv[1]);
    impl_variant_t requested_variant = VARIANT_BOTH;
    uint32_t start_bits = 0u;
    uint64_t effective_end = 0x100000000ull;
    uint32_t progress_interval = DEFAULT_PROGRESS_INTERVAL;
    int argi = 2;

    if (argc > argi && parse_variant(argv[argi], &requested_variant)) {
        argi++;
    }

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
            continue;
        }
        if (strcmp(argv[argi], "--progress") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "--progress requires N.\n");
                return 2;
            }
            progress_interval = parse_u32_arg(argv[argi + 1]);
            argi += 2;
            continue;
        }
        if (strncmp(argv[argi], "--", 2) == 0) {
            fprintf(stderr, "Unknown option '%s'.\n", argv[argi]);
            print_usage(argv[0]);
            return 2;
        }

        if (positional_count == 0) {
            start_bits = parse_u32_arg(argv[argi]);
        } else if (positional_count == 1) {
            effective_end = parse_end_arg(argv[argi]);
        } else if (positional_count == 2) {
            progress_interval = parse_u32_arg(argv[argi]);
        } else {
            print_usage(argv[0]);
            return 2;
        }
        positional_count++;
        argi++;
    }

    if (progress_interval == 0u) {
        progress_interval = DEFAULT_PROGRESS_INTERVAL;
    }

    if ((uint64_t)start_bits >= effective_end) {
        fprintf(stderr,
                "Empty or invalid range: start=0x%08" PRIx32 ", end=0x%08" PRIx64 "\n",
                start_bits, effective_end);
        return 2;
    }

    impl_variant_t variants[2];
    int variant_count = 0;
    if (requested_variant == VARIANT_BOTH) {
        variants[variant_count++] = VARIANT_SAFE;
        variants[variant_count++] = VARIANT_UNSAFE;
    } else {
        variants[variant_count++] = requested_variant;
    }

    for (int i = 0; i < variant_count; ++i) {
        if (variants[i] != VARIANT_SAFE && variants[i] != VARIANT_UNSAFE) {
            fprintf(stderr, "Invalid DAIE variant '%s'\n", variant_name(variants[i]));
            return 2;
        }
    }

    int status = 0;
    if (run_all) {
        for (int i = 0; i < FUNC_COUNT; ++i) {
            if (i > 0) {
                printf("\n");
            }
            int rc = run_comparison((function_id_t)i, variants, variant_count,
                                    start_bits, effective_end, progress_interval);
            if (rc != 0) {
                status = rc;
            }
        }
    } else {
        status = run_comparison(func, variants, variant_count, start_bits, effective_end,
                                progress_interval);
    }
    return status;
}
