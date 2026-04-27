#include <errno.h>
#include <immintrin.h>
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
#else
#error "test_math3_avx512.c requires SLEEF. Rebuild with DAIE_ENABLE_SLEEF and the proper SLEEF include/lib flags."
#endif

#define VECTOR_SIZE 16u
#define DEFAULT_PROGRESS_INTERVAL (1u << 26)

typedef __m512 (*vec_impl_t)(__m512);

typedef enum {
    FUNC_INV = 0,
    FUNC_EXP2 = 1,
    FUNC_LOG2 = 2,
} function_id_t;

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
    uint32_t worst_sleef_bits;
    uint32_t worst_bf16_input_bits;
    uint32_t worst_bf16_daie_bits;
    uint32_t worst_bf16_sleef_bits;
} stats_t;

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

static __m512 daie_inv(__m512 x) { return inv_avx512(x); }
static __m512 sleef_inv(__m512 x) {
    return _mm512_div_ps(_mm512_set1_ps(1.0f), x);
}
static __m512 daie_exp2(__m512 x) { return exp2_avx512(x); }
static __m512 sleef_exp2(__m512 x) { return Sleef_exp2f16_u35avx512f(x); }
static __m512 daie_log2(__m512 x) { return log2_avx512(x); }
static __m512 sleef_log2(__m512 x) { return Sleef_log2f16_u35avx512f(x); }

static const char *function_name(function_id_t id) {
    switch (id) {
    case FUNC_INV: return "inv";
    case FUNC_EXP2: return "exp2";
    case FUNC_LOG2: return "log2";
    }
    return "unknown";
}

static const char *daie_name(function_id_t id) {
    switch (id) {
    case FUNC_INV: return "inv_avx512";
    case FUNC_EXP2: return "exp2_avx512";
    case FUNC_LOG2: return "log2_avx512";
    }
    return "unknown";
}

static const char *baseline_name(function_id_t id) {
    switch (id) {
    case FUNC_INV: return "_mm512_div_ps(1.0f, x) [SLEEF has no AVX512 reciprocal/divide entry point here]";
    case FUNC_EXP2: return "Sleef_exp2f16_u35avx512f";
    case FUNC_LOG2: return "Sleef_log2f16_u35avx512f";
    }
    return "unknown";
}

static vec_impl_t daie_impl(function_id_t id) {
    switch (id) {
    case FUNC_INV: return daie_inv;
    case FUNC_EXP2: return daie_exp2;
    case FUNC_LOG2: return daie_log2;
    }
    return NULL;
}

static vec_impl_t sleef_impl(function_id_t id) {
    switch (id) {
    case FUNC_INV: return sleef_inv;
    case FUNC_EXP2: return sleef_exp2;
    case FUNC_LOG2: return sleef_log2;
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

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s <inv|exp2|log2> [start_bits] [end_bits_exclusive] [progress_interval]\n"
            "Examples:\n"
            "  %s inv\n"
            "  %s log2 0x00000000 0xffffffff\n"
            "  %s exp2 0x3f800000 0x40000000 1000000\n",
            argv0, argv0, argv0, argv0);
}

static void print_progress(function_id_t func,
                           uint32_t current_bits,
                           uint32_t end_bits,
                           uint64_t processed,
                           const struct timespec *start_time) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed_s = (double)(now.tv_sec - start_time->tv_sec) +
                       (double)(now.tv_nsec - start_time->tv_nsec) / 1e9;
    double rate = (elapsed_s > 0.0) ? ((double)processed / elapsed_s) : 0.0;
    fprintf(stderr,
            "[%s] progress bits=0x%08" PRIx32 "/0x%08" PRIx32
            " processed=%" PRIu64 " elapsed=%.1fs rate=%.0f values/s\n",
            function_name(func), current_bits, end_bits, processed, elapsed_s, rate);
}

static void update_stats(stats_t *stats,
                         uint32_t input_bits,
                         float daie_value,
                         float sleef_value) {
    uint32_t daie_bits = float_to_bits(daie_value);
    uint32_t sleef_bits = float_to_bits(sleef_value);
    value_class_t daie_cls = classify_float(daie_value);
    value_class_t sleef_cls = classify_float(sleef_value);

    stats->total++;

    if (daie_bits == sleef_bits) {
        stats->exact_bit_matches++;
    }
    if (daie_value == sleef_value) {
        stats->exact_value_matches++;
    }
    if (daie_cls == sleef_cls) {
        stats->class_matches++;
    } else {
        stats->class_mismatches++;
    }

    if (daie_cls == CLASS_NAN && sleef_cls == CLASS_NAN) {
        stats->nan_pairs++;
        if (daie_bits != sleef_bits) {
            stats->nan_payload_mismatches++;
        }
        return;
    }

    if (is_zero_class(daie_cls) && is_zero_class(sleef_cls)) {
        if (daie_bits == sleef_bits) {
            stats->zero_sign_matches++;
        } else {
            stats->zero_sign_mismatches++;
        }
        return;
    }

    if (is_inf_class(daie_cls) && is_inf_class(sleef_cls)) {
        if (daie_bits == sleef_bits) {
            stats->inf_sign_matches++;
        } else {
            stats->inf_sign_mismatches++;
        }
        return;
    }

    if (!is_finite_class(daie_cls) || !is_finite_class(sleef_cls)) {
        return;
    }

    stats->finite_pairs++;

    if (((daie_bits ^ sleef_bits) & 0x80000000u) != 0u) {
        stats->finite_sign_mismatches++;
    }

    if (daie_value == sleef_value) {
        if (daie_bits != sleef_bits) {
            stats->finite_equal_but_bits_differ++;
        }
        return;
    }

    stats->finite_nonzero_mismatches++;

    uint32_t ulp = ulp_diff(daie_value, sleef_value);
    uint32_t bf16_ulp = bf16_ulp_diff(daie_value, sleef_value);
    stats->ulp_sum += ulp;
    stats->bf16_ulp_sum += bf16_ulp;

    if (ulp > stats->max_ulp) {
        stats->max_ulp = ulp;
        stats->worst_input_bits = input_bits;
        stats->worst_daie_bits = daie_bits;
        stats->worst_sleef_bits = sleef_bits;
    }
    if (bf16_ulp > stats->max_bf16_ulp) {
        stats->max_bf16_ulp = bf16_ulp;
        stats->worst_bf16_input_bits = input_bits;
        stats->worst_bf16_daie_bits = daie_bits;
        stats->worst_bf16_sleef_bits = sleef_bits;
    }
}

static void print_summary(function_id_t func,
                          uint32_t start_bits,
                          uint64_t end_bits,
                          const stats_t *stats,
                          const struct timespec *start_time) {
    struct timespec end_time;
    clock_gettime(CLOCK_MONOTONIC, &end_time);
    double elapsed_s = (double)(end_time.tv_sec - start_time->tv_sec) +
                       (double)(end_time.tv_nsec - start_time->tv_nsec) / 1e9;

    printf("Function: %s\n", function_name(func));
    if (end_bits == 0x100000000ull) {
        printf("Range: [0x%08" PRIx32 ", 0x100000000)\n", start_bits);
    } else {
        printf("Range: [0x%08" PRIx32 ", 0x%08" PRIx64 ")\n", start_bits, end_bits);
    }
    printf("DAIE:  %s\n", daie_name(func));
    printf("Base:  %s\n", baseline_name(func));
    printf("Total values: %" PRIu64 "\n", stats->total);
    printf("Elapsed: %.3f s\n", elapsed_s);
    printf("Rate: %.0f values/s\n", elapsed_s > 0.0 ? (double)stats->total / elapsed_s : 0.0);
    printf("\n");

    printf("Exact bit matches:          %" PRIu64 "\n", stats->exact_bit_matches);
    printf("Exact value matches:        %" PRIu64 "\n", stats->exact_value_matches);
    printf("Class matches:              %" PRIu64 "\n", stats->class_matches);
    printf("Class mismatches:           %" PRIu64 "\n", stats->class_mismatches);
    printf("NaN pairs:                  %" PRIu64 "\n", stats->nan_pairs);
    printf("NaN payload mismatches:     %" PRIu64 "\n", stats->nan_payload_mismatches);
    printf("Zero sign matches:          %" PRIu64 "\n", stats->zero_sign_matches);
    printf("Zero sign mismatches:       %" PRIu64 "\n", stats->zero_sign_mismatches);
    printf("Inf sign matches:           %" PRIu64 "\n", stats->inf_sign_matches);
    printf("Inf sign mismatches:        %" PRIu64 "\n", stats->inf_sign_mismatches);
    printf("Finite pairs:               %" PRIu64 "\n", stats->finite_pairs);
    printf("Finite sign mismatches:     %" PRIu64 "\n", stats->finite_sign_mismatches);
    printf("Finite unequal values:      %" PRIu64 "\n", stats->finite_nonzero_mismatches);
    printf("Finite equal / bits differ: %" PRIu64 "\n", stats->finite_equal_but_bits_differ);
    printf("\n");

    if (stats->finite_nonzero_mismatches > 0) {
        printf("Average ULP diff:           %.6f\n",
               (double)stats->ulp_sum / (double)stats->finite_nonzero_mismatches);
        printf("Max ULP diff:               %" PRIu32 "\n", stats->max_ulp);
        printf("Average bfloat16 ULP diff:  %.6f\n",
               (double)stats->bf16_ulp_sum / (double)stats->finite_nonzero_mismatches);
        printf("Max bfloat16 ULP diff:      %" PRIu32 "\n", stats->max_bf16_ulp);
        printf("\n");

        printf("Worst ULP case:\n");
        printf("  input = 0x%08" PRIx32 " (% .9e)\n",
               stats->worst_input_bits, bits_to_float(stats->worst_input_bits));
        printf("  daie  = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_daie_bits,
               bits_to_float(stats->worst_daie_bits),
               class_name(classify_float(bits_to_float(stats->worst_daie_bits))));
        printf("  sleef = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_sleef_bits,
               bits_to_float(stats->worst_sleef_bits),
               class_name(classify_float(bits_to_float(stats->worst_sleef_bits))));
        printf("\n");

        printf("Worst bfloat16 ULP case:\n");
        printf("  input = 0x%08" PRIx32 " (% .9e)\n",
               stats->worst_bf16_input_bits, bits_to_float(stats->worst_bf16_input_bits));
        printf("  daie  = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_bf16_daie_bits,
               bits_to_float(stats->worst_bf16_daie_bits),
               class_name(classify_float(bits_to_float(stats->worst_bf16_daie_bits))));
        printf("  sleef = 0x%08" PRIx32 " (% .9e, %s)\n",
               stats->worst_bf16_sleef_bits,
               bits_to_float(stats->worst_bf16_sleef_bits),
               class_name(classify_float(bits_to_float(stats->worst_bf16_sleef_bits))));
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 5) {
        print_usage(argv[0]);
        return 2;
    }

    function_id_t func = parse_function(argv[1]);
    uint32_t start_bits = 0u;
    uint32_t end_bits = 0u;
    uint32_t progress_interval = DEFAULT_PROGRESS_INTERVAL;
    int has_explicit_end = 0;

    if (argc >= 3) {
        start_bits = parse_u32_arg(argv[2]);
    }
    if (argc >= 4) {
        end_bits = parse_u32_arg(argv[3]);
        has_explicit_end = 1;
    }
    if (argc >= 5) {
        progress_interval = parse_u32_arg(argv[4]);
    }

    if (progress_interval == 0u) {
        progress_interval = DEFAULT_PROGRESS_INTERVAL;
    }

    vec_impl_t daie = daie_impl(func);
    vec_impl_t sleef = sleef_impl(func);
    if (daie == NULL || sleef == NULL) {
        fprintf(stderr, "Failed to resolve implementations for %s\n", function_name(func));
        return 2;
    }

    stats_t stats;
    memset(&stats, 0, sizeof(stats));

    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    uint64_t processed = 0;
    uint64_t next_progress = (uint64_t)progress_interval;
    uint64_t cursor = start_bits;
    const uint64_t effective_end = has_explicit_end ? (uint64_t)end_bits : 0x100000000ull;
    if ((uint64_t)start_bits >= effective_end) {
        fprintf(stderr,
                "Empty or invalid range: start=0x%08" PRIx32 ", end=%s\n",
                start_bits,
                has_explicit_end ? argv[3] : "0x100000000");
        return 2;
    }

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
        __m512 vy_daie = daie(vx);
        __m512 vy_sleef = sleef(vx);

        float out_daie[VECTOR_SIZE];
        float out_sleef[VECTOR_SIZE];
        _mm512_storeu_ps(out_daie, vy_daie);
        _mm512_storeu_ps(out_sleef, vy_sleef);

        for (unsigned lane = 0; lane < lane_count; ++lane) {
            update_stats(&stats, input_bits[lane], out_daie[lane], out_sleef[lane]);
            processed++;
        }

        if (processed >= next_progress) {
            print_progress(func, (uint32_t)cursor, (uint32_t)effective_end, processed, &start_time);
            next_progress += (uint64_t)progress_interval;
        }
    }

    print_summary(func, start_bits, effective_end, &stats, &start_time);
    return 0;
}
