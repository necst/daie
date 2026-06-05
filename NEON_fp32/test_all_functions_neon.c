#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "DAIE.h"

#define DEFAULT_SAMPLES (1u << 20)
#define DEFAULT_BENCH_ITERS (1u << 20)

typedef __m512 (*unary_vec_fn)(__m512);
typedef __m512 (*binary_vec_fn)(__m512, __m512);
typedef float (*unary_ref_fn)(float);
typedef float (*binary_ref_fn)(float, float);

typedef struct {
    uint64_t total;
    uint64_t finite_pairs;
    uint64_t class_mismatches;
    uint64_t exact_bits;
    uint64_t ulp_sum;
    uint32_t max_ulp;
} stats_t;

typedef struct {
    const char *name;
    unary_vec_fn vec;
    unary_ref_fn ref;
    float min_x;
    float max_x;
    float bench_x;
} unary_case_t;

typedef struct {
    const char *name;
    binary_vec_fn vec;
    binary_ref_fn ref;
    float min_a;
    float max_a;
    float min_b;
    float max_b;
    float bench_a;
    float bench_b;
} binary_case_t;

static volatile float sink;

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

static inline int same_class(float a, float b) {
    uint32_t ab = float_to_bits(a);
    uint32_t bb = float_to_bits(b);
    uint32_t aa = ab & 0x7fffffffu;
    uint32_t ba = bb & 0x7fffffffu;
    if (aa > 0x7f800000u || ba > 0x7f800000u) {
        return aa > 0x7f800000u && ba > 0x7f800000u;
    }
    if (aa == 0x7f800000u || ba == 0x7f800000u) {
        return ab == bb;
    }
    if (aa == 0u || ba == 0u) {
        return ab == bb;
    }
    return ((ab ^ bb) & 0x80000000u) == 0u;
}

static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static inline float sample_range(uint32_t *state, float min_v, float max_v) {
    float u = (float)(xorshift32(state) >> 8) * 0x1.0p-24f;
    return min_v + (max_v - min_v) * u;
}

static inline double elapsed_ns(const struct timespec *start, const struct timespec *end) {
    return (double)(end->tv_sec - start->tv_sec) * 1.0e9 +
           (double)(end->tv_nsec - start->tv_nsec);
}

static void update_stats(stats_t *stats, float got, float ref) {
    uint32_t got_bits = float_to_bits(got);
    uint32_t ref_bits = float_to_bits(ref);
    stats->total++;
    if (got_bits == ref_bits) {
        stats->exact_bits++;
    }
    if (!same_class(got, ref)) {
        stats->class_mismatches++;
        return;
    }
    if (!isfinite(got) || !isfinite(ref)) {
        return;
    }
    stats->finite_pairs++;
    uint32_t ulp = ulp_diff(got, ref);
    stats->ulp_sum += ulp;
    if (ulp > stats->max_ulp) {
        stats->max_ulp = ulp;
    }
}

static float ref_inv(float x) { return 1.0f / x; }
static float ref_round_nearest_even(float x) { return nearbyintf(x); }
static float ref_ln(float x) { return logf(x); }
static float ref_exp10(float x) { return powf(10.0f, x); }
static float ref_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float ref_softplus(float x) {
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}
static float ref_elu(float x) { return x > 0.0f ? x : expf(x) - 1.0f; }
static float ref_selu(float x) {
    const float alpha = 1.6732632423543772f;
    const float lambda = 1.0507009873554805f;
    return lambda * (x > 0.0f ? x : alpha * (expf(x) - 1.0f));
}

static __m512 wrap_floor(__m512 x) { return floor_avx512(x); }
static __m512 wrap_ceil(__m512 x) { return ceil_avx512(x); }
static __m512 wrap_round(__m512 x) { return round_avx512(x); }
static __m512 wrap_inv(__m512 x) { return inv_avx512(x); }
static __m512 wrap_inv_unsafe(__m512 x) { return inv_avx512_unsafe(x); }
static __m512 wrap_log2_unsafe(__m512 x) { return log2_avx512_unsafe(x); }
static __m512 wrap_log2(__m512 x) { return log2_avx512(x); }
static __m512 wrap_ln(__m512 x) { return ln_avx512(x); }
static __m512 wrap_log10(__m512 x) { return log10_avx512(x); }
static __m512 wrap_exp2_core(__m512 x) { return exp2_finite_core_avx512(x); }
static __m512 wrap_exp2_unsafe(__m512 x) { return exp2_avx512_unsafe(x); }
static __m512 wrap_exp2(__m512 x) { return exp2_avx512(x); }
static __m512 wrap_exp_unsafe(__m512 x) { return exp_avx512_unsafe(x); }
static __m512 wrap_exp(__m512 x) { return exp_avx512(x); }
static __m512 wrap_exp10(__m512 x) { return exp10_avx512(x); }
static __m512 wrap_sigmoid(__m512 x) { return sigmoid_avx512_unsafe(x); }
static __m512 wrap_softplus(__m512 x) { return softplus_avx512_unsafe(x); }
static __m512 wrap_elu(__m512 x) { return elu_avx512_unsafe(x); }
static __m512 wrap_selu(__m512 x) { return selu_avx512_unsafe(x); }
static __m512 wrap_div(__m512 a, __m512 b) { return div_avx512(a, b); }
static __m512 wrap_div_unsafe(__m512 a, __m512 b) { return div_avx512_unsafe(a, b); }
static __m512 wrap_pow(__m512 a, __m512 b) { return pow_avx512(a, b); }

static float ref_div(float a, float b) { return a / b; }

static void print_stats(const char *name, const stats_t *stats, double ns_per_vec) {
    double avg_ulp = stats->finite_pairs
                         ? (double)stats->ulp_sum / (double)stats->finite_pairs
                         : 0.0;
    printf("%-24s %12.3f %12.3f %12" PRIu64 " %12" PRIu64 " %12.6f %12" PRIu32 "\n",
           name,
           ns_per_vec,
           ns_per_vec / (double)DAIE_VECTOR_SIZE,
           stats->exact_bits,
           stats->class_mismatches,
           avg_ulp,
           stats->max_ulp);
}

static double bench_unary(unary_vec_fn fn, float x, unsigned iters) {
    __m512 vx = _mm512_set1_ps(x);
    __m512 acc = _mm512_setzero_ps();
    struct timespec start;
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (unsigned i = 0; i < iters; ++i) {
        acc = _mm512_add_ps(acc, fn(vx));
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    float out[DAIE_VECTOR_SIZE];
    _mm512_storeu_ps(out, acc);
    sink += out[0];
    return elapsed_ns(&start, &end) / (double)iters;
}

static double bench_binary(binary_vec_fn fn, float a, float b, unsigned iters) {
    __m512 va = _mm512_set1_ps(a);
    __m512 vb = _mm512_set1_ps(b);
    __m512 acc = _mm512_setzero_ps();
    struct timespec start;
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (unsigned i = 0; i < iters; ++i) {
        acc = _mm512_add_ps(acc, fn(va, vb));
    }
    clock_gettime(CLOCK_MONOTONIC, &end);
    float out[DAIE_VECTOR_SIZE];
    _mm512_storeu_ps(out, acc);
    sink += out[0];
    return elapsed_ns(&start, &end) / (double)iters;
}

static stats_t accuracy_unary(const unary_case_t *tc, unsigned samples) {
    stats_t stats = {0};
    uint32_t rng = 0x12345678u;
    for (unsigned i = 0; i < samples; i += DAIE_VECTOR_SIZE) {
        float in[DAIE_VECTOR_SIZE];
        for (unsigned lane = 0; lane < DAIE_VECTOR_SIZE; ++lane) {
            in[lane] = sample_range(&rng, tc->min_x, tc->max_x);
        }
        __m512 out_v = tc->vec(_mm512_loadu_ps(in));
        float out[DAIE_VECTOR_SIZE];
        _mm512_storeu_ps(out, out_v);
        for (unsigned lane = 0; lane < DAIE_VECTOR_SIZE; ++lane) {
            update_stats(&stats, out[lane], tc->ref(in[lane]));
        }
    }
    return stats;
}

static stats_t accuracy_binary(const binary_case_t *tc, unsigned samples) {
    stats_t stats = {0};
    uint32_t rng = 0x87654321u;
    for (unsigned i = 0; i < samples; i += DAIE_VECTOR_SIZE) {
        float a[DAIE_VECTOR_SIZE];
        float b[DAIE_VECTOR_SIZE];
        for (unsigned lane = 0; lane < DAIE_VECTOR_SIZE; ++lane) {
            a[lane] = sample_range(&rng, tc->min_a, tc->max_a);
            b[lane] = sample_range(&rng, tc->min_b, tc->max_b);
        }
        __m512 out_v = tc->vec(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
        float out[DAIE_VECTOR_SIZE];
        _mm512_storeu_ps(out, out_v);
        for (unsigned lane = 0; lane < DAIE_VECTOR_SIZE; ++lane) {
            update_stats(&stats, out[lane], tc->ref(a[lane], b[lane]));
        }
    }
    return stats;
}

int main(int argc, char **argv) {
    unsigned samples = DEFAULT_SAMPLES;
    unsigned bench_iters = DEFAULT_BENCH_ITERS;
    if (argc > 1) {
        samples = (unsigned)strtoul(argv[1], NULL, 0);
    }
    if (argc > 2) {
        bench_iters = (unsigned)strtoul(argv[2], NULL, 0);
    }
    samples = (samples + DAIE_VECTOR_SIZE - 1u) & ~(DAIE_VECTOR_SIZE - 1u);

    const unary_case_t unary_cases[] = {
        {"floor_avx512", wrap_floor, floorf, -1000.0f, 1000.0f, 1.25f},
        {"ceil_avx512", wrap_ceil, ceilf, -1000.0f, 1000.0f, 1.25f},
        {"round_avx512", wrap_round, ref_round_nearest_even, -1000.0f, 1000.0f, 1.25f},
        {"inv_avx512", wrap_inv, ref_inv, 0.5f, 2.0f, 1.25f},
        {"inv_avx512_unsafe", wrap_inv_unsafe, ref_inv, 0.5f, 2.0f, 1.25f},
        {"log2_avx512_unsafe", wrap_log2_unsafe, log2f, 0.5f, 4.0f, 1.25f},
        {"log2_avx512", wrap_log2, log2f, 0.5f, 4.0f, 1.25f},
        {"ln_avx512", wrap_ln, ref_ln, 0.5f, 4.0f, 1.25f},
        {"log10_avx512", wrap_log10, log10f, 0.5f, 4.0f, 1.25f},
        {"exp2_finite_core", wrap_exp2_core, exp2f, -10.0f, 10.0f, 0.125f},
        {"exp2_avx512_unsafe", wrap_exp2_unsafe, exp2f, -10.0f, 10.0f, 0.125f},
        {"exp2_avx512", wrap_exp2, exp2f, -10.0f, 10.0f, 0.125f},
        {"exp_avx512_unsafe", wrap_exp_unsafe, expf, -8.0f, 8.0f, 0.125f},
        {"exp_avx512", wrap_exp, expf, -8.0f, 8.0f, 0.125f},
        {"exp10_avx512", wrap_exp10, ref_exp10, -8.0f, 8.0f, 0.125f},
        {"sigmoid_unsafe", wrap_sigmoid, ref_sigmoid, -8.0f, 8.0f, 0.125f},
        {"softplus_unsafe", wrap_softplus, ref_softplus, -8.0f, 8.0f, 0.125f},
        {"elu_unsafe", wrap_elu, ref_elu, -8.0f, 8.0f, 0.125f},
        {"selu_unsafe", wrap_selu, ref_selu, -8.0f, 8.0f, 0.125f},
    };
    const binary_case_t binary_cases[] = {
        {"div_avx512_unsafe", wrap_div_unsafe, ref_div, 0.5f, 4.0f, 0.5f, 2.0f, 1.25f, 1.125f},
        {"div_avx512", wrap_div, ref_div, 0.5f, 4.0f, 0.5f, 2.0f, 1.25f, 1.125f},
        {"pow_avx512", wrap_pow, powf, 0.5f, 4.0f, -3.0f, 3.0f, 1.25f, 0.5f},
    };

    printf("Samples per function: %u lanes\n", samples);
    printf("Benchmark iterations: %u vector calls\n", bench_iters);
    printf("Vector lanes:         %u\n\n", DAIE_VECTOR_SIZE);
    printf("%-24s %12s %12s %12s %12s %12s %12s\n",
           "function", "ns/vector", "ns/lane", "exact_bits", "class_mis", "avg_ulp", "max_ulp");

    for (unsigned i = 0; i < sizeof(unary_cases) / sizeof(unary_cases[0]); ++i) {
        stats_t stats = accuracy_unary(&unary_cases[i], samples);
        double ns_per_vec = bench_unary(unary_cases[i].vec, unary_cases[i].bench_x, bench_iters);
        print_stats(unary_cases[i].name, &stats, ns_per_vec);
    }
    for (unsigned i = 0; i < sizeof(binary_cases) / sizeof(binary_cases[0]); ++i) {
        stats_t stats = accuracy_binary(&binary_cases[i], samples);
        double ns_per_vec = bench_binary(binary_cases[i].vec,
                                         binary_cases[i].bench_a,
                                         binary_cases[i].bench_b,
                                         bench_iters);
        print_stats(binary_cases[i].name, &stats, ns_per_vec);
    }

    return sink == bits_to_float(0xffffffffu);
}
