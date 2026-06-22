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
#define MAX_DAIE_VARIANTS 2

#if !defined(DAIE_PRECISION_NAME)
#define DAIE_PRECISION_NAME "fp32"
#endif

typedef __m512 (*exp_impl_t)(__m512);

typedef enum {
    VARIANT_SAFE = 0,
    VARIANT_UNSAFE = 1,
    VARIANT_BOTH = 2,
} impl_variant_t;

typedef struct {
    uint64_t element_pairs;
    uint64_t exact_bit_matches;
    uint64_t exact_value_matches;
    uint64_t finite_pairs;
    double abs_err_sum;
    double rel_err_sum;
    double max_abs_err;
    double max_rel_err;
    uint64_t ulp_sum;
    uint32_t max_ulp;
    uint32_t worst_trial_seed;
    int worst_index;
    float worst_input;
    float worst_daie;
    float worst_sleef;
    double sum_diff_max;
} stats_t;

typedef struct {
    const char *name;
    uint64_t trials;
    uint64_t elements;
    double elapsed_s;
    double checksum;
} throughput_t;

static inline uint32_t float_to_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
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

static __m512 daie_exp_safe(__m512 x) { return exp_avx512(x); }
static __m512 daie_exp_unsafe(__m512 x) { return exp_avx512_unsafe(x); }
static __m512 sleef_exp(__m512 x) {
#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u
    return Sleef_expf16_u10avx512f(x);
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u
    return Sleef_expf4_u10advsimd(x);
#else
    float in[VECTOR_SIZE];
    float out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (unsigned i = 0; i < VECTOR_SIZE; ++i) {
        out[i] = expf(in[i]);
    }
    return _mm512_loadu_ps(out);
#endif
}

static const char *variant_name(impl_variant_t v) {
    switch (v) {
    case VARIANT_SAFE: return "safe";
    case VARIANT_UNSAFE: return "unsafe";
    case VARIANT_BOTH: return "both";
    }
    return "unknown";
}

static const char *daie_label(impl_variant_t v) {
#if defined(DAIE_PRECISION_BF16)
    return v == VARIANT_SAFE ? "softmax[DAIE exp_neon_bf16]"
                             : "softmax[DAIE exp_neon_bf16_unsafe]";
#else
    return v == VARIANT_SAFE ? "softmax[DAIE exp_avx512]"
                             : "softmax[DAIE exp_avx512_unsafe]";
#endif
}

static const char *sleef_label(void) {
#if defined(DAIE_PRECISION_BF16)
    return "softmax[scalar expf rounded to bf16]";
#else
#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u
    return "softmax[Sleef_expf16_u10avx512f]";
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u
    return "softmax[Sleef_expf4_u10advsimd]";
#else
    return "softmax[scalar expf baseline]";
#endif
#endif
}

static exp_impl_t daie_exp_impl(impl_variant_t v) {
    return v == VARIANT_SAFE ? daie_exp_safe : daie_exp_unsafe;
}

/*
 * Stable softmax y_i = exp(x_i - max(x)) / sum_j exp(x_j - max(x)).
 *
 * Uses _mm512_loadu_ps / _mm512_storeu_ps + the supplied exp implementation
 * only — reductions and tail handling stay in scalar so the same source
 * builds against both the real AVX-512 intrinsics and the NEON shim layer.
 */
static void softmax_vec(const float *x, float *y, int n, exp_impl_t exp_impl) {
    float xmax = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > xmax) xmax = x[i];
    }

    float in_buf[VECTOR_SIZE] __attribute__((aligned(64)));
    float out_buf[VECTOR_SIZE] __attribute__((aligned(64)));
    double sum = 0.0;

    int i = 0;
    while (i < n) {
        int chunk = n - i;
        if (chunk > (int)VECTOR_SIZE) chunk = (int)VECTOR_SIZE;

        for (int k = 0; k < chunk; ++k) {
            in_buf[k] = x[i + k] - xmax;
        }
        for (int k = chunk; k < (int)VECTOR_SIZE; ++k) {
            in_buf[k] = -INFINITY; /* exp(-inf) = 0, contributes nothing */
        }

        __m512 vin = _mm512_loadu_ps(in_buf);
        __m512 vout = exp_impl(vin);
        _mm512_storeu_ps(out_buf, vout);

        for (int k = 0; k < chunk; ++k) {
            y[i + k] = out_buf[k];
            sum += (double)out_buf[k];
        }
        i += chunk;
    }

    float inv_sum = (float)(1.0 / sum);
    for (int j = 0; j < n; ++j) {
        y[j] *= inv_sum;
    }
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x ? x : 0x12345678u;
    return *state;
}

static float random_float(uint32_t *rng, float lo, float hi) {
    uint32_t r = xorshift32(rng);
    float u = (float)(r >> 8) / (float)(1u << 24);
    return lo + u * (hi - lo);
}

static void fill_input(float *x, int n, float lo, float hi, uint32_t *rng) {
    for (int i = 0; i < n; ++i) {
        x[i] = random_float(rng, lo, hi);
    }
}

static double elapsed_seconds(const struct timespec *a,
                              const struct timespec *b) {
    return (double)(b->tv_sec - a->tv_sec) +
           (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

static void update_stats_pair(stats_t *s,
                              uint32_t trial_seed,
                              int idx,
                              float input,
                              float daie_value,
                              float sleef_value) {
    s->element_pairs++;
    uint32_t db = float_to_bits(daie_value);
    uint32_t sb = float_to_bits(sleef_value);
    if (db == sb) s->exact_bit_matches++;
    if (daie_value == sleef_value) s->exact_value_matches++;
    if (!isfinite(daie_value) || !isfinite(sleef_value)) return;
    s->finite_pairs++;

    double abs_err = fabs((double)daie_value - (double)sleef_value);
    double denom = fabs((double)sleef_value);
    double rel_err = denom > 0.0 ? abs_err / denom : 0.0;
    s->abs_err_sum += abs_err;
    s->rel_err_sum += rel_err;
    if (abs_err > s->max_abs_err) s->max_abs_err = abs_err;
    if (rel_err > s->max_rel_err) s->max_rel_err = rel_err;

    uint32_t ulp = ulp_diff(daie_value, sleef_value);
    s->ulp_sum += ulp;
    if (ulp > s->max_ulp) {
        s->max_ulp = ulp;
        s->worst_trial_seed = trial_seed;
        s->worst_index = idx;
        s->worst_input = input;
        s->worst_daie = daie_value;
        s->worst_sleef = sleef_value;
    }
}

static void update_sum_diff(stats_t *s, double daie_sum, double sleef_sum) {
    double d = fabs(daie_sum - sleef_sum);
    if (d > s->sum_diff_max) s->sum_diff_max = d;
}

static void print_stats(const char *label, const stats_t *s) {
    printf("=== Accuracy: %s vs %s ===\n", label, sleef_label());
    printf("%-30s %" PRIu64 "\n", "Element pairs:", s->element_pairs);
    printf("%-30s %" PRIu64 "\n", "Exact bit matches:", s->exact_bit_matches);
    printf("%-30s %" PRIu64 "\n", "Exact value matches:", s->exact_value_matches);
    printf("%-30s %" PRIu64 "\n", "Finite pairs:", s->finite_pairs);
    double mean_abs = s->finite_pairs ? s->abs_err_sum / (double)s->finite_pairs : 0.0;
    double mean_rel = s->finite_pairs ? s->rel_err_sum / (double)s->finite_pairs : 0.0;
    double mean_ulp = s->finite_pairs ? (double)s->ulp_sum / (double)s->finite_pairs : 0.0;
    printf("%-30s %.6e\n", "Mean abs err:", mean_abs);
    printf("%-30s %.6e\n", "Max abs err:", s->max_abs_err);
    printf("%-30s %.6e\n", "Mean rel err:", mean_rel);
    printf("%-30s %.6e\n", "Max rel err:", s->max_rel_err);
    printf("%-30s %.6f\n", "Mean ULP:", mean_ulp);
    printf("%-30s %" PRIu32 "\n", "Max ULP:", s->max_ulp);
    printf("%-30s %.6e\n", "Max |sum(daie)-sum(sleef)|:", s->sum_diff_max);
    if (s->max_ulp > 0) {
        printf("Worst element (trial seed=0x%08" PRIx32 ", idx=%d):\n",
               s->worst_trial_seed, s->worst_index);
        printf("  input = % .9e\n", s->worst_input);
        printf("  daie  = % .9e\n", s->worst_daie);
        printf("  sleef = % .9e\n", s->worst_sleef);
    }
    printf("\n");
}

static void print_throughput(const throughput_t *t, int count) {
    printf("=== Throughput ===\n");
    printf("%-40s %12s %16s %16s %14s\n",
           "implementation", "seconds", "trials/s", "elements/s", "checksum");
    for (int i = 0; i < count; ++i) {
        double tps = t[i].elapsed_s > 0.0 ? (double)t[i].trials / t[i].elapsed_s : 0.0;
        double eps = t[i].elapsed_s > 0.0 ? (double)t[i].elements / t[i].elapsed_s : 0.0;
        printf("%-40s %12.6f %16.3f %16.3f %14.6e\n",
               t[i].name, t[i].elapsed_s, tps, eps, t[i].checksum);
    }
    printf("\n");
}

static void benchmark_impl(const char *name,
                           exp_impl_t impl,
                           const float *inputs,
                           float *outputs,
                           int n,
                           uint64_t trials,
                           throughput_t *out) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double checksum = 0.0;
    for (uint64_t i = 0; i < trials; ++i) {
        softmax_vec(inputs + i * (uint64_t)n, outputs, n, impl);
        for (int k = 0; k < n; ++k) {
            checksum += (double)outputs[k];
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    out->name = name;
    out->trials = trials;
    out->elements = trials * (uint64_t)n;
    out->elapsed_s = elapsed_seconds(&t0, &t1);
    out->checksum = checksum;
}

static int parse_variant(const char *name, impl_variant_t *out) {
    if (strcmp(name, "safe") == 0 || strcmp(name, "checked") == 0) {
        *out = VARIANT_SAFE; return 1;
    }
    if (strcmp(name, "unsafe") == 0 || strcmp(name, "fast") == 0) {
        *out = VARIANT_UNSAFE; return 1;
    }
    if (strcmp(name, "both") == 0) {
        *out = VARIANT_BOTH; return 1;
    }
    return 0;
}

static unsigned long long parse_ull(const char *s) {
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') {
        fprintf(stderr, "Invalid integer: '%s'\n", s);
        exit(2);
    }
    return v;
}

static double parse_double(const char *s) {
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0') {
        fprintf(stderr, "Invalid float: '%s'\n", s);
        exit(2);
    }
    return v;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [safe|unsafe|both] [options]\n"
            "\n"
            "Options:\n"
            "  --size N         Vector length per trial (default 1024).\n"
            "  --trials N       Number of random trials (default 200).\n"
            "  --lo X           Lower bound on random inputs (default -8.0).\n"
            "  --hi X           Upper bound on random inputs (default +8.0).\n"
            "  --seed S         32-bit RNG seed (default time-based).\n"
            "\n"
            "Compares stable softmax y_i = exp(x_i-max)/sum_j exp(x_j-max)\n"
            "built with DAIE exp_avx512 (safe/unsafe) against the SLEEF\n"
            "baseline (Sleef_expf16_u10avx512f when DAIE_ENABLE_SLEEF is set).\n",
            argv0);
}

int main(int argc, char **argv) {
    impl_variant_t requested = VARIANT_BOTH;
    int n = 1024;
    uint64_t trials = 200;
    double lo = -8.0;
    double hi = 8.0;
    uint32_t seed = 0;
    int seed_set = 0;
    int argi = 1;

    if (argi < argc && argv[argi][0] != '-' && parse_variant(argv[argi], &requested)) {
        argi++;
    }

    while (argi < argc) {
        if (strcmp(argv[argi], "-h") == 0 || strcmp(argv[argi], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[argi], "--size") == 0 && argi + 1 < argc) {
            n = (int)parse_ull(argv[argi + 1]);
            argi += 2; continue;
        }
        if (strcmp(argv[argi], "--trials") == 0 && argi + 1 < argc) {
            trials = parse_ull(argv[argi + 1]);
            argi += 2; continue;
        }
        if (strcmp(argv[argi], "--lo") == 0 && argi + 1 < argc) {
            lo = parse_double(argv[argi + 1]);
            argi += 2; continue;
        }
        if (strcmp(argv[argi], "--hi") == 0 && argi + 1 < argc) {
            hi = parse_double(argv[argi + 1]);
            argi += 2; continue;
        }
        if (strcmp(argv[argi], "--seed") == 0 && argi + 1 < argc) {
            seed = (uint32_t)parse_ull(argv[argi + 1]);
            seed_set = 1;
            argi += 2; continue;
        }
        fprintf(stderr, "Unknown option '%s'.\n", argv[argi]);
        print_usage(argv[0]);
        return 2;
    }

    if (n <= 0) {
        fprintf(stderr, "--size must be > 0\n");
        return 2;
    }
    if (trials == 0) {
        fprintf(stderr, "--trials must be > 0\n");
        return 2;
    }
    if (!(hi > lo)) {
        fprintf(stderr, "--hi must be greater than --lo\n");
        return 2;
    }
    if (!seed_set) {
        seed = (uint32_t)time(NULL) ^ (uint32_t)(uintptr_t)&seed;
        if (seed == 0) seed = 0xC0FFEEu;
    }

    impl_variant_t variants[2];
    int variant_count = 0;
    if (requested == VARIANT_BOTH) {
        variants[variant_count++] = VARIANT_SAFE;
        variants[variant_count++] = VARIANT_UNSAFE;
    } else {
        variants[variant_count++] = requested;
    }

    float *inputs = (float *)malloc((size_t)n * trials * sizeof(float));
    float *out_daie = (float *)malloc((size_t)n * sizeof(float));
    float *out_sleef = (float *)malloc((size_t)n * sizeof(float));
    uint32_t *trial_seeds = (uint32_t *)malloc(trials * sizeof(uint32_t));
    if (!inputs || !out_daie || !out_sleef || !trial_seeds) {
        fprintf(stderr, "Out of memory.\n");
        return 1;
    }

    uint32_t rng = seed;
    for (uint64_t i = 0; i < trials; ++i) {
        trial_seeds[i] = rng;
        fill_input(inputs + i * (uint64_t)n, n, (float)lo, (float)hi, &rng);
    }

    printf("Operation: vectorized stable softmax\n");
    printf("Vector length: %d\n", n);
    printf("Trials: %" PRIu64 "\n", trials);
    printf("Input range: [% .3f, % .3f]\n", lo, hi);
    printf("Seed: 0x%08" PRIx32 "\n", seed);
    printf("Variant: %s\n", variant_name(requested));
    printf("Precision: %s\n", DAIE_PRECISION_NAME);
    printf("Vector lanes: %u\n\n", (unsigned)VECTOR_SIZE);

    throughput_t throughputs[MAX_DAIE_VARIANTS + 1];
    int tput_count = 0;
    benchmark_impl(sleef_label(), sleef_exp, inputs, out_sleef, n, trials,
                   &throughputs[tput_count]);
    tput_count++;
    for (int v = 0; v < variant_count; ++v) {
        benchmark_impl(daie_label(variants[v]), daie_exp_impl(variants[v]),
                       inputs, out_daie, n, trials,
                       &throughputs[tput_count]);
        tput_count++;
    }
    print_throughput(throughputs, tput_count);

    stats_t stats[MAX_DAIE_VARIANTS];
    memset(stats, 0, sizeof(stats));

    for (uint64_t i = 0; i < trials; ++i) {
        const float *xin = inputs + i * (uint64_t)n;
        softmax_vec(xin, out_sleef, n, sleef_exp);
        double sleef_sum = 0.0;
        for (int k = 0; k < n; ++k) sleef_sum += (double)out_sleef[k];

        for (int v = 0; v < variant_count; ++v) {
            softmax_vec(xin, out_daie, n, daie_exp_impl(variants[v]));
            double daie_sum = 0.0;
            for (int k = 0; k < n; ++k) {
                update_stats_pair(&stats[v], trial_seeds[i], k, xin[k],
                                  out_daie[k], out_sleef[k]);
                daie_sum += (double)out_daie[k];
            }
            update_sum_diff(&stats[v], daie_sum, sleef_sum);
        }
    }

    for (int v = 0; v < variant_count; ++v) {
        print_stats(daie_label(variants[v]), &stats[v]);
    }

    free(inputs);
    free(out_daie);
    free(out_sleef);
    free(trial_seeds);
    return 0;
}
