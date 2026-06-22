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
#define MAX_REFERENCES 2

#if !defined(DAIE_PRECISION_NAME)
#define DAIE_PRECISION_NAME "fp32"
#endif

typedef __m512 (*log2_impl_t)(__m512);

typedef enum {
    VARIANT_SAFE = 0,
    VARIANT_UNSAFE = 1,
    VARIANT_BOTH = 2,
} impl_variant_t;

typedef struct {
    uint64_t trials;
    uint64_t exact_matches;
    uint64_t finite_pairs;
    double abs_err_sum;
    double rel_err_sum;
    double max_abs_err;
    double max_rel_err;
    uint64_t ulp_sum;
    uint32_t max_ulp;
    uint32_t worst_seed;
    float worst_daie;
    float worst_sleef;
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

static __m512 daie_log2_safe(__m512 x) { return log2_avx512(x); }
static __m512 daie_log2_unsafe(__m512 x) { return log2_avx512_unsafe(x); }
static __m512 reference_log2_u35(__m512 x) {
#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u
    return Sleef_log2f16_u35avx512f(x);
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u
    return Sleef_log2f4_u35advsimd(x);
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

static __m512 reference_log2_u10(__m512 x) {
#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u
    return Sleef_log2f16_u10avx512f(x);
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u
    return Sleef_log2f4_u10advsimd(x);
#else
    return reference_log2_u35(x);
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
    return v == VARIANT_SAFE ? "entropy[DAIE log2_neon_bf16]"
                             : "entropy[DAIE log2_neon_bf16_unsafe]";
#else
    return v == VARIANT_SAFE ? "entropy[DAIE log2_avx512]"
                             : "entropy[DAIE log2_avx512_unsafe]";
#endif
}

static int reference_count(void) {
#if defined(DAIE_ENABLE_SLEEF) && !defined(DAIE_PRECISION_BF16)
    return 2;
#else
    return 1;
#endif
}

static log2_impl_t reference_impl(int reference) {
    return reference == 0 ? reference_log2_u35 : reference_log2_u10;
}

static const char *reference_label(int reference) {
#if defined(DAIE_PRECISION_BF16)
    (void)reference;
    return "entropy[scalar log2f rounded to bf16]";
#else
#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u
    return reference == 0 ? "entropy[Sleef_log2f16_u35avx512f]"
                          : "entropy[Sleef_log2f16_u10avx512f]";
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u
    return reference == 0 ? "entropy[Sleef_log2f4_u35advsimd]"
                          : "entropy[Sleef_log2f4_u10advsimd]";
#else
    (void)reference;
    return "entropy[scalar log2f baseline]";
#endif
#endif
}

static log2_impl_t daie_log2_impl(impl_variant_t v) {
    return v == VARIANT_SAFE ? daie_log2_safe : daie_log2_unsafe;
}

/*
 * Vectorized Shannon entropy H = -sum_i p_i * log2(p_i).
 *
 * Probabilities below `floor_prob` (and zero counts) are dropped from the
 * sum so that the chosen log2 implementation never sees an input outside
 * [floor_prob, 1.0]. Reductions and tail handling are done in scalar to
 * keep the code portable across the AVX-512 and NEON shim layers.
 */
static float entropy_vec(const uint32_t *histogram,
                         int histo_len,
                         uint32_t img_size,
                         log2_impl_t log2_impl) {
    const float inv_img_size = 1.0f / (float)img_size;
    double acc = 0.0;

    float p_buf[VECTOR_SIZE] __attribute__((aligned(64)));
    float log_buf[VECTOR_SIZE] __attribute__((aligned(64)));

    int i = 0;
    while (i < histo_len) {
        int chunk = histo_len - i;
        if (chunk > (int)VECTOR_SIZE) chunk = (int)VECTOR_SIZE;

        for (int k = 0; k < chunk; ++k) {
            uint32_t c = histogram[i + k];
            p_buf[k] = (c == 0u) ? 1.0f : ((float)c * inv_img_size);
        }
        for (int k = chunk; k < (int)VECTOR_SIZE; ++k) {
            p_buf[k] = 1.0f; /* log2(1)=0, contributes nothing */
        }

        __m512 vp = _mm512_loadu_ps(p_buf);
        __m512 vlog = log2_impl(vp);
        _mm512_storeu_ps(log_buf, vlog);

        for (int k = 0; k < chunk; ++k) {
            uint32_t c = histogram[i + k];
            if (c == 0u) continue;
            acc -= (double)p_buf[k] * (double)log_buf[k];
        }

        i += chunk;
    }

    return (float)acc;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x ? x : 0x12345678u;
    return *state;
}

static void fill_histogram(uint32_t *histogram,
                           int histo_len,
                           uint32_t max_count,
                           uint32_t *rng_state,
                           uint64_t *out_img_size) {
    uint64_t total = 0;
    for (int i = 0; i < histo_len; ++i) {
        uint32_t r = xorshift32(rng_state);
        uint32_t c = (max_count == 0) ? 0u : (r % (max_count + 1u));
        histogram[i] = c;
        total += c;
    }
    if (total == 0) {
        histogram[0] = 1;
        total = 1;
    }
    *out_img_size = total;
}

static double elapsed_seconds(const struct timespec *a,
                              const struct timespec *b) {
    return (double)(b->tv_sec - a->tv_sec) +
           (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

static void update_stats(stats_t *s,
                         uint32_t trial_seed,
                         float daie_value,
                         float reference_value) {
    s->trials++;
    if (float_to_bits(daie_value) == float_to_bits(reference_value)) {
        s->exact_matches++;
    }
    if (!isfinite(daie_value) || !isfinite(reference_value)) {
        return;
    }
    s->finite_pairs++;
    double abs_err = fabs((double)daie_value - (double)reference_value);
    double denom = fabs((double)reference_value);
    double rel_err = denom > 0.0 ? abs_err / denom : 0.0;
    s->abs_err_sum += abs_err;
    s->rel_err_sum += rel_err;
    if (abs_err > s->max_abs_err) s->max_abs_err = abs_err;
    if (rel_err > s->max_rel_err) s->max_rel_err = rel_err;

    uint32_t ulp = ulp_diff(daie_value, reference_value);
    s->ulp_sum += ulp;
    if (ulp > s->max_ulp) {
        s->max_ulp = ulp;
        s->worst_seed = trial_seed;
        s->worst_daie = daie_value;
        s->worst_sleef = reference_value;
    }
}

static void print_stats(const char *label,
                        const char *reference,
                        const stats_t *s) {
    printf("=== Accuracy: %s vs %s ===\n", label, reference);
    printf("%-30s %" PRIu64 "\n", "Trials:", s->trials);
    printf("%-30s %" PRIu64 "\n", "Exact bit matches:", s->exact_matches);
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
    if (s->max_ulp > 0) {
        printf("Worst case (seed=0x%08" PRIx32 "):\n", s->worst_seed);
        printf("  daie      = % .9e\n", s->worst_daie);
        printf("  reference = % .9e\n", s->worst_sleef);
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
                           log2_impl_t impl,
                           const uint32_t *histograms,
                           const uint64_t *img_sizes,
                           int histo_len,
                           uint64_t trials,
                           throughput_t *out) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double checksum = 0.0;
    for (uint64_t i = 0; i < trials; ++i) {
        float e = entropy_vec(histograms + i * (uint64_t)histo_len, histo_len,
                              (uint32_t)img_sizes[i], impl);
        checksum += (double)e;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    out->name = name;
    out->trials = trials;
    out->elements = trials * (uint64_t)histo_len;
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

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [safe|unsafe|both] [options]\n"
            "\n"
            "Options:\n"
            "  --size N            Histogram length (default 1024).\n"
            "  --trials N          Number of random histograms (default 1000).\n"
            "  --max-count N       Per-bin upper bound (default 4096).\n"
            "  --seed S            32-bit RNG seed (default time-based).\n"
            "\n"
            "Compares vectorized Shannon entropy H = -sum p*log2(p) computed\n"
            "with DAIE log2_avx512 (safe/unsafe) against the SLEEF u35 and u10\n"
            "baselines when DAIE_ENABLE_SLEEF is set.\n",
            argv0);
}

int main(int argc, char **argv) {
    impl_variant_t requested = VARIANT_BOTH;
    int histo_len = 1024;
    uint64_t trials = 1000;
    uint32_t max_count = 4096;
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
            histo_len = (int)parse_ull(argv[argi + 1]);
            argi += 2; continue;
        }
        if (strcmp(argv[argi], "--trials") == 0 && argi + 1 < argc) {
            trials = parse_ull(argv[argi + 1]);
            argi += 2; continue;
        }
        if (strcmp(argv[argi], "--max-count") == 0 && argi + 1 < argc) {
            max_count = (uint32_t)parse_ull(argv[argi + 1]);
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

    if (histo_len <= 0) {
        fprintf(stderr, "--size must be > 0\n");
        return 2;
    }
    if (trials == 0) {
        fprintf(stderr, "--trials must be > 0\n");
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

    uint32_t *histograms = (uint32_t *)malloc((size_t)histo_len * trials * sizeof(uint32_t));
    uint64_t *img_sizes = (uint64_t *)malloc(trials * sizeof(uint64_t));
    uint32_t *trial_seeds = (uint32_t *)malloc(trials * sizeof(uint32_t));
    if (!histograms || !img_sizes || !trial_seeds) {
        fprintf(stderr, "Out of memory.\n");
        return 1;
    }

    uint32_t rng = seed;
    for (uint64_t i = 0; i < trials; ++i) {
        trial_seeds[i] = rng;
        fill_histogram(histograms + i * (uint64_t)histo_len, histo_len, max_count,
                       &rng, &img_sizes[i]);
    }

    printf("Operation: vectorized Shannon entropy\n");
    printf("Histogram length: %d\n", histo_len);
    printf("Trials: %" PRIu64 "\n", trials);
    printf("Max bin count: %" PRIu32 "\n", max_count);
    printf("Seed: 0x%08" PRIx32 "\n", seed);
    printf("Variant: %s\n", variant_name(requested));
    printf("Precision: %s\n", DAIE_PRECISION_NAME);
    printf("Vector lanes: %u\n\n", (unsigned)VECTOR_SIZE);

    int references = reference_count();
    throughput_t throughputs[MAX_DAIE_VARIANTS + MAX_REFERENCES];
    int tput_count = 0;
    for (int r = 0; r < references; ++r) {
        benchmark_impl(reference_label(r), reference_impl(r), histograms,
                       img_sizes, histo_len, trials, &throughputs[tput_count]);
        tput_count++;
    }
    for (int v = 0; v < variant_count; ++v) {
        benchmark_impl(daie_label(variants[v]), daie_log2_impl(variants[v]),
                       histograms, img_sizes, histo_len, trials,
                       &throughputs[tput_count]);
        tput_count++;
    }
    print_throughput(throughputs, tput_count);

    stats_t stats[MAX_DAIE_VARIANTS][MAX_REFERENCES];
    memset(stats, 0, sizeof(stats));

    for (uint64_t i = 0; i < trials; ++i) {
        const uint32_t *h = histograms + i * (uint64_t)histo_len;
        uint32_t img_size = (uint32_t)img_sizes[i];
        for (int v = 0; v < variant_count; ++v) {
            float daie_e = entropy_vec(h, histo_len, img_size,
                                       daie_log2_impl(variants[v]));
            for (int r = 0; r < references; ++r) {
                float reference_e = entropy_vec(h, histo_len, img_size,
                                                reference_impl(r));
                update_stats(&stats[v][r], trial_seeds[i], daie_e,
                             reference_e);
            }
        }
    }

    for (int v = 0; v < variant_count; ++v) {
        for (int r = 0; r < references; ++r) {
            print_stats(daie_label(variants[v]), reference_label(r),
                        &stats[v][r]);
        }
    }

    free(histograms);
    free(img_sizes);
    free(trial_seeds);
    return 0;
}
