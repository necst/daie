/*
 * softmax_test.c
 *
 * Single-invocation softmax accuracy + throughput harness.
 *
 * Reference: stable softmax built with scalar libm expf (rounded to bf16 in
 * bf16 builds) in fp64 accumulation.
 *
 * Candidates: stable softmax built with each DAIE exp variant (safe + unsafe)
 * plus SLEEF u35/u10 exponential candidates and Highway Exp/FastExp when available.
 *
 * Outputs:
 *   - results/softmax_entropy.csv: one row per (machine, isa, precision,
 *     workload=softmax, implementation, library, variant).
 *
 * CLI: softmax_test --csv softmax_entropy.csv [--size N] [--trials N]
 *      [--lo X] [--hi X] [--seed S] [--machine NAME]
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "DAIE.h"

#if defined(DAIE_ENABLE_SLEEF)
#include <sleef.h>
#endif

#if defined(DAIE_ENABLE_HIGHWAY)
#include "highway_wrap.h"
#endif

#define VECTOR_SIZE DAIE_VECTOR_SIZE

#if !defined(DAIE_PRECISION_NAME)
#define DAIE_PRECISION_NAME "fp32"
#endif

#if defined(DAIE_VECTOR_SIZE) && DAIE_VECTOR_SIZE == 4u
#define DAIE_ISA_NAME "neon"
#else
#define DAIE_ISA_NAME "avx512"
#endif

typedef __m512 (*exp_impl_t)(__m512);

typedef struct {
    const char *name;
    const char *library;   // "daie" | "sleef" | "libm"
    const char *variant;   // "safe" | "unsafe" | "u35" | "u10" | "reference"
    exp_impl_t impl;
} candidate_t;

typedef struct {
    uint64_t element_pairs;
    uint64_t exact_bit_matches;
    uint64_t finite_pairs;
    long double abs_err_sum;
    long double rel_err_sum;
    double max_abs_err;
    double max_rel_err;
    long double ulp_sum;
    uint32_t max_ulp;
    double sum_diff_max;
} stats_t;

typedef struct {
    double seconds;
    double checksum;
} timing_t;

/* ------------------------------------------------------------------ */
/* helpers                                                              */
/* ------------------------------------------------------------------ */

static inline uint32_t float_to_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}
static inline float bits_to_float(uint32_t b) {
    float v;
    memcpy(&v, &b, sizeof(v));
    return v;
}
static inline uint32_t round_fp32_to_bf16_bits(uint32_t bits) {
    uint32_t exp = bits & 0x7F800000u;
    if (exp == 0x7F800000u) {
        uint32_t mant = bits & 0x007FFFFFu;
        if (mant != 0) return (bits & 0xFFFF0000u) | 0x00400000u;
        return bits & 0xFFFF0000u;
    }
    uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return (bits + rounding_bias) & 0xFFFF0000u;
}
#if defined(DAIE_PRECISION_BF16)
static inline float round_fp32_to_bf16(float v) {
    return bits_to_float(round_fp32_to_bf16_bits(float_to_bits(v)));
}
#endif
static inline uint32_t float_to_ordered_uint(float value) {
    uint32_t bits = float_to_bits(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
static inline uint32_t ulp_diff_u32(float a, float b) {
    uint32_t oa = float_to_ordered_uint(a);
    uint32_t ob = float_to_ordered_uint(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}
static double elapsed_seconds(const struct timespec *a,
                              const struct timespec *b) {
    return (double)(b->tv_sec - a->tv_sec) +
           (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

/* ------------------------------------------------------------------ */
/* exp implementations                                                  */
/* ------------------------------------------------------------------ */

#if defined(DAIE_PRECISION_BF16)
#define DAIE_EXP_SAFE   exp_neon_bf16
#define DAIE_EXP_UNSAFE exp_neon_bf16_unsafe
#define DAIE_EXP_SAFE_NAME   "exp_neon_bf16"
#define DAIE_EXP_UNSAFE_NAME "exp_neon_bf16_unsafe"
#define REF_EXP_NAME "scalar expf rounded to bf16"
#else
#define DAIE_EXP_SAFE   daie_exp
#define DAIE_EXP_UNSAFE daie_exp_unsafe
#define DAIE_EXP_SAFE_NAME   "daie_exp"
#define DAIE_EXP_UNSAFE_NAME "daie_exp_unsafe"
#define REF_EXP_NAME "scalar expf"
#endif

/* The renamed externs already match exp_impl_t; no wrappers needed. */

static inline float ref_exp_scalar(float x) {
    float y = expf(x);
#if defined(DAIE_PRECISION_BF16)
    y = round_fp32_to_bf16(y);
#endif
    return y;
}
static __m512 ref_exp_vec(__m512 x) {
    float buf[VECTOR_SIZE];
    _mm512_storeu_ps(buf, x);
    for (unsigned i = 0; i < VECTOR_SIZE; ++i) buf[i] = ref_exp_scalar(buf[i]);
    return _mm512_loadu_ps(buf);
}

#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u && !defined(DAIE_PRECISION_BF16)
#define SLEEF_LOG2_E 1.44269504088896340736f
/* SLEEF exposes exp2f u35, not expf u35; compose exp(x) via exp2(x * log2(e)). */
static __m512 sleef_exp_u35(__m512 x) {
    return Sleef_exp2f16_u35avx512f(_mm512_mul_ps(x, _mm512_set1_ps(SLEEF_LOG2_E)));
}
static __m512 sleef_exp_u10(__m512 x) { return Sleef_expf16_u10avx512f(x); }
#define DAIE_HAS_SLEEF 1
#define SLEEF_EXP_U35_NAME "Sleef_exp2f16_u35avx512f_log2e"
#define SLEEF_EXP_U10_NAME "Sleef_expf16_u10avx512f"
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u && !defined(DAIE_PRECISION_BF16)
#define SLEEF_LOG2_E 1.44269504088896340736f
static __m512 sleef_exp_u35(__m512 x) {
    return Sleef_exp2f4_u35advsimd(_mm512_mul_ps(x, _mm512_set1_ps(SLEEF_LOG2_E)));
}
static __m512 sleef_exp_u10(__m512 x) { return Sleef_expf4_u10advsimd(x); }
#define DAIE_HAS_SLEEF 1
#define SLEEF_EXP_U35_NAME "Sleef_exp2f4_u35advsimd_log2e"
#define SLEEF_EXP_U10_NAME "Sleef_expf4_u10advsimd"
#endif

#if defined(DAIE_ENABLE_HIGHWAY) && !defined(DAIE_PRECISION_BF16)
DAIE_HWY_DECLARE_ADAPTER(hwy_exp_safe_vec, hwy_exp_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_exp_fast_vec, hwy_fastexp_f32)
#define DAIE_HAS_HIGHWAY 1
#define HWY_EXP_SAFE_NAME "hwy::Exp"
#define HWY_EXP_FAST_NAME "hwy::FastExp"
#endif

static int build_candidates(candidate_t *out) {
    int n = 0;
    out[n++] = (candidate_t){REF_EXP_NAME,        "libm",  "reference", ref_exp_vec};
    out[n++] = (candidate_t){DAIE_EXP_SAFE_NAME,  "daie",  "safe",      DAIE_EXP_SAFE};
    out[n++] = (candidate_t){DAIE_EXP_UNSAFE_NAME,"daie",  "unsafe",    DAIE_EXP_UNSAFE};
#if defined(DAIE_HAS_SLEEF)
    out[n++] = (candidate_t){SLEEF_EXP_U35_NAME, "sleef", "u35", sleef_exp_u35};
    out[n++] = (candidate_t){SLEEF_EXP_U10_NAME, "sleef", "u10", sleef_exp_u10};
#endif
#if defined(DAIE_HAS_HIGHWAY)
    out[n++] = (candidate_t){HWY_EXP_SAFE_NAME, "highway", "accurate", hwy_exp_safe_vec};
    out[n++] = (candidate_t){HWY_EXP_FAST_NAME, "highway", "fast",     hwy_exp_fast_vec};
#endif
    return n;
}

/* ------------------------------------------------------------------ */
/* Stable softmax                                                       */
/* ------------------------------------------------------------------ */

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
        for (int k = 0; k < chunk; ++k) in_buf[k] = x[i + k] - xmax;
        for (int k = chunk; k < (int)VECTOR_SIZE; ++k) in_buf[k] = -INFINITY;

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
    for (int j = 0; j < n; ++j) y[j] *= inv_sum;
}

/* ------------------------------------------------------------------ */
/* RNG                                                                  */
/* ------------------------------------------------------------------ */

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

/* ------------------------------------------------------------------ */
/* Throughput + accuracy passes                                         */
/* ------------------------------------------------------------------ */

static timing_t bench_softmax(exp_impl_t impl,
                              const float *inputs,
                              float *out,
                              int n,
                              uint64_t trials) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double checksum = 0.0;
    for (uint64_t i = 0; i < trials; ++i) {
        softmax_vec(inputs + i * (uint64_t)n, out, n, impl);
        for (int k = 0; k < n; ++k) checksum += (double)out[k];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    timing_t t = { elapsed_seconds(&t0, &t1), checksum };
    return t;
}

static void update_pair(stats_t *s, float cand, float ref) {
    s->element_pairs++;
    if (float_to_bits(cand) == float_to_bits(ref)) s->exact_bit_matches++;
    if (!isfinite(cand) || !isfinite(ref)) return;
    s->finite_pairs++;
    double abs_err = fabs((double)cand - (double)ref);
    double denom = fabs((double)ref);
    double rel_err = denom > 0.0 ? abs_err / denom : 0.0;
    s->abs_err_sum += abs_err;
    s->rel_err_sum += rel_err;
    if (abs_err > s->max_abs_err) s->max_abs_err = abs_err;
    if (rel_err > s->max_rel_err) s->max_rel_err = rel_err;
    uint32_t ulp = ulp_diff_u32(cand, ref);
    s->ulp_sum += (long double)ulp;
    if (ulp > s->max_ulp) s->max_ulp = ulp;
}

/* ------------------------------------------------------------------ */
/* CSV                                                                  */
/* ------------------------------------------------------------------ */

static const char *resolve_machine(const char *override) {
    static char buf[256];
    if (override && *override) return override;
    const char *env = getenv("DAIE_MACHINE");
    if (env && *env) {
        snprintf(buf, sizeof(buf), "%s", env);
        return buf;
    }
    if (gethostname(buf, sizeof(buf)) != 0) {
        snprintf(buf, sizeof(buf), "%s", "unknown");
        return buf;
    }
    buf[sizeof(buf) - 1] = '\0';
    for (char *p = buf; *p; ++p) {
        if (*p == '.') { *p = '\0'; break; }
    }
    return buf;
}

static const char *SOFTMAX_HEADER =
    "machine,isa,precision,vector_lanes,workload,vector_size,trials,seed,"
    "implementation,library,variant,seconds,throughput_elements_per_s,"
    "element_pairs,exact_bit_matches,finite_pairs,"
    "mean_abs_err,max_abs_err,mean_rel_err,max_rel_err,mean_ulp,max_ulp,"
    "max_sum_diff,checksum";

static int csv_open_or_create(const char *path, const char *header) {
    FILE *probe = fopen(path, "r");
    int needs_header = (probe == NULL);
    if (probe) {
        int c = fgetc(probe);
        if (c == EOF) needs_header = 1;
        fclose(probe);
    }
    FILE *out = fopen(path, "a");
    if (!out) {
        fprintf(stderr, "ERROR: cannot open %s for append: %s\n", path, strerror(errno));
        return -1;
    }
    if (needs_header) fprintf(out, "%s\n", header);
    fclose(out);
    return 0;
}

static void append_row(const char *path,
                       const char *machine,
                       int vector_size,
                       uint64_t trials,
                       uint32_t seed,
                       const candidate_t *cand,
                       const timing_t *tm,
                       const stats_t *s,
                       double sum_diff_max) {
    FILE *out = fopen(path, "a");
    if (!out) return;
    double tput = tm->seconds > 0.0
        ? ((double)trials * (double)vector_size) / tm->seconds : 0.0;
    double mean_abs = s->finite_pairs ? (double)(s->abs_err_sum / (long double)s->finite_pairs) : 0.0;
    double mean_rel = s->finite_pairs ? (double)(s->rel_err_sum / (long double)s->finite_pairs) : 0.0;
    double mean_ulp = s->finite_pairs ? (double)(s->ulp_sum / (long double)s->finite_pairs) : 0.0;
    fprintf(out,
            "%s,%s,%s,%u,softmax,%d,%" PRIu64 ",0x%08" PRIx32 ","
            "%s,%s,%s,%.6f,%.3f,"
            "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
            "%.6e,%.6e,%.6e,%.6e,%.6f,%" PRIu32 ","
            "%.6e,%.6e\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME, (unsigned)VECTOR_SIZE,
            vector_size, trials, seed,
            cand->name, cand->library, cand->variant,
            tm->seconds, tput,
            s->element_pairs, s->exact_bit_matches, s->finite_pairs,
            mean_abs, s->max_abs_err, mean_rel, s->max_rel_err, mean_ulp, s->max_ulp,
            sum_diff_max, tm->checksum);
    fclose(out);
}

/* ------------------------------------------------------------------ */
/* main                                                                 */
/* ------------------------------------------------------------------ */

static unsigned long long parse_ull(const char *s) {
    errno = 0; char *end = NULL;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') {
        fprintf(stderr, "Invalid integer: '%s'\n", s); exit(2);
    }
    return v;
}
static double parse_double(const char *s) {
    errno = 0; char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0') {
        fprintf(stderr, "Invalid float: '%s'\n", s); exit(2);
    }
    return v;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--csv softmax_entropy.csv] [--size N] [--trials N]\n"
            "          [--lo X] [--hi X] [--seed S] [--machine NAME]\n",
            argv0);
}

int main(int argc, char **argv) {
    const char *csv_path = "results/softmax_entropy.csv";
    const char *machine_override = NULL;
    int n = 1024;
    uint64_t trials = 200;
    double lo = -8.0, hi = 8.0;
    uint32_t seed = 0; int seed_set = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            print_usage(argv[0]); return 0;
        }
        if (!strcmp(argv[i], "--csv") && i + 1 < argc) { csv_path = argv[++i]; continue; }
        if (!strcmp(argv[i], "--machine") && i + 1 < argc) { machine_override = argv[++i]; continue; }
        if (!strcmp(argv[i], "--size") && i + 1 < argc) { n = (int)parse_ull(argv[++i]); continue; }
        if (!strcmp(argv[i], "--trials") && i + 1 < argc) { trials = parse_ull(argv[++i]); continue; }
        if (!strcmp(argv[i], "--lo") && i + 1 < argc) { lo = parse_double(argv[++i]); continue; }
        if (!strcmp(argv[i], "--hi") && i + 1 < argc) { hi = parse_double(argv[++i]); continue; }
        if (!strcmp(argv[i], "--seed") && i + 1 < argc) { seed = (uint32_t)parse_ull(argv[++i]); seed_set = 1; continue; }
        fprintf(stderr, "Unknown arg: %s\n", argv[i]);
        print_usage(argv[0]); return 2;
    }
    if (n <= 0 || trials == 0 || !(hi > lo)) {
        fprintf(stderr, "Invalid --size / --trials / --lo / --hi\n"); return 2;
    }
    if (!seed_set) {
        seed = (uint32_t)time(NULL) ^ (uint32_t)(uintptr_t)&seed;
        if (seed == 0) seed = 0xC0FFEEu;
    }

    const char *machine = resolve_machine(machine_override);
    if (csv_open_or_create(csv_path, SOFTMAX_HEADER) != 0) return 1;

    candidate_t cands[8];
    int nc = build_candidates(cands);

    float *inputs = malloc((size_t)n * trials * sizeof(float));
    float *out_cand = malloc((size_t)n * sizeof(float));
    float *out_ref  = malloc((size_t)n * sizeof(float));
    if (!inputs || !out_cand || !out_ref) {
        fprintf(stderr, "Out of memory.\n"); return 1;
    }
    uint32_t rng = seed;
    for (uint64_t i = 0; i < trials; ++i) {
        for (int j = 0; j < n; ++j) inputs[i * n + j] = random_float(&rng, (float)lo, (float)hi);
    }

    fprintf(stderr,
            "[softmax_test] machine=%s isa=%s precision=%s lanes=%u size=%d trials=%" PRIu64 " seed=0x%08x\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME, (unsigned)VECTOR_SIZE,
            n, trials, seed);

    /* Phase 1: throughput per candidate. */
    timing_t tims[8];
    for (int c = 0; c < nc; ++c) {
        tims[c] = bench_softmax(cands[c].impl, inputs, out_cand, n, trials);
        fprintf(stderr, "  %-40s %8.3fs %12.0f elem/s\n",
                cands[c].name, tims[c].seconds,
                ((double)trials * n) / tims[c].seconds);
    }

    /* Phase 2: accuracy of each candidate vs reference (cands[0]). */
    stats_t stats[8]; memset(stats, 0, sizeof(stats));
    double sum_diff_max[8] = {0};
    for (uint64_t i = 0; i < trials; ++i) {
        const float *xin = inputs + i * (uint64_t)n;
        softmax_vec(xin, out_ref, n, cands[0].impl);
        double ref_sum = 0.0;
        for (int k = 0; k < n; ++k) ref_sum += (double)out_ref[k];
        for (int c = 1; c < nc; ++c) {
            softmax_vec(xin, out_cand, n, cands[c].impl);
            double cand_sum = 0.0;
            for (int k = 0; k < n; ++k) {
                update_pair(&stats[c], out_cand[k], out_ref[k]);
                cand_sum += (double)out_cand[k];
            }
            double d = fabs(cand_sum - ref_sum);
            if (d > sum_diff_max[c]) sum_diff_max[c] = d;
        }
    }

    /* Reference: write a row too (timing only, zero error vs itself). */
    append_row(csv_path, machine, n, trials, seed, &cands[0], &tims[0], &stats[0], 0.0);
    for (int c = 1; c < nc; ++c) {
        append_row(csv_path, machine, n, trials, seed, &cands[c], &tims[c], &stats[c], sum_diff_max[c]);
        fprintf(stderr, "  acc %-40s max_ulp=%-10" PRIu32 " mean_ulp=%.6f max_abs=%.3e max_rel=%.3e\n",
                cands[c].name, stats[c].max_ulp,
                stats[c].finite_pairs ? (double)(stats[c].ulp_sum / (long double)stats[c].finite_pairs) : 0.0,
                stats[c].max_abs_err, stats[c].max_rel_err);
    }

    fprintf(stderr, "\nWrote: %s\n", csv_path);
    free(inputs); free(out_cand); free(out_ref);
    return 0;
}
