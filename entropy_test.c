/*
 * entropy_test.c
 *
 * Single-invocation Shannon-entropy accuracy + throughput harness.
 *
 * Reference: H = -sum_i p_i * log2(p_i) computed with scalar libm log2f
 * (rounded to bf16 in bf16 builds) in fp64 accumulation.
 *
 * Candidates: DAIE log2 (safe + unsafe) and SLEEF log2 (u35, u10) when
 * available at the active vector width.
 *
 * Output: results/softmax_entropy.csv with workload=entropy.
 *
 * CLI: entropy_test --csv softmax_entropy.csv [--size N] [--trials N]
 *      [--max-count N] [--seed S] [--machine NAME]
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

typedef __m512 (*log2_impl_t)(__m512);

typedef struct {
    const char *name;
    const char *library;
    const char *variant;
    log2_impl_t impl;
} candidate_t;

typedef struct {
    uint64_t trial_pairs;
    uint64_t exact_bit_matches;
    uint64_t finite_pairs;
    long double abs_err_sum;
    long double rel_err_sum;
    double max_abs_err;
    double max_rel_err;
    long double ulp_sum;
    uint32_t max_ulp;
} stats_t;

typedef struct {
    double seconds;
    double checksum;
} timing_t;

/* ------------------------------------------------------------------ */
/* helpers                                                              */
/* ------------------------------------------------------------------ */

static inline uint32_t float_to_bits(float v) {
    uint32_t b; memcpy(&b, &v, sizeof(b)); return b;
}
static inline float bits_to_float(uint32_t b) {
    float v; memcpy(&v, &b, sizeof(v)); return v;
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
/* log2 implementations                                                 */
/* ------------------------------------------------------------------ */

#if defined(DAIE_PRECISION_BF16)
#define DAIE_LOG2_SAFE   log2_neon_bf16
#define DAIE_LOG2_UNSAFE log2_neon_bf16_unsafe
#define DAIE_LOG2_SAFE_NAME   "log2_neon_bf16"
#define DAIE_LOG2_UNSAFE_NAME "log2_neon_bf16_unsafe"
#define REF_LOG2_NAME "scalar log2f rounded to bf16"
#else
#define DAIE_LOG2_SAFE   daie_log2
#define DAIE_LOG2_UNSAFE daie_log2_unsafe
#define DAIE_LOG2_SAFE_NAME   "daie_log2"
#define DAIE_LOG2_UNSAFE_NAME "daie_log2_unsafe"
#define REF_LOG2_NAME "scalar log2f"
#endif

/* The renamed externs already match log2_impl_t; no wrappers needed. */

static inline float ref_log2_scalar(float x) {
    float y = log2f(x);
#if defined(DAIE_PRECISION_BF16)
    y = round_fp32_to_bf16(y);
#endif
    return y;
}
static __m512 ref_log2_vec(__m512 x) {
    float buf[VECTOR_SIZE];
    _mm512_storeu_ps(buf, x);
    for (unsigned i = 0; i < VECTOR_SIZE; ++i) buf[i] = ref_log2_scalar(buf[i]);
    return _mm512_loadu_ps(buf);
}

#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u && !defined(DAIE_PRECISION_BF16)
static __m512 sleef_log2_u35(__m512 x) { return Sleef_log2f16_u35avx512f(x); }
static __m512 sleef_log2_u10(__m512 x) { return Sleef_log2f16_u10avx512f(x); }
#define DAIE_HAS_SLEEF 1
#define SLEEF_LOG2_U35_NAME "Sleef_log2f16_u35avx512f"
#define SLEEF_LOG2_U10_NAME "Sleef_log2f16_u10avx512f"
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u && !defined(DAIE_PRECISION_BF16)
static __m512 sleef_log2_u35(__m512 x) { return Sleef_log2f4_u35advsimd(x); }
static __m512 sleef_log2_u10(__m512 x) { return Sleef_log2f4_u10advsimd(x); }
#define DAIE_HAS_SLEEF 1
#define SLEEF_LOG2_U35_NAME "Sleef_log2f4_u35advsimd"
#define SLEEF_LOG2_U10_NAME "Sleef_log2f4_u10advsimd"
#endif

#if defined(DAIE_ENABLE_HIGHWAY) && !defined(DAIE_PRECISION_BF16)
DAIE_HWY_DECLARE_ADAPTER(hwy_log2_safe_vec, hwy_log2_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_log2_fast_vec, hwy_fastlog2_f32)
#define DAIE_HAS_HIGHWAY 1
#define HWY_LOG2_SAFE_NAME "hwy::Log2"
#define HWY_LOG2_FAST_NAME "hwy::FastLog2"
#endif

static int build_candidates(candidate_t *out) {
    int n = 0;
    out[n++] = (candidate_t){REF_LOG2_NAME,        "libm",  "reference", ref_log2_vec};
    out[n++] = (candidate_t){DAIE_LOG2_SAFE_NAME,  "daie",  "safe",      DAIE_LOG2_SAFE};
    out[n++] = (candidate_t){DAIE_LOG2_UNSAFE_NAME,"daie",  "unsafe",    DAIE_LOG2_UNSAFE};
#if defined(DAIE_HAS_SLEEF)
    out[n++] = (candidate_t){SLEEF_LOG2_U35_NAME, "sleef", "u35", sleef_log2_u35};
    out[n++] = (candidate_t){SLEEF_LOG2_U10_NAME, "sleef", "u10", sleef_log2_u10};
#endif
#if defined(DAIE_HAS_HIGHWAY)
    out[n++] = (candidate_t){HWY_LOG2_SAFE_NAME, "highway", "accurate", hwy_log2_safe_vec};
    out[n++] = (candidate_t){HWY_LOG2_FAST_NAME, "highway", "fast",     hwy_log2_fast_vec};
#endif
    return n;
}

/* ------------------------------------------------------------------ */
/* Entropy                                                              */
/* ------------------------------------------------------------------ */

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
        for (int k = chunk; k < (int)VECTOR_SIZE; ++k) p_buf[k] = 1.0f;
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

/* ------------------------------------------------------------------ */
/* RNG / fill                                                           */
/* ------------------------------------------------------------------ */

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x ? x : 0x12345678u;
    return *state;
}
static void fill_histogram(uint32_t *histo, int n, uint32_t max_count,
                           uint32_t *rng, uint64_t *out_total) {
    uint64_t total = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t r = xorshift32(rng);
        uint32_t c = (max_count == 0) ? 0u : (r % (max_count + 1u));
        histo[i] = c; total += c;
    }
    if (total == 0) { histo[0] = 1; total = 1; }
    *out_total = total;
}

/* ------------------------------------------------------------------ */
/* CSV / passes                                                         */
/* ------------------------------------------------------------------ */

static const char *resolve_machine(const char *override) {
    static char buf[256];
    if (override && *override) return override;
    const char *env = getenv("DAIE_MACHINE");
    if (env && *env) { snprintf(buf, sizeof(buf), "%s", env); return buf; }
    if (gethostname(buf, sizeof(buf)) != 0) { snprintf(buf, sizeof(buf), "%s", "unknown"); return buf; }
    buf[sizeof(buf) - 1] = '\0';
    for (char *p = buf; *p; ++p) if (*p == '.') { *p = '\0'; break; }
    return buf;
}

static const char *ENT_HEADER =
    "machine,isa,precision,vector_lanes,workload,vector_size,trials,seed,"
    "implementation,library,variant,seconds,throughput_elements_per_s,"
    "trial_pairs,exact_bit_matches,finite_pairs,"
    "mean_abs_err,max_abs_err,mean_rel_err,max_rel_err,mean_ulp,max_ulp,"
    "checksum";

static int csv_open_or_create(const char *path, const char *header) {
    FILE *probe = fopen(path, "r");
    int needs_header = (probe == NULL);
    if (probe) { int c = fgetc(probe); if (c == EOF) needs_header = 1; fclose(probe); }
    FILE *out = fopen(path, "a");
    if (!out) {
        fprintf(stderr, "ERROR: cannot open %s for append: %s\n", path, strerror(errno));
        return -1;
    }
    if (needs_header) fprintf(out, "%s\n", header);
    fclose(out);
    return 0;
}

static timing_t bench_entropy(log2_impl_t impl,
                              const uint32_t *histos,
                              const uint64_t *totals,
                              int n, uint64_t trials) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double checksum = 0.0;
    for (uint64_t i = 0; i < trials; ++i) {
        float h = entropy_vec(histos + i * n, n, (uint32_t)totals[i], impl);
        checksum += (double)h;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    timing_t t = { elapsed_seconds(&t0, &t1), checksum };
    return t;
}

static void update_scalar_pair(stats_t *s, float cand, float ref) {
    s->trial_pairs++;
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

static void append_row(const char *path, const char *machine,
                       int vector_size, uint64_t trials, uint32_t seed,
                       const candidate_t *cand,
                       const timing_t *tm, const stats_t *s) {
    FILE *out = fopen(path, "a");
    if (!out) return;
    double tput = tm->seconds > 0.0
        ? ((double)trials * (double)vector_size) / tm->seconds : 0.0;
    double mean_abs = s->finite_pairs ? (double)(s->abs_err_sum / (long double)s->finite_pairs) : 0.0;
    double mean_rel = s->finite_pairs ? (double)(s->rel_err_sum / (long double)s->finite_pairs) : 0.0;
    double mean_ulp = s->finite_pairs ? (double)(s->ulp_sum / (long double)s->finite_pairs) : 0.0;
    fprintf(out,
            "%s,%s,%s,%u,entropy,%d,%" PRIu64 ",0x%08" PRIx32 ","
            "%s,%s,%s,%.6f,%.3f,"
            "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
            "%.6e,%.6e,%.6e,%.6e,%.6f,%" PRIu32 ","
            "%.6e\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME, (unsigned)VECTOR_SIZE,
            vector_size, trials, seed,
            cand->name, cand->library, cand->variant,
            tm->seconds, tput,
            s->trial_pairs, s->exact_bit_matches, s->finite_pairs,
            mean_abs, s->max_abs_err, mean_rel, s->max_rel_err, mean_ulp, s->max_ulp,
            tm->checksum);
    fclose(out);
}

static unsigned long long parse_ull(const char *s) {
    errno = 0; char *end = NULL;
    unsigned long long v = strtoull(s, &end, 0);
    if (errno != 0 || end == s || *end != '\0') { fprintf(stderr, "Invalid: '%s'\n", s); exit(2); }
    return v;
}

static void print_usage(const char *a0) {
    fprintf(stderr,
            "Usage: %s [--csv softmax_entropy.csv] [--size N] [--trials N]\n"
            "          [--max-count N] [--seed S] [--machine NAME]\n", a0);
}

int main(int argc, char **argv) {
    const char *csv_path = "results/softmax_entropy.csv";
    const char *machine_override = NULL;
    int n = 1024;
    uint64_t trials = 1000;
    uint32_t max_count = 1024;
    uint32_t seed = 0; int seed_set = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(argv[0]); return 0; }
        if (!strcmp(argv[i], "--csv") && i + 1 < argc) { csv_path = argv[++i]; continue; }
        if (!strcmp(argv[i], "--machine") && i + 1 < argc) { machine_override = argv[++i]; continue; }
        if (!strcmp(argv[i], "--size") && i + 1 < argc) { n = (int)parse_ull(argv[++i]); continue; }
        if (!strcmp(argv[i], "--trials") && i + 1 < argc) { trials = parse_ull(argv[++i]); continue; }
        if (!strcmp(argv[i], "--max-count") && i + 1 < argc) { max_count = (uint32_t)parse_ull(argv[++i]); continue; }
        if (!strcmp(argv[i], "--seed") && i + 1 < argc) { seed = (uint32_t)parse_ull(argv[++i]); seed_set = 1; continue; }
        fprintf(stderr, "Unknown arg: %s\n", argv[i]); print_usage(argv[0]); return 2;
    }
    if (n <= 0 || trials == 0) { fprintf(stderr, "Bad --size/--trials\n"); return 2; }
    if (!seed_set) {
        seed = (uint32_t)time(NULL) ^ (uint32_t)(uintptr_t)&seed;
        if (seed == 0) seed = 0xC0FFEEu;
    }

    const char *machine = resolve_machine(machine_override);
    if (csv_open_or_create(csv_path, ENT_HEADER) != 0) return 1;

    candidate_t cands[8];
    int nc = build_candidates(cands);

    uint32_t *histos = malloc((size_t)n * trials * sizeof(uint32_t));
    uint64_t *totals = malloc(trials * sizeof(uint64_t));
    if (!histos || !totals) { fprintf(stderr, "OOM\n"); return 1; }
    uint32_t rng = seed;
    for (uint64_t i = 0; i < trials; ++i) {
        fill_histogram(histos + i * n, n, max_count, &rng, &totals[i]);
    }

    fprintf(stderr,
            "[entropy_test] machine=%s isa=%s precision=%s lanes=%u size=%d trials=%" PRIu64 " seed=0x%08x\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME, (unsigned)VECTOR_SIZE,
            n, trials, seed);

    timing_t tims[8];
    for (int c = 0; c < nc; ++c) {
        tims[c] = bench_entropy(cands[c].impl, histos, totals, n, trials);
        fprintf(stderr, "  %-40s %8.3fs %12.0f elem/s\n",
                cands[c].name, tims[c].seconds,
                ((double)trials * n) / tims[c].seconds);
    }

    /* Accuracy: per-trial scalar entropy vs reference. */
    stats_t stats[8]; memset(stats, 0, sizeof(stats));
    for (uint64_t i = 0; i < trials; ++i) {
        float ref_h = entropy_vec(histos + i * n, n, (uint32_t)totals[i], cands[0].impl);
        for (int c = 1; c < nc; ++c) {
            float cand_h = entropy_vec(histos + i * n, n, (uint32_t)totals[i], cands[c].impl);
            update_scalar_pair(&stats[c], cand_h, ref_h);
        }
    }

    append_row(csv_path, machine, n, trials, seed, &cands[0], &tims[0], &stats[0]);
    for (int c = 1; c < nc; ++c) {
        append_row(csv_path, machine, n, trials, seed, &cands[c], &tims[c], &stats[c]);
        fprintf(stderr, "  acc %-40s max_ulp=%-6" PRIu32 " mean_ulp=%.4f max_abs=%.3e max_rel=%.3e\n",
                cands[c].name, stats[c].max_ulp,
                stats[c].finite_pairs ? (double)(stats[c].ulp_sum / (long double)stats[c].finite_pairs) : 0.0,
                stats[c].max_abs_err, stats[c].max_rel_err);
    }

    fprintf(stderr, "\nWrote: %s\n", csv_path);
    free(histos); free(totals);
    return 0;
}
