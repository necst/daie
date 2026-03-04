#include <immintrin.h>
#include <sleef.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef enum {
    IMPL_POLY9 = 0,
    IMPL_SLEEF_U35 = 1,
    IMPL_SLEEF_U10 = 2
} log_impl_t;

static const char *impl_name(log_impl_t impl) {
    switch (impl) {
        case IMPL_POLY9: return "poly_grade_9";
        case IMPL_SLEEF_U35: return "sleef_u35";
        case IMPL_SLEEF_U10: return "sleef_u10";
        default: return "unknown";
    }
}

static inline long long ns_since(const struct timespec *start, const struct timespec *end) {
    return (long long)(end->tv_sec - start->tv_sec) * 1000000000LL +
           (long long)(end->tv_nsec - start->tv_nsec);
}

static inline uint32_t ulp_diff_f32(float a, float b) {
    uint32_t ua;
    uint32_t ub;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));

    if (ua & 0x80000000u) {
        ua = 0x80000000u - ua;
    }
    if (ub & 0x80000000u) {
        ub = 0x80000000u - ub;
    }

    return (ua > ub) ? (ua - ub) : (ub - ua);
}

static inline __m512 vector_log2_poly9(__m512 x) {
    const __m512 coeff[10] = {
        _mm512_set1_ps(1.3594000154190264f),
        _mm512_set1_ps(-0.6160353757739487f),
        _mm512_set1_ps(0.3686525834440733f),
        _mm512_set1_ps(-0.2472276045149815f),
        _mm512_set1_ps(0.1765999435497796f),
        _mm512_set1_ps(-0.13124038473197766f),
        _mm512_set1_ps(0.09822035750251756f),
        _mm512_set1_ps(-0.0759934909001144f),
        _mm512_set1_ps(0.0772823219116113f),
        _mm512_set1_ps(-0.06367561761297534f),
    };

    __m512i xi = _mm512_castps_si512(x);

    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    exp_i = _mm512_sub_epi32(exp_i, _mm512_set1_epi32(127));

    __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    __m512 m = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_and_si512(xi, mant_mask),
        _mm512_set1_epi32(0x3F800000)));

    float thresh = 1.5f;
    int32_t thresh_bits;
    memcpy(&thresh_bits, &thresh, sizeof(thresh_bits));
    __m512i threshold_i = _mm512_set1_epi32(thresh_bits);
    __mmask16 k = _mm512_cmp_epi32_mask(
        _mm512_castps_si512(m), threshold_i, _MM_CMPINT_GE);

    __m512i exp_bias = _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1);
    exp_i = _mm512_add_epi32(exp_i, exp_bias);
    m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));

    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.125f));
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));

    __m512 y = _mm512_fmadd_ps(coeff[9], m1, coeff[8]);
    for (int i = 7; i >= 0; --i) {
        y = _mm512_fmadd_ps(m1, y, coeff[i]);
    }

    y = _mm512_mul_ps(y, m2);
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    return _mm512_add_ps(exp_f, y);
}

static inline __m512 vector_log2_impl(__m512 x, log_impl_t impl) {
    switch (impl) {
        case IMPL_POLY9: return vector_log2_poly9(x);
        case IMPL_SLEEF_U35: return Sleef_log2f16_u35avx512f(x);
        case IMPL_SLEEF_U10: return Sleef_log2f16_u10avx512f(x);
        default: return Sleef_log2f16_u35avx512f(x);
    }
}

static float entropy_avx512(const uint32_t *histogram, size_t len, uint64_t total_count, log_impl_t impl) {
    const __m512 inv_total = _mm512_set1_ps(1.0f / (float)total_count);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512i vzero_i = _mm512_setzero_si512();
    __m512 vacc = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m512i counts_i = _mm512_loadu_si512((const __m512i *)&histogram[i]);
        __mmask16 nonzero = _mm512_cmpneq_epi32_mask(counts_i, vzero_i);

        __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(counts_i), inv_total);
        __m512 p_safe = _mm512_mask_mov_ps(vone, nonzero, p);
        __m512 logp = vector_log2_impl(p_safe, impl);
        __m512 term = _mm512_mul_ps(p, logp);
        vacc = _mm512_mask_sub_ps(vacc, nonzero, vacc, term);
    }

    float partial[16] __attribute__((aligned(64)));
    _mm512_store_ps(partial, vacc);
    float e = 0.0f;
    for (int k = 0; k < 16; ++k) {
        e += partial[k];
    }

    if (i < len) {
        const int rem = (int)(len - i);
        const __mmask16 tail_mask = (1u << rem) - 1u;
        __m512i counts_i = _mm512_maskz_loadu_epi32(tail_mask, (const void *)&histogram[i]);
        __mmask16 nonzero = _mm512_cmpneq_epi32_mask(counts_i, vzero_i) & tail_mask;

        __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(counts_i), inv_total);
        __m512 p_safe = _mm512_mask_mov_ps(vone, nonzero, p);
        __m512 logp = vector_log2_impl(p_safe, impl);
        __m512 term = _mm512_mul_ps(p, logp);
        __m512 vtail = _mm512_mask_sub_ps(_mm512_setzero_ps(), nonzero, _mm512_setzero_ps(), term);

        _mm512_store_ps(partial, vtail);
        for (int k = 0; k < 16; ++k) {
            e += partial[k];
        }
    }

    return e;
}

static double entropy_reference_double(const uint32_t *histogram, size_t len, uint64_t total_count) {
    double inv_total = 1.0 / (double)total_count;
    double e = 0.0;

    for (size_t i = 0; i < len; ++i) {
        uint32_t c = histogram[i];
        if (c == 0) {
            continue;
        }
        double p = (double)c * inv_total;
        e -= p * log2(p);
    }

    return e;
}

static float entropy_scalar_log2f(const uint32_t *histogram, size_t len, uint64_t total_count) {
    float inv_total = 1.0f / (float)total_count;
    float e = 0.0f;

    for (size_t i = 0; i < len; ++i) {
        uint32_t c = histogram[i];
        if (c == 0) {
            continue;
        }
        float p = (float)c * inv_total;
        e -= p * log2f(p);
    }

    return e;
}

typedef struct {
    float entropy;
    double avg_ns;
    double min_ns;
    double max_ns;
} bench_result_t;

static bench_result_t bench_impl(
    const uint32_t *histogram,
    size_t len,
    uint64_t total_count,
    log_impl_t impl,
    int warmup,
    int iters
) {
    volatile float sink = 0.0f;
    for (int i = 0; i < warmup; ++i) {
        sink += entropy_avx512(histogram, len, total_count, impl);
    }

    long double sum_ns = 0.0;
    double min_ns = 1e300;
    double max_ns = 0.0;
    struct timespec t1, t2;

    float out = 0.0f;
    for (int i = 0; i < iters; ++i) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        out = entropy_avx512(histogram, len, total_count, impl);
        clock_gettime(CLOCK_MONOTONIC, &t2);

        double ns = (double)ns_since(&t1, &t2);
        sum_ns += ns;
        if (ns < min_ns) min_ns = ns;
        if (ns > max_ns) max_ns = ns;
    }
    sink += out;
    (void)sink;

    bench_result_t r;
    r.entropy = out;
    r.avg_ns = (double)(sum_ns / (long double)iters);
    r.min_ns = min_ns;
    r.max_ns = max_ns;
    return r;
}

static uint64_t fill_histogram(uint32_t *histogram, size_t len, unsigned seed) {
    srand(seed);
    uint64_t total = 0;
    for (size_t i = 0; i < len; ++i) {
        uint32_t r = (uint32_t)rand();
        uint32_t value = (r % 8u == 0u) ? 0u : (r % 1024u);
        histogram[i] = value;
        total += value;
    }

    if (total == 0) {
        histogram[0] = 1;
        total = 1;
    }
    return total;
}

static void print_result_row(const char *name, const bench_result_t *r, float scalar_ref) {
    double abs_err = fabs((double)r->entropy - (double)scalar_ref);
    double rel_err = abs_err / (fabs((double)scalar_ref) + 1e-30);
    uint32_t ulp = ulp_diff_f32(r->entropy, scalar_ref);

    printf("%-14s entropy=% .9f  abs_err=%.3e  rel_err=%.3e  ulp=%u  avg=%.2f ns  min=%.2f ns  max=%.2f ns\n",
           name, r->entropy, abs_err, rel_err, ulp, r->avg_ns, r->min_ns, r->max_ns);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "Usage: %s <array_size> [iters] [warmup]\n", argv[0]);
        fprintf(stderr, "  array_size: number of histogram bins\n");
        fprintf(stderr, "  iters      : benchmark iterations (default 200)\n");
        fprintf(stderr, "  warmup     : warmup iterations (default 30)\n");
        return 1;
    }

    size_t len = (size_t)strtoull(argv[1], NULL, 10);
    int iters = (argc >= 3) ? atoi(argv[2]) : 200;
    int warmup = (argc >= 4) ? atoi(argv[3]) : 30;

    if (len == 0) {
        fprintf(stderr, "array_size must be > 0\n");
        return 1;
    }
    if (iters <= 0 || warmup < 0) {
        fprintf(stderr, "iters must be > 0 and warmup must be >= 0\n");
        return 1;
    }

    uint32_t *histogram = NULL;
    if (posix_memalign((void **)&histogram, 64, len * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "Failed to allocate histogram\n");
        return 1;
    }

    uint64_t total_count = fill_histogram(histogram, len, 12345u);
    float scalar_ref = entropy_scalar_log2f(histogram, len, total_count);
    double double_ref = entropy_reference_double(histogram, len, total_count);

    bench_result_t poly9 = bench_impl(histogram, len, total_count, IMPL_POLY9, warmup, iters);
    bench_result_t u35 = bench_impl(histogram, len, total_count, IMPL_SLEEF_U35, warmup, iters);
    bench_result_t u10 = bench_impl(histogram, len, total_count, IMPL_SLEEF_U10, warmup, iters);

    printf("Entropy benchmark (AVX-512) | bins=%zu total_count=%llu | iters=%d warmup=%d\n",
           len, (unsigned long long)total_count, iters, warmup);
    printf("Baseline scalar (float/log2f): %.9f\n", scalar_ref);
    printf("Reference scalar (double/log2): %.12f | scalar vs double abs=%.3e ulp=%u\n",
           double_ref,
           fabs((double)scalar_ref - double_ref),
           ulp_diff_f32(scalar_ref, (float)double_ref));
    print_result_row(impl_name(IMPL_POLY9), &poly9, scalar_ref);
    print_result_row(impl_name(IMPL_SLEEF_U35), &u35, scalar_ref);
    print_result_row(impl_name(IMPL_SLEEF_U10), &u10, scalar_ref);

    printf("\nSpeedups vs sleef_u10 (avg): poly9=%.3fx, sleef_u35=%.3fx\n",
           u10.avg_ns / poly9.avg_ns, u10.avg_ns / u35.avg_ns);

    free(histogram);
    return 0;
}
