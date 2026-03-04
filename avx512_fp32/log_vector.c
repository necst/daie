#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <limits.h>
#include <immintrin.h>
#include "DAIE.h"
#include <stdint.h>
#include <string.h>
#if __has_include(<sleef.h>)
#include <sleef.h>
#define HAVE_SLEEF 1
#else
#define HAVE_SLEEF 0
#endif

#define VECTOR_SIZE 16  // AVX-512 processes 16 floats at a time
#ifndef POLY_GRADE
#define POLY_GRADE 8
#endif

static inline long long ns_since(const struct timespec *a, const struct timespec *b) {
    return (b->tv_sec - a->tv_sec) * 1000000000LL + (b->tv_nsec - a->tv_nsec);
}

static int cmp_ll(const void *a, const void *b) {
    const long long aa = *(const long long *)a;
    const long long bb = *(const long long *)b;
    if (aa < bb) return -1;
    if (aa > bb) return 1;
    return 0;
}

static long long median_ll(long long *arr, int n) {
    qsort(arr, (size_t)n, sizeof(arr[0]), cmp_ll);
    if ((n & 1) != 0) return arr[n / 2];
    return (arr[(n / 2) - 1] + arr[n / 2]) / 2;
}
    
static inline __m512 selected_log2_impl(__m512 x) {
#if HAVE_SLEEF && defined(LOG_IMPL_SLEEF_U10)
    return Sleef_log2f16_u10avx512f(x);
#elif defined(LOG_IMPL_CUSTOM_POLY)
    return vector_log2_avx512(x);
#elif HAVE_SLEEF
    // Default: SLEEF 3.5-ULP kernel.
    return Sleef_log2f16_u35avx512f(x);
#else
    return vector_log2_avx512(x);
#endif
}

static inline const char *selected_log2_name(void) {
#if HAVE_SLEEF && defined(LOG_IMPL_SLEEF_U10)
    return "Sleef_log2f16_u10avx512f";
#elif defined(LOG_IMPL_CUSTOM_POLY)
    return "vector_log2_avx512";
#elif HAVE_SLEEF
    return "Sleef_log2f16_u35avx512f";
#else
    return "vector_log2_avx512 (SLEEF fallback)";
#endif
}

static inline int32_t ulp_diff(float a, float b) {
    // Handle sign differences
    if (isnan(a) || isnan(b)) return 0; // NaNs excluded

    int32_t ai, bi;
    memcpy(&ai, &a, sizeof(ai));
    memcpy(&bi, &b, sizeof(bi));
    return llabs(ai - bi);
}

static inline int32_t ulp_diff_bfloat16(float a, float b) {
    // Handle sign differences
    if (isnan(a) || isnan(b)) return 0; // NaNs excluded

    int32_t ai, bi;
    memcpy(&ai, &a, sizeof(ai));
    memcpy(&bi, &b, sizeof(bi));
    
    ai = ai >> 16;
    bi = bi >> 16;

    return llabs(ai - bi);
}

#define EXPERIMENT_SIZE 100000
#define TIMING_REPEATS 11
int verbose = 0;

int main(void) {
    float a[EXPERIMENT_SIZE * VECTOR_SIZE];
    float result[VECTOR_SIZE], result2[VECTOR_SIZE];

    double cum_error         = 0.0;
    double cum_abs_error     = 0.0;
    double cum_pct_error     = 0.0;
    double cum_abs_pct_error = 0.0;

    long long cum_ulp = 0;
    long long max_ulp = 0;

    long long cum_ulp_bf16 = 0;
    long long max_ulp_bf16 = 0;

    srand((unsigned)time(NULL));
    printf("Log implementation: %s\n", selected_log2_name());

    // ---- Fill input array near x=1 ----
    const float x_min = 0.99f;
    const float x_max = 1.01f;
    const int total = EXPERIMENT_SIZE * VECTOR_SIZE;
    const float step = (x_max - x_min) / (float)(total - 1);
    for (int i = 0; i < total; i++) {
        a[i] = x_min + step * (float)i;
    }

    FILE *csv = fopen("log2_debug.csv", "w");
    fprintf(csv, "input,simd,scalar,delta,ulp_diff,ulp_bf16\n");

    for (int i = 0; i < EXPERIMENT_SIZE; i++) {
        __m512 va       = _mm512_loadu_ps(a + i * VECTOR_SIZE);
        __m512 v_result = selected_log2_impl(va);
        _mm512_storeu_ps(result, v_result);

        for (int j = 0; j < VECTOR_SIZE; j++)
            result2[j] = log2f(a[i * VECTOR_SIZE + j]);

        // Accumulate correctness metrics
        for (int j = 0; j < VECTOR_SIZE; j++) {
            float delta = result[j] - result2[j];
            float pct   = delta / result2[j] * 100.0f;

            cum_error         += delta;
            cum_abs_error     += fabsf(delta);
            cum_pct_error     += pct;
            cum_abs_pct_error += fabsf(pct);

            long long dulp = ulp_diff(result[j], result2[j]);
            cum_ulp += dulp;

            long long dulp_bf16 = ulp_diff_bfloat16(result[j], result2[j]);
            cum_ulp_bf16 += dulp_bf16;

            fprintf(csv, "%.8f,%.8f,%.8f,%.12f,%lld,%lld\n",
            a[i * VECTOR_SIZE + j],
            result[j],
            result2[j],
            delta,
            dulp,
            dulp_bf16);

            if (dulp > max_ulp) max_ulp = dulp;
            if (dulp_bf16 > max_ulp_bf16) max_ulp_bf16 = dulp_bf16;
        }
    }
    fclose(csv);

    long long simd_times[TIMING_REPEATS];
    long long scalar_times[TIMING_REPEATS];
    struct timespec t1, t2;
    volatile float sink = 0.0f;

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            __m512 va       = _mm512_loadu_ps(a + i * VECTOR_SIZE);
            __m512 v_result = selected_log2_impl(va);
            sink += _mm_cvtss_f32(_mm512_castps512_ps128(v_result));
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        simd_times[rep] = ns_since(&t1, &t2);
    }

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            for (int j = 0; j < VECTOR_SIZE; j++) {
                sink += log2f(a[i * VECTOR_SIZE + j]);
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        scalar_times[rep] = ns_since(&t1, &t2);
    }

    long long total_simd_ns = 0;
    long long total_scalar_ns = 0;
    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        total_simd_ns += simd_times[rep];
        total_scalar_ns += scalar_times[rep];
    }

    long long median_simd_ns = median_ll(simd_times, TIMING_REPEATS);
    long long median_scalar_ns = median_ll(scalar_times, TIMING_REPEATS);

    // --- Print accuracy stats ---
    printf("Cumulative error:         %0.12f\n", cum_error);
    printf("Average error:            %0.12f\n", cum_error / total);
    printf("Cumulative abs error:     %0.12f\n", cum_abs_error);
    printf("Average abs error:        %0.12f\n", cum_abs_error / total);
    printf("Cumulative ULP diff:      %lld\n", cum_ulp);
    printf("Average ULP diff:         %0.6f\n", (double)cum_ulp / total);
    printf("Max ULP diff:             %lld\n", max_ulp);
    printf("Average bfloat16 ULP diff: %0.6f\n", (double)cum_ulp_bf16 / total);
    printf("Max bfloat16 ULP diff:    %lld\n", max_ulp_bf16);

    // --- Print overall timing ---
    printf("\n=== Timing summary ===\n");
    printf("Total SIMD time:  %lld ns\n", total_simd_ns);
    printf("Total Scalar time:%lld ns\n", total_scalar_ns);

    double avg_simd_ns   = (double)total_simd_ns / (TIMING_REPEATS * EXPERIMENT_SIZE);
    double avg_scalar_ns = (double)total_scalar_ns / (TIMING_REPEATS * EXPERIMENT_SIZE);
    double med_simd_ns   = (double)median_simd_ns / EXPERIMENT_SIZE;
    double med_scalar_ns = (double)median_scalar_ns / EXPERIMENT_SIZE;

    printf("Avg SIMD per batch:  %0.2f ns\n", avg_simd_ns);
    printf("Avg Scalar per batch:%0.2f ns\n", avg_scalar_ns);
    printf("Median SIMD per batch:  %0.2f ns\n", med_simd_ns);
    printf("Median Scalar per batch:%0.2f ns\n", med_scalar_ns);

    double average_speedup = (double)total_scalar_ns / (double)total_simd_ns;
    printf("Average overall speedup (scalar/simd): %.4fx\n", average_speedup);
    if (verbose) {
        printf("Timing sink guard: %.9f\n", sink);
    }

    return 0;
}
