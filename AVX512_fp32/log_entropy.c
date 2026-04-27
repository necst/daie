#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <limits.h>
#include <immintrin.h>
#include "DAIE.h"
#include <stdint.h>
#include <string.h>

#define VECTOR_SIZE 16  // AVX-512 processes 16 floats at a time

static inline long long ns_since(const struct timespec *a, const struct timespec *b) {
    return (b->tv_sec - a->tv_sec) * 1000000000LL + (b->tv_nsec - a->tv_nsec);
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

    long long total_scalar_ns = 0;
    long long total_simd_ns   = 0;

    srand((unsigned)time(NULL));

    // ---- Fill input array ----
    float epsilon = 1.19209290e-07f; // smallest such that 1.0 + epsilon != 1.0
    for (int i = 1; i <= EXPERIMENT_SIZE * VECTOR_SIZE; i++) {
        a[i-1] = 1.0f + epsilon - (float)i / ((float)EXPERIMENT_SIZE * 16);
    }

    FILE *csv = fopen("log2_debug.csv", "w");
    fprintf(csv, "input,simd,scalar,delta,ulp_diff,ulp_bf16\n");

    for (int i = 0; i < EXPERIMENT_SIZE; i++) {
        struct timespec t1, t2;

        // -- Vector version timing --
        clock_gettime(CLOCK_MONOTONIC, &t1);

        __m512 va       = _mm512_loadu_ps(a + i * VECTOR_SIZE);
        __m512 v_result = vector_log2_avx512(va);
        _mm512_storeu_ps(result, v_result);

        clock_gettime(CLOCK_MONOTONIC, &t2);
        long long ns_avx512 = ns_since(&t1, &t2);

        // accumulate
        total_simd_ns += ns_avx512;

        // -- Scalar version timing --
        clock_gettime(CLOCK_MONOTONIC, &t1);

        for (int j = 0; j < VECTOR_SIZE; j++)
            result2[j] = log2f(a[i * VECTOR_SIZE + j]);

        clock_gettime(CLOCK_MONOTONIC, &t2);
        long long ns_scalar = ns_since(&t1, &t2);

        // accumulate
        total_scalar_ns += ns_scalar;

        // Optionally print single batch results
        if (verbose) {
            printf("Batch %d latencies:\n", i);
            printf("  SIMD  (AVX-512): %lld ns\n", ns_avx512);
            printf("  Scalar         : %lld ns\n", ns_scalar);
            printf("  Speedup        : %.2fx\n",
                   (float)ns_scalar / (float)ns_avx512);
        }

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

    int total = EXPERIMENT_SIZE * VECTOR_SIZE;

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

    double avg_simd_ns   = (double)total_simd_ns / EXPERIMENT_SIZE;
    double avg_scalar_ns = (double)total_scalar_ns / EXPERIMENT_SIZE;

    printf("Avg SIMD per batch:  %0.2f ns\n", avg_simd_ns);
    printf("Avg Scalar per batch:%0.2f ns\n", avg_scalar_ns);

    double average_speedup = (double)total_scalar_ns / (double)total_simd_ns;
    printf("Average overall speedup (scalar/simd): %.4fx\n", average_speedup);

    return 0;
}
