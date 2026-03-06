#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <limits.h>
#include <immintrin.h>
#include "DAIE.h"
#include <stdint.h>
#include <string.h>

#define VECTOR_SIZE 16
#define EXPERIMENT_SIZE 100000
#define TIMING_REPEATS 11

int verbose = 0;

static inline long long ns_since(const struct timespec *a, const struct timespec *b) {
    return (b->tv_sec - a->tv_sec) * 1000000000LL + (b->tv_nsec - a->tv_nsec);
}

static inline __m512 custom_inv_impl(__m512 x) {
    return vector_inv_avx512(x);
}

static inline const char *custom_inv_name(void) {
    return "vector_inv_avx512 (DAIE.c)";
}

static inline __m512 default_inv_impl(__m512 x) {
#if defined(INV_DEFAULT_RCP14)
    return _mm512_rcp14_ps(x);
#else
    return _mm512_div_ps(_mm512_set1_ps(1.0f), x);
#endif
}

static inline const char *default_inv_name(void) {
#if defined(INV_DEFAULT_RCP14)
    return "_mm512_rcp14_ps";
#else
    return "_mm512_div_ps(1.0f, x)";
#endif
}

static inline __m512 math_inv_impl(__m512 x) {
    float in[VECTOR_SIZE], out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (int i = 0; i < VECTOR_SIZE; i++) out[i] = 1.0f / in[i];
    return _mm512_loadu_ps(out);
}

static inline int32_t ulp_diff(float a, float b) {
    if (isnan(a) || isnan(b)) return 0;
    int32_t ai, bi;
    memcpy(&ai, &a, sizeof(ai));
    memcpy(&bi, &b, sizeof(bi));
    return llabs(ai - bi);
}

static inline int32_t ulp_diff_bfloat16(float a, float b) {
    if (isnan(a) || isnan(b)) return 0;
    int32_t ai, bi;
    memcpy(&ai, &a, sizeof(ai));
    memcpy(&bi, &b, sizeof(bi));
    return llabs((ai >> 16) - (bi >> 16));
}

int main(void) {
    float a[EXPERIMENT_SIZE * VECTOR_SIZE];
    float custom[VECTOR_SIZE], def[VECTOR_SIZE], math_ref[VECTOR_SIZE];

    double custom_cum_error = 0.0, custom_cum_abs_error = 0.0;
    double custom_cum_pct_error = 0.0, custom_cum_abs_pct_error = 0.0;
    long long custom_cum_ulp = 0, custom_max_ulp = 0;
    long long custom_cum_ulp_bf16 = 0, custom_max_ulp_bf16 = 0;

    double default_cum_error = 0.0, default_cum_abs_error = 0.0;
    double default_cum_pct_error = 0.0, default_cum_abs_pct_error = 0.0;
    long long default_cum_ulp = 0, default_max_ulp = 0;
    long long default_cum_ulp_bf16 = 0, default_max_ulp_bf16 = 0;

    printf("Custom implementation:  %s\n", custom_inv_name());
    printf("Default implementation: %s\n", default_inv_name());
    printf("Math reference:         1.0f/x (math.h baseline)\n");

    float epsilon = 20000.0f / EXPERIMENT_SIZE;
    for (int i = 0; i < EXPERIMENT_SIZE * VECTOR_SIZE; i++) a[i] = 1.0f + epsilon * (i + 1);

    const int total = EXPERIMENT_SIZE * VECTOR_SIZE;

    FILE *csv = fopen("inv_debug.csv", "w");
    if (!csv) {
        perror("fopen(inv_debug.csv)");
        return 1;
    }
    fprintf(csv, "input,custom,default,math,delta_custom_math,delta_default_math,ulp_custom_math,ulp_default_math,ulpbf16_custom_math,ulpbf16_default_math\n");

    for (int i = 0; i < EXPERIMENT_SIZE; i++) {
        __m512 va = _mm512_loadu_ps(a + i * VECTOR_SIZE);
        _mm512_storeu_ps(custom, custom_inv_impl(va));
        _mm512_storeu_ps(def, default_inv_impl(va));
        _mm512_storeu_ps(math_ref, math_inv_impl(va));

        for (int j = 0; j < VECTOR_SIZE; j++) {
            float d_custom = custom[j] - math_ref[j];
            float d_default = def[j] - math_ref[j];
            float p_custom = (math_ref[j] != 0.0f) ? (d_custom / math_ref[j]) * 100.0f : 0.0f;
            float p_default = (math_ref[j] != 0.0f) ? (d_default / math_ref[j]) * 100.0f : 0.0f;

            long long ulp_custom = ulp_diff(custom[j], math_ref[j]);
            long long ulp_default = ulp_diff(def[j], math_ref[j]);
            long long bf16_custom = ulp_diff_bfloat16(custom[j], math_ref[j]);
            long long bf16_default = ulp_diff_bfloat16(def[j], math_ref[j]);

            custom_cum_error += d_custom;
            custom_cum_abs_error += fabsf(d_custom);
            custom_cum_pct_error += p_custom;
            custom_cum_abs_pct_error += fabsf(p_custom);
            custom_cum_ulp += ulp_custom;
            custom_cum_ulp_bf16 += bf16_custom;
            if (ulp_custom > custom_max_ulp) custom_max_ulp = ulp_custom;
            if (bf16_custom > custom_max_ulp_bf16) custom_max_ulp_bf16 = bf16_custom;

            default_cum_error += d_default;
            default_cum_abs_error += fabsf(d_default);
            default_cum_pct_error += p_default;
            default_cum_abs_pct_error += fabsf(p_default);
            default_cum_ulp += ulp_default;
            default_cum_ulp_bf16 += bf16_default;
            if (ulp_default > default_max_ulp) default_max_ulp = ulp_default;
            if (bf16_default > default_max_ulp_bf16) default_max_ulp_bf16 = bf16_default;

            fprintf(csv, "%.8f,%.8f,%.8f,%.8f,%.12f,%.12f,%lld,%lld,%lld,%lld\n",
                    a[i * VECTOR_SIZE + j], custom[j], def[j], math_ref[j],
                    d_custom, d_default, ulp_custom, ulp_default, bf16_custom, bf16_default);
        }
    }
    fclose(csv);

    long long custom_times[TIMING_REPEATS], default_times[TIMING_REPEATS], math_times[TIMING_REPEATS];
    struct timespec t1, t2;
    volatile float sink = 0.0f;

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            __m512 va = _mm512_loadu_ps(a + i * VECTOR_SIZE);
            __m512 v = custom_inv_impl(va);
            sink += _mm_cvtss_f32(_mm512_castps512_ps128(v));
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        custom_times[rep] = ns_since(&t1, &t2);
    }

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            __m512 va = _mm512_loadu_ps(a + i * VECTOR_SIZE);
            __m512 v = default_inv_impl(va);
            sink += _mm_cvtss_f32(_mm512_castps512_ps128(v));
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        default_times[rep] = ns_since(&t1, &t2);
    }

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            for (int j = 0; j < VECTOR_SIZE; j++) sink += 1.0f / a[i * VECTOR_SIZE + j];
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        math_times[rep] = ns_since(&t1, &t2);
    }

    long long total_custom_ns = 0, total_default_ns = 0, total_math_ns = 0;
    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        total_custom_ns += custom_times[rep];
        total_default_ns += default_times[rep];
        total_math_ns += math_times[rep];
    }

    printf("\n=== Precision: custom vs math.h ===\n");
    printf("Average error:             %0.12f\n", custom_cum_error / total);
    printf("Average abs error:         %0.12f\n", custom_cum_abs_error / total);
    printf("Average percent error:     %0.12f %%\n", custom_cum_pct_error / total);
    printf("Average abs percent error: %0.12f %%\n", custom_cum_abs_pct_error / total);
    printf("Average ULP diff:          %0.6f\n", (double)custom_cum_ulp / total);
    printf("Max ULP diff:              %lld\n", custom_max_ulp);
    printf("Average bfloat16 ULP diff: %0.6f\n", (double)custom_cum_ulp_bf16 / total);
    printf("Max bfloat16 ULP diff:     %lld\n", custom_max_ulp_bf16);

    printf("\n=== Precision: default vs math.h ===\n");
    printf("Average error:             %0.12f\n", default_cum_error / total);
    printf("Average abs error:         %0.12f\n", default_cum_abs_error / total);
    printf("Average percent error:     %0.12f %%\n", default_cum_pct_error / total);
    printf("Average abs percent error: %0.12f %%\n", default_cum_abs_pct_error / total);
    printf("Average ULP diff:          %0.6f\n", (double)default_cum_ulp / total);
    printf("Max ULP diff:              %lld\n", default_max_ulp);
    printf("Average bfloat16 ULP diff: %0.6f\n", (double)default_cum_ulp_bf16 / total);
    printf("Max bfloat16 ULP diff:     %lld\n", default_max_ulp_bf16);

    printf("\n=== Timing (3-way) ===\n");
    printf("Avg Custom per batch:   %0.2f ns\n", (double)total_custom_ns / (TIMING_REPEATS * EXPERIMENT_SIZE));
    printf("Avg Default per batch:  %0.2f ns\n", (double)total_default_ns / (TIMING_REPEATS * EXPERIMENT_SIZE));
    printf("Avg math.h per batch:   %0.2f ns\n", (double)total_math_ns / (TIMING_REPEATS * EXPERIMENT_SIZE));
    printf("Speedup custom vs math.h:  %.4fx\n", (double)total_math_ns / (double)total_custom_ns);
    printf("Speedup default vs math.h: %.4fx\n", (double)total_math_ns / (double)total_default_ns);
    printf("Speedup default vs custom: %.4fx\n", (double)total_custom_ns / (double)total_default_ns);

    if (verbose) printf("Timing sink guard: %.9f\n", sink);
    return 0;
}
