#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include "DAIE.h"
#include <stdint.h>
#include <string.h>
#if defined(DAIE_ENABLE_SLEEF)
#include <sleef.h>
#define HAVE_SLEEF 1
#else
#define HAVE_SLEEF 0
#endif

#define VECTOR_SIZE 16
#define EXPERIMENT_SIZE 100000
#define TIMING_REPEATS 11
#define NUM_VECT_IMPLS 3

int verbose = 0;

static inline long long ns_since(const struct timespec *a, const struct timespec *b) {
    return (b->tv_sec - a->tv_sec) * 1000000000LL + (b->tv_nsec - a->tv_nsec);
}

static inline __m512 custom_exp2_impl(__m512 x) {
    return vector_exp2_avx512(x);
}

static inline __m512 math_exp2_impl(__m512 x) {
    float in[VECTOR_SIZE], out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (int i = 0; i < VECTOR_SIZE; i++) out[i] = exp2f(in[i]);
    return _mm512_loadu_ps(out);
}

static inline __m512 sleef_u35_exp2_impl(__m512 x) {
#if HAVE_SLEEF
    return Sleef_exp2f16_u35avx512f(x);
#else
    return math_exp2_impl(x);
#endif
}

static inline __m512 sleef_u10_exp2_impl(__m512 x) {
#if HAVE_SLEEF
    return Sleef_exp2f16_u10avx512f(x);
#else
    return math_exp2_impl(x);
#endif
}

static inline int32_t float_to_ordered_int(float x) {
    int32_t i;
    memcpy(&i, &x, sizeof(i));
    if (i < 0) i = 0x80000000 - i;
    return i;
}

static inline int32_t ulp_diff(float a, float b) {
    if (isnan(a) || isnan(b)) return 0;
    int32_t ai = float_to_ordered_int(a);
    int32_t bi = float_to_ordered_int(b);
    return llabs((long long)ai - (long long)bi);
}

static inline int32_t ulp_diff_bfloat16(float a, float b) {
    if (isnan(a) || isnan(b)) return 0;
    int32_t ai = float_to_ordered_int(a) >> 16;
    int32_t bi = float_to_ordered_int(b) >> 16;
    return llabs((long long)ai - (long long)bi);
}

typedef struct {
    const char *name;
    double cum_error;
    double cum_abs_error;
    double cum_pct_error;
    double cum_abs_pct_error;
    long long cum_ulp;
    long long max_ulp;
    long long cum_ulp_bf16;
    long long max_ulp_bf16;
    long long times[TIMING_REPEATS];
} ImplStats;

static inline __m512 run_impl(int impl_idx, __m512 x) {
    if (impl_idx == 0) return custom_exp2_impl(x);
    if (impl_idx == 1) return sleef_u35_exp2_impl(x);
    return sleef_u10_exp2_impl(x);
}

int main(void) {
    const char *impl_names[NUM_VECT_IMPLS] = {
        "vector_exp2_avx512 (DAIE.c)",
        "Sleef_exp2f16_u35avx512f",
        "Sleef_exp2f16_u10avx512f"
    };

    float a[EXPERIMENT_SIZE * VECTOR_SIZE];
    float vec_out[NUM_VECT_IMPLS][VECTOR_SIZE];
    float math_ref[VECTOR_SIZE];
    ImplStats stats[NUM_VECT_IMPLS];
    memset(stats, 0, sizeof(stats));
    for (int i = 0; i < NUM_VECT_IMPLS; i++) stats[i].name = impl_names[i];

    printf("Vectorized implementation 1: %s\n", impl_names[0]);
    printf("Vectorized implementation 2: %s\n", impl_names[1]);
    printf("Vectorized implementation 3: %s\n", impl_names[2]);
    printf("Scalar reference:           exp2f (math.h)\n");

    const float x_min = -10.0f;
    const float x_max = 10.0f;
    const int total = EXPERIMENT_SIZE * VECTOR_SIZE;
    const float step = (x_max - x_min) / (float)(total - 1);
    for (int i = 0; i < total; i++) a[i] = x_min + step * (float)i;

    FILE *csv = fopen("exp2_debug.csv", "w");
    if (!csv) {
        perror("fopen(exp2_debug.csv)");
        return 1;
    }
    fprintf(csv, "input,custom,sleef_u35,sleef_u10,math,delta_custom_math,delta_u35_math,delta_u10_math,ulp_custom_math,ulp_u35_math,ulp_u10_math,ulpbf16_custom_math,ulpbf16_u35_math,ulpbf16_u10_math\n");

    for (int i = 0; i < EXPERIMENT_SIZE; i++) {
        __m512 va = _mm512_loadu_ps(a + i * VECTOR_SIZE);
        for (int k = 0; k < NUM_VECT_IMPLS; k++) {
            _mm512_storeu_ps(vec_out[k], run_impl(k, va));
        }
        _mm512_storeu_ps(math_ref, math_exp2_impl(va));

        for (int j = 0; j < VECTOR_SIZE; j++) {
            float delta[NUM_VECT_IMPLS];
            float pct[NUM_VECT_IMPLS];
            long long ulp[NUM_VECT_IMPLS];
            long long bf16[NUM_VECT_IMPLS];

            for (int k = 0; k < NUM_VECT_IMPLS; k++) {
                delta[k] = vec_out[k][j] - math_ref[j];
                pct[k] = (math_ref[j] != 0.0f) ? (delta[k] / math_ref[j]) * 100.0f : 0.0f;
                ulp[k] = ulp_diff(vec_out[k][j], math_ref[j]);
                bf16[k] = ulp_diff_bfloat16(vec_out[k][j], math_ref[j]);

                stats[k].cum_error += delta[k];
                stats[k].cum_abs_error += fabsf(delta[k]);
                stats[k].cum_pct_error += pct[k];
                stats[k].cum_abs_pct_error += fabsf(pct[k]);
                stats[k].cum_ulp += ulp[k];
                stats[k].cum_ulp_bf16 += bf16[k];
                if (ulp[k] > stats[k].max_ulp) stats[k].max_ulp = ulp[k];
                if (bf16[k] > stats[k].max_ulp_bf16) stats[k].max_ulp_bf16 = bf16[k];
            }

            fprintf(csv,
                    "%.8f,%.8f,%.8f,%.8f,%.8f,%.12f,%.12f,%.12f,%lld,%lld,%lld,%lld,%lld,%lld\n",
                    a[i * VECTOR_SIZE + j],
                    vec_out[0][j], vec_out[1][j], vec_out[2][j], math_ref[j],
                    delta[0], delta[1], delta[2],
                    ulp[0], ulp[1], ulp[2],
                    bf16[0], bf16[1], bf16[2]);
        }
    }
    fclose(csv);

    struct timespec t1, t2;
    volatile float sink = 0.0f;

    for (int k = 0; k < NUM_VECT_IMPLS; k++) {
        for (int rep = 0; rep < TIMING_REPEATS; rep++) {
            clock_gettime(CLOCK_MONOTONIC, &t1);
            for (int i = 0; i < EXPERIMENT_SIZE; i++) {
                __m512 va = _mm512_loadu_ps(a + i * VECTOR_SIZE);
                __m512 v = run_impl(k, va);
                sink += _mm_cvtss_f32(_mm512_castps512_ps128(v));
            }
            clock_gettime(CLOCK_MONOTONIC, &t2);
            stats[k].times[rep] = ns_since(&t1, &t2);
        }
    }

    long long math_times[TIMING_REPEATS];
    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            for (int j = 0; j < VECTOR_SIZE; j++) sink += exp2f(a[i * VECTOR_SIZE + j]);
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        math_times[rep] = ns_since(&t1, &t2);
    }

    long long total_ns[NUM_VECT_IMPLS];
    memset(total_ns, 0, sizeof(total_ns));
    long long total_math_ns = 0;
    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        for (int k = 0; k < NUM_VECT_IMPLS; k++) total_ns[k] += stats[k].times[rep];
        total_math_ns += math_times[rep];
    }

    for (int k = 0; k < NUM_VECT_IMPLS; k++) {
        printf("\n=== Precision: %s vs math.h ===\n", stats[k].name);
        printf("Average error:             %0.12f\n", stats[k].cum_error / total);
        printf("Average abs error:         %0.12f\n", stats[k].cum_abs_error / total);
        printf("Average percent error:     %0.12f %%\n", stats[k].cum_pct_error / total);
        printf("Average abs percent error: %0.12f %%\n", stats[k].cum_abs_pct_error / total);
        printf("Average ULP diff:          %0.6f\n", (double)stats[k].cum_ulp / total);
        printf("Max ULP diff:              %lld\n", stats[k].max_ulp);
        printf("Average bfloat16 ULP diff: %0.6f\n", (double)stats[k].cum_ulp_bf16 / total);
        printf("Max bfloat16 ULP diff:     %lld\n", stats[k].max_ulp_bf16);
    }

    printf("\n=== Timing (4-way) ===\n");
    for (int k = 0; k < NUM_VECT_IMPLS; k++) {
        printf("Avg %s per batch: %0.2f ns\n",
               stats[k].name,
               (double)total_ns[k] / (TIMING_REPEATS * EXPERIMENT_SIZE));
    }
    printf("Avg exp2f (math.h) per batch: %0.2f ns\n",
           (double)total_math_ns / (TIMING_REPEATS * EXPERIMENT_SIZE));
    for (int k = 0; k < NUM_VECT_IMPLS; k++) {
        printf("Speedup %s vs math.h: %.4fx\n",
               stats[k].name,
               (double)total_math_ns / (double)total_ns[k]);
    }

    if (verbose) printf("Timing sink guard: %.9f\n", sink);
    return 0;
}
