#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#if __has_include(<sleef.h>)
#include <sleef.h>
#define HAVE_SLEEF 1
#else
#define HAVE_SLEEF 0
#endif

#define VECTOR_SIZE 16  // AVX-512 processes 16 floats at a time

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

// Draft vectorized exp2 approximation using range reduction x = n + f with f in [0, 1).
__m512 vector_exp2_avx512(__m512 x) {

    const __m512 c0 = _mm512_set1_ps(0.9999999998574961);
    const __m512 c1 = _mm512_set1_ps(0.6931471907782972);
    const __m512 c2 = _mm512_set1_ps(0.24022632922698126);
    const __m512 c3 = _mm512_set1_ps(0.055505401162412635);
    const __m512 c4 = _mm512_set1_ps(0.00961333917519436);
    const __m512 c5 = _mm512_set1_ps(0.001343143548195679);
    const __m512 c6 = _mm512_set1_ps(0.00014294952989236712);
    const __m512 c7 = _mm512_set1_ps(2.1646572562447685e-05);


    __m512 n_f = _mm512_floor_ps(x);
    __m512i n_i = _mm512_cvttps_epi32(n_f);
    __m512 f = _mm512_sub_ps(x, n_f);

    __m512 y = c7;
    y = _mm512_fmadd_ps(y, f, c6);
    y = _mm512_fmadd_ps(y, f, c5);
    y = _mm512_fmadd_ps(y, f, c4);
    y = _mm512_fmadd_ps(y, f, c3);
    y = _mm512_fmadd_ps(y, f, c2);
    y = _mm512_fmadd_ps(y, f, c1);
    y = _mm512_fmadd_ps(y, f, c0);

    __m512i exp_bits = _mm512_slli_epi32(_mm512_add_epi32(n_i, _mm512_set1_epi32(127)), 23);
    __m512 two_to_n = _mm512_castsi512_ps(exp_bits);
    return _mm512_mul_ps(two_to_n, y);
}

static inline __m512 selected_exp2_impl(__m512 x) {
#if HAVE_SLEEF && defined(EXP_IMPL_SLEEF_U10)
    return Sleef_exp2f16_u10avx512f(x);
#elif defined(EXP_IMPL_CUSTOM_POLY)
    return vector_exp2_avx512(x);
#elif HAVE_SLEEF
    // Default: SLEEF 3.5-ULP kernel.
    return Sleef_exp2f16_u35avx512f(x);
#else
    // Fallback when SLEEF headers are not installed.
    return vector_exp2_avx512(x);
#endif
}

static inline const char *selected_exp2_name(void) {
#if HAVE_SLEEF && defined(EXP_IMPL_SLEEF_U10)
    return "Sleef_exp2f16_u10avx512f";
#elif defined(EXP_IMPL_CUSTOM_POLY)
    return "vector_exp2_avx512";
#elif HAVE_SLEEF
    return "Sleef_exp2f16_u35avx512f";
#else
    return "vector_exp2_avx512 (SLEEF fallback)";
#endif
}

static inline __m512 reference_exp2_impl(__m512 x) {
#if HAVE_SLEEF
    // Use SLEEF's default exp2 kernel as the vector reference.
    return Sleef_exp2f16_u35avx512f(x);
#else
    // Scalar fallback expanded lane-wise when SLEEF is unavailable.
    float in[VECTOR_SIZE];
    float out[VECTOR_SIZE];
    _mm512_storeu_ps(in, x);
    for (int i = 0; i < VECTOR_SIZE; i++) out[i] = exp2f(in[i]);
    return _mm512_loadu_ps(out);
#endif
}

static inline const char *reference_exp2_name(void) {
#if HAVE_SLEEF
    return "Sleef_exp2f16_u35avx512f";
#else
    return "exp2f (scalar fallback)";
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

    printf("Exp2 implementation: %s\n", selected_exp2_name());
    printf("Reference implementation: %s\n", reference_exp2_name());

    // Use a stable exp2 test interval that avoids overflow/underflow in single precision.
    const float x_min = -10.0f;
    const float x_max = 10.0f;
    const int total = EXPERIMENT_SIZE * VECTOR_SIZE;
    const float step = (x_max - x_min) / (float)(total - 1);
    for (int i = 0; i < total; i++) {
        a[i] = x_min + step * (float)i;
    }

    FILE *csv = fopen("exp2_debug.csv", "w");
    if (!csv) {
        perror("fopen(exp2_debug.csv)");
        return 1;
    }
    fprintf(csv, "input,simd,reference,delta,ulp_diff,ulp_bf16\n");

    for (int i = 0; i < EXPERIMENT_SIZE; i++) {
        __m512 va       = _mm512_loadu_ps(a + i * VECTOR_SIZE);
        __m512 v_result = selected_exp2_impl(va);
        __m512 v_ref    = reference_exp2_impl(va);
        _mm512_storeu_ps(result, v_result);
        _mm512_storeu_ps(result2, v_ref);

        for (int j = 0; j < VECTOR_SIZE; j++) {
            float delta = result[j] - result2[j];
            float pct = (delta / result2[j]) * 100.0f;

            cum_error         += delta;
            cum_abs_error     += fabsf(delta);
            cum_pct_error     += pct;
            cum_abs_pct_error += fabsf(pct);

            long long dulp = ulp_diff(result[j], result2[j]);
            long long dulp_bf16 = ulp_diff_bfloat16(result[j], result2[j]);
            cum_ulp += dulp;
            cum_ulp_bf16 += dulp_bf16;

            fprintf(csv, "%.8f,%.8f,%.8f,%.12f,%lld,%lld\n",
                    a[i * VECTOR_SIZE + j], result[j], result2[j], delta, dulp, dulp_bf16);

            if (dulp > max_ulp) max_ulp = dulp;
            if (dulp_bf16 > max_ulp_bf16) max_ulp_bf16 = dulp_bf16;
        }
    }
    fclose(csv);

    long long simd_times[TIMING_REPEATS];
    long long ref_times[TIMING_REPEATS];
    struct timespec t1, t2;
    volatile float sink = 0.0f;

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            __m512 va       = _mm512_loadu_ps(a + i * VECTOR_SIZE);
            __m512 v_result = selected_exp2_impl(va);
            sink += _mm_cvtss_f32(_mm512_castps512_ps128(v_result));
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        simd_times[rep] = ns_since(&t1, &t2);
    }

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            __m512 va    = _mm512_loadu_ps(a + i * VECTOR_SIZE);
            __m512 v_ref = reference_exp2_impl(va);
            sink += _mm_cvtss_f32(_mm512_castps512_ps128(v_ref));
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        ref_times[rep] = ns_since(&t1, &t2);
    }

    long long total_simd_ns = 0;
    long long total_ref_ns = 0;
    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        total_simd_ns += simd_times[rep];
        total_ref_ns += ref_times[rep];
    }

    long long median_simd_ns = median_ll(simd_times, TIMING_REPEATS);
    long long median_ref_ns = median_ll(ref_times, TIMING_REPEATS);

    printf("Cumulative error:          %0.12f\n", cum_error);
    printf("Average error:             %0.12f\n", cum_error / total);
    printf("Cumulative abs error:      %0.12f\n", cum_abs_error);
    printf("Average abs error:         %0.12f\n", cum_abs_error / total);
    printf("Average percent error:     %0.12f %%\n", cum_pct_error / total);
    printf("Average abs percent error: %0.12f %%\n", cum_abs_pct_error / total);
    printf("Cumulative ULP diff:       %lld\n", cum_ulp);
    printf("Average ULP diff:          %0.6f\n", (double)cum_ulp / total);
    printf("Max ULP diff:              %lld\n", max_ulp);
    printf("Average bfloat16 ULP diff: %0.6f\n", (double)cum_ulp_bf16 / total);
    printf("Max bfloat16 ULP diff:     %lld\n", max_ulp_bf16);

    printf("\n=== Timing summary ===\n");
    printf("Total SIMD time:  %lld ns\n", total_simd_ns);
    printf("Total Ref time:   %lld ns\n", total_ref_ns);

    double avg_simd_ns   = (double)total_simd_ns / (TIMING_REPEATS * EXPERIMENT_SIZE);
    double avg_ref_ns = (double)total_ref_ns / (TIMING_REPEATS * EXPERIMENT_SIZE);
    double med_simd_ns   = (double)median_simd_ns / EXPERIMENT_SIZE;
    double med_ref_ns = (double)median_ref_ns / EXPERIMENT_SIZE;

    printf("Avg SIMD per batch:    %0.2f ns\n", avg_simd_ns);
    printf("Avg Ref per batch:     %0.2f ns\n", avg_ref_ns);
    printf("Median SIMD per batch: %0.2f ns\n", med_simd_ns);
    printf("Median Ref per batch:  %0.2f ns\n", med_ref_ns);

    double average_speedup = (double)total_ref_ns / (double)total_simd_ns;
    printf("Average overall speedup (ref/simd): %.4fx\n", average_speedup);
    if (verbose) {
        printf("Timing sink guard: %.9f\n", sink);
    }

    return 0;
}
