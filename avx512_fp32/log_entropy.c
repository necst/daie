#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <limits.h>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <sleef.h>

#define VECTOR_SIZE 16  // AVX-512 processes 16 floats at a time

static inline long long ns_since(const struct timespec *a, const struct timespec *b) {
    return (b->tv_sec - a->tv_sec) * 1000000000LL + (b->tv_nsec - a->tv_nsec);
}
    
__m512 vector_log2_avx512(__m512 x) {
    #if POLY_GRADE == 6
    __m512 coeff[7] = {
    _mm512_set1_ps(1.3593998509510743),
    _mm512_set1_ps(-0.6160562829506201),
    _mm512_set1_ps(0.3686946816293296),
    _mm512_set1_ps(-0.24591573810034265),
    _mm512_set1_ps(0.17495365613519326),
    _mm512_set1_ps(-0.15094721102439795),
    _mm512_set1_ps(0.11850967046558818),
    };
    #endif
    #if POLY_GRADE == 7
    __m512 coeff[8] = {
    _mm512_set1_ps(1.3593998509510032),
    _mm512_set1_ps(-0.6160347301142366),
    _mm512_set1_ps(0.36869468164013225),
    _mm512_set1_ps(-0.24729493585709603),
    _mm512_set1_ps(0.17495365590038148),
    _mm512_set1_ps(-0.12937330327958005),
    _mm512_set1_ps(0.11850967170663794),
    _mm512_set1_ps(-0.09495819797671501),
    };
    #endif
    #if POLY_GRADE == 8
    __m512 coeff[9] = {
    _mm512_set1_ps(1.3594000154191375),
    _mm512_set1_ps(-0.6160347301047957),
    _mm512_set1_ps(0.36865258341573437),
    _mm512_set1_ps(-0.24729493646558984),
    _mm512_set1_ps(0.1765999446581687),
    _mm512_set1_ps(-0.1293732937214226),
    _mm512_set1_ps(0.09822034383247866),
    _mm512_set1_ps(-0.0949582401640494),
    _mm512_set1_ps(0.07728237402407921),
    };
    #endif
    #if POLY_GRADE == 9
    __m512 coeff[10] = {
    _mm512_set1_ps(1.3594000154190264),
    _mm512_set1_ps(-0.6160353757739487),
    _mm512_set1_ps(0.3686525834440733),
    _mm512_set1_ps(-0.2472276045149815),
    _mm512_set1_ps(0.1765999435497796),
    _mm512_set1_ps(-0.13124038473197766),
    _mm512_set1_ps(0.09822035750251756),
    _mm512_set1_ps(-0.0759934909001144),
    _mm512_set1_ps(0.0772823219116113),
    _mm512_set1_ps(-0.06367561761297534),
    };
    #endif
    #if POLY_GRADE == 10
    __m512 coeff[11] = {
    _mm512_set1_ps(1.3594000114416214),
    _mm512_set1_ps(-0.6160353757729048),
    _mm512_set1_ps(0.3686541388387984),
    _mm512_set1_ps(-0.24722760460428284),
    _mm512_set1_ps(0.17650409814663567),
    _mm512_set1_ps(-0.13124038263976093),
    _mm512_set1_ps(0.10026478351306016),
    _mm512_set1_ps(-0.0759935092505344),
    _mm512_set1_ps(0.059631240520854986),
    _mm512_set1_ps(-0.06367556352001315),
    _mm512_set1_ps(0.052989712137462876),
    };
    #endif
    #if POLY_GRADE == 11
    __m512 coeff[12] = {
    _mm512_set1_ps(1.3594000114416391),
    _mm512_set1_ps(-0.6160353565506674),
    _mm512_set1_ps(0.36865413883469933),
    _mm512_set1_ps(-0.24723056582870953),
    _mm512_set1_ps(0.17650409827484073),
    _mm512_set1_ps(-0.13111405476239585),
    _mm512_set1_ps(0.10026478272722382),
    _mm512_set1_ps(-0.07817487007946133),
    _mm512_set1_ps(0.05963123441874169),
    _mm512_set1_ps(-0.04730413578378239),
    _mm512_set1_ps(0.052989761040223134),
    _mm512_set1_ps(-0.04444485200206126),
    };
    #endif
    #if POLY_GRADE == 12
    __m512 coeff[13] = {
    _mm512_set1_ps(1.3594000115408593),
    _mm512_set1_ps(-0.6160353565429836),
    _mm512_set1_ps(0.3686540838045895),
    _mm512_set1_ps(-0.24723056701284765),
    _mm512_set1_ps(0.17650898939243653),
    _mm512_set1_ps(-0.1311140042387044),
    _mm512_set1_ps(0.1001071238467636),
    _mm512_set1_ps(-0.07817574249613125),
    _mm512_set1_ps(0.06191328225765624),
    _mm512_set1_ps(-0.047297588606070466),
    _mm512_set1_ps(0.037845473451019976),
    _mm512_set1_ps(-0.044462624470782634),
    _mm512_set1_ps(0.037524814775500216),
    };
    #endif
    #if POLY_GRADE == 13
    __m512 coeff[14] = {
    _mm512_set1_ps(1.3594000115409544),
    _mm512_set1_ps(-0.6160353571021896),
    _mm512_set1_ps(0.3686540837534131),
    _mm512_set1_ps(-0.24723044776702777),
    _mm512_set1_ps(0.17650899383784463),
    _mm512_set1_ps(-0.13112120943830763),
    _mm512_set1_ps(0.10010698308192378),
    _mm512_set1_ps(-0.07799036966135248),
    _mm512_set1_ps(0.061915291064140905),
    _mm512_set1_ps(-0.04960383173375131),
    _mm512_set1_ps(0.03783229595807517),
    _mm512_set1_ps(-0.03074963520510422),
    _mm512_set1_ps(0.03755715317429441),
    _mm512_set1_ps(-0.031247667631883875),
    };
    #endif
    #if POLY_GRADE == 14
    __m512 coeff[15] = {
    _mm512_set1_ps(1.359400011597211),
    _mm512_set1_ps(-0.6160353570710704),
    _mm512_set1_ps(0.3686540420906457),
    _mm512_set1_ps(-0.24723045408675623),
    _mm512_set1_ps(0.1765139987556516),
    _mm512_set1_ps(-0.13112084224832407),
    _mm512_set1_ps(0.09988270464130972),
    _mm512_set1_ps(-0.07799951783061855),
    _mm512_set1_ps(0.06668033612788636),
    _mm512_set1_ps(-0.0494930346783486),
    _mm512_set1_ps(-0.013947253876890605),
    _mm512_set1_ps(-0.031393586650601164),
    _mm512_set1_ps(0.31569807348698614),
    _mm512_set1_ps(-0.029808792842710697),
    _mm512_set1_ps(-0.5853880853058765),
    };
    #endif
    #if POLY_GRADE == 15
    __m512 coeff[16] = {
    _mm512_set1_ps(1.359400011584395),
    _mm512_set1_ps(-0.6160353573674343),
    _mm512_set1_ps(0.36865405154424413),
    _mm512_set1_ps(-0.2472303759124457),
    _mm512_set1_ps(0.17651286702615335),
    _mm512_set1_ps(-0.13112684305681685),
    _mm512_set1_ps(0.0999332685993716),
    _mm512_set1_ps(-0.07779560928209826),
    _mm512_set1_ps(0.0656087961108998),
    _mm512_set1_ps(-0.05305947203254847),
    _mm512_set1_ps(-0.0023290991812839547),
    _mm512_set1_ps(0.002074688649209935),
    _mm512_set1_ps(0.2534099638701415),
    _mm512_set1_ps(-0.18996084963058218),
    _mm512_set1_ps(-0.4545155990267496),
    _mm512_set1_ps(0.3068172006866869),
    };
    #endif

    __m512i xi = _mm512_castps_si512(x);

    // 1. Extract Exponent (Standard)
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i    = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i bias     = _mm512_set1_epi32(127);
    exp_i            = _mm512_sub_epi32(exp_i, bias);

    // 2. Extract Mantissa [1.0, 2.0)
    __m512i mant_mask= _mm512_set1_epi32(0x007FFFFF);
    __m512  m = _mm512_castsi512_ps(_mm512_or_si512(
                _mm512_and_si512(xi, mant_mask),
                _mm512_set1_epi32(0x3F800000)));
    
    // 3. Range Reduction (Threshold 1.8)
    float thresh = 1.5f;
    __m512i threshold_i = _mm512_set1_epi32(*(int32_t*)&thresh);
    
    // Check if m >= 1.8
    __mmask16 k = _mm512_cmp_epi32_mask(_mm512_castps_si512(m), threshold_i, _MM_CMPINT_GE);

    // Update Exponent: Add 1 if m >= 1.8
    __m512i exp_bias = _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1);
    exp_i = _mm512_add_epi32(exp_i, exp_bias);

    // Update Mantissa: Multiply by 0.5 if m >= 1.8
    m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));

    // 4. Polynomial Evaluation
    // m1 corresponds to your 'x_learn' (m - 1.5)
    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.125f)); 
    
    // m2 corresponds to the denominator term (m - 1.0)
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f)); 

    __m512 y = _mm512_fmadd_ps(coeff[POLY_GRADE], m1, coeff[POLY_GRADE-1]);

    #pragma unroll
    for(int i = POLY_GRADE - 2; i >= 0; i--){
        y = _mm512_fmadd_ps(m1, y, coeff[i]); 
    }

    // 5. Reconstruction
    // result = exp + (m-1.0) * P(m-1.5)
    y = _mm512_mul_ps(y, m2);
    
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    __m512 result = _mm512_add_ps(exp_f, y);

    return result;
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
        //__m512 v_result = vector_log2_avx512(va);
        __m512 v_result = Sleef_log2f16_u10avx512f(va);
        //__m512 v_result = Sleef_log2f16_u35avx512f(va);
        _mm512_storeu_ps(result, v_result);

        clock_gettime(CLOCK_MONOTONIC, &t2);
        long long ns_avx512 = ns_since(&t1, &t2);S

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