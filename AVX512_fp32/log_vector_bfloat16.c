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

#include <immintrin.h>

// Helper to interleave two vector registers of bfloat16
// Input:  A = [a0..a15], B = [b0..b15] (packed in 256-bit registers)
// Output: [a0, b0, a1, b1, ... a15, b15] (512-bit register)
inline __m512bh pack_pair_bf16_fast(__m256bh a, __m256bh b) {
    __m256i lo = _mm256_unpacklo_epi16((__m256i)a, (__m256i)b);
    __m256i hi = _mm256_unpackhi_epi16((__m256i)a, (__m256i)b);
    return (__m512bh)_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

__m512 vector_log2_bf16_grade4(__m512 x) {
    
    // ----------------------------------------------------------------------
    // 0. Coefficients (Grade 4)
    // Target: P(z) approx log2(1.5+z)/(0.5+z) for z in [-0.6, 0.3]
    // YOU MUST RE-RUN YOUR PYTHON SCRIPT FOR THESE 5 VALUES!
    // ----------------------------------------------------------------------
    // Placeholders based on typical convergence:
    const __m512 c0 = _mm512_set1_ps(1.1699663046862627); 
    
    const float c1_f = -0.41650079843982546f;
    const float c2_f =  0.18783966277711123f;
    const float c3_f = 0.0945728580540306f;
    const float c4_f =  0.09220352278595173f;

    // Pre-pack coefficients into pairs [c1, c2] and [c3, c4]
    // We do this once (or let the compiler hoist it)
    const __m512bh c_1_2 = pack_pair_bf16_fast(
        _mm512_cvtneps_pbh(_mm512_set1_ps(c1_f)),
        _mm512_cvtneps_pbh(_mm512_set1_ps(c2_f))
    );
    const __m512bh c_3_4 = pack_pair_bf16_fast(
        _mm512_cvtneps_pbh(_mm512_set1_ps(c3_f)),
        _mm512_cvtneps_pbh(_mm512_set1_ps(c4_f))
    );

    // ----------------------------------------------------------------------
    // 1. Range Reduction (Threshold 1.8)
    // ----------------------------------------------------------------------
    __m512i xi = _mm512_castps_si512(x);

    // Exponent
    __m512i exp_i = _mm512_sub_epi32(
        _mm512_srli_epi32(_mm512_and_si512(xi, _mm512_set1_epi32(0x7F800000)), 23),
        _mm512_set1_epi32(127)
    );

    // Mantissa [1.0, 2.0)
    __m512 m = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_and_si512(xi, _mm512_set1_epi32(0x007FFFFF)), 
        _mm512_set1_epi32(0x3F800000)
    ));

    // Threshold logic
    float thresh = 1.8f;
    __m512i threshold_i = _mm512_set1_epi32(*(int32_t*)&thresh);
    __mmask16 k = _mm512_cmp_epi32_mask(_mm512_castps_si512(m), threshold_i, _MM_CMPINT_GE);

    exp_i = _mm512_add_epi32(exp_i, _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1));
    m     = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));

    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    
    // Variables
    __m512 z  = _mm512_sub_ps(m, _mm512_set1_ps(1.5f)); // Input to poly
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f)); // Multiplier

    // ----------------------------------------------------------------------
    // 2. Polynomial Evaluation (Grade 4)
    // ----------------------------------------------------------------------
    
    // Calculate Powers in Float32 (Better precision)
    __m512 z2 = _mm512_mul_ps(z, z);
    __m512 z3 = _mm512_mul_ps(z2, z);
    __m512 z4 = _mm512_mul_ps(z2, z2);

    // Convert to BF16
    __m256bh z_b  = _mm512_cvtneps_pbh(z);
    __m256bh z2_b = _mm512_cvtneps_pbh(z2);
    __m256bh z3_b = _mm512_cvtneps_pbh(z3);
    __m256bh z4_b = _mm512_cvtneps_pbh(z4);

    // Pack into pairs: (z, z^2) and (z^3, z^4)
    __m512bh pair_1_2 = pack_pair_bf16_fast(z_b, z2_b);
    __m512bh pair_3_4 = pack_pair_bf16_fast(z3_b, z4_b);

    // Instruction 1: y = c0 + (c1*z + c2*z^2)
    __m512 y = _mm512_dpbf16_ps(c0, pair_1_2, c_1_2);

    // Instruction 2: y = y + (c3*z^3 + c4*z^4)
    y = _mm512_dpbf16_ps(y, pair_3_4, c_3_4);

    // ----------------------------------------------------------------------
    // 3. Reconstruction
    // ----------------------------------------------------------------------
    y = _mm512_mul_ps(y, m2);
    return _mm512_add_ps(exp_f, y);
}

__m512 vector_log2_bf16_grade2(__m512 x)
{
    // ----------------------------------------------------------------------
    // 0. Coefficients (Re-optimize these!)
    // Target function: log2(1.5 + x) / (0.5 + x)
    // Domain: x in [-0.6, 0.3]  (which corresponds to m in [0.9, 1.8])
    // ----------------------------------------------------------------------
    __m512 c0 = _mm512_set1_ps(1.1677292924304152);
    __m512 c1 = _mm512_set1_ps(-0.42104049354395123);
    __m512 c2 = _mm512_set1_ps(0.2588509552863443);

    // ----------------------------------------------------------------------
    // 1. Range Reduction & Mantissa Extraction (Same as Float32)
    // ----------------------------------------------------------------------
    __m512i xi = _mm512_castps_si512(x);

    // Exponent
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i    = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i bias     = _mm512_set1_epi32(127);
    exp_i            = _mm512_sub_epi32(exp_i, bias);

    // Mantissa [1.0, 2.0)
    __m512i mant_mask= _mm512_set1_epi32(0x007FFFFF);
    __m512  m = _mm512_castsi512_ps(_mm512_or_si512(
                _mm512_and_si512(xi, mant_mask),
                _mm512_set1_epi32(0x3F800000)));

    // Threshold 1.8 Logic
    float thresh = 1.8f;
    __m512i threshold_i = _mm512_set1_epi32(*(int32_t*)&thresh);
    __mmask16 k = _mm512_cmp_epi32_mask(_mm512_castps_si512(m), threshold_i, _MM_CMPINT_GE);

    // Update Exponent
    __m512i exp_bias = _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1);
    exp_i = _mm512_add_epi32(exp_i, exp_bias);

    // Update Mantissa (Multiply by 0.5 if >= 1.8)
    m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));
    
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);

    // ----------------------------------------------------------------------
    // 2. Variable Preparation
    // ----------------------------------------------------------------------
    // m1: Polynomial input (centered at 1.5). Range approx [-0.6, 0.3]
    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.5f));

    // m2: Factor input (centered at 1.0). Range approx [-0.1, 0.8]
    // This is the "z" that ensures zero at x=1.0
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));

    // ----------------------------------------------------------------------
    // 3. BF16 Polynomial Evaluation: P(m1) = c0 + c1*m1 + c2*m1^2
    // ----------------------------------------------------------------------
    
    // Compute m1^2
    __m512 m1_sq = _mm512_mul_ps(m1, m1);

    // Convert variables to BF16
    __m256bh m1_b   = _mm512_cvtneps_pbh(m1);
    __m256bh m1_sq_b = _mm512_cvtneps_pbh(m1_sq);

    // Interleave [m1, m1^2, m1, m1^2...]
    __m256i poly_lo = _mm256_unpacklo_epi16((__m256i)m1_b, (__m256i)m1_sq_b);
    __m256i poly_hi = _mm256_unpackhi_epi16((__m256i)m1_b, (__m256i)m1_sq_b);
    __m512bh poly_vars = (__m512bh)_mm512_inserti64x4(
                            _mm512_castsi256_si512(poly_lo), poly_hi, 1);

    // Prepare Coefficients [c1, c2, c1, c2...]
    __m256bh c1_b = _mm512_cvtneps_pbh(c1);
    __m256bh c2_b = _mm512_cvtneps_pbh(c2);
    
    __m256i coef_lo = _mm256_unpacklo_epi16((__m256i)c1_b, (__m256i)c2_b);
    __m256i coef_hi = _mm256_unpackhi_epi16((__m256i)c1_b, (__m256i)c2_b);
    __m512bh poly_coefs = (__m512bh)_mm512_inserti64x4(
                             _mm512_castsi256_si512(coef_lo), coef_hi, 1);

    // Dot Product: 
    // acc = c0
    // result = acc + (m1 * c1) + (m1^2 * c2)
    __m512 p_val = _mm512_dpbf16_ps(c0, poly_vars, poly_coefs);

    // ----------------------------------------------------------------------
    // 4. Final Reconstruction
    // ----------------------------------------------------------------------
    // Result = Exp + (m - 1.0) * P(m - 1.5)
    
    __m512 y = _mm512_fmadd_ps(m2, p_val, exp_f);

    return y;
}

static inline __m512 round_to_bfloat16(__m512 x)
{
    // FP32 -> BF16 (rounded to nearest-even), then BF16 -> FP32
    __m256bh bf = _mm512_cvtneps_pbh(x);   // VCVTNEPS2BF16
    return _mm512_cvtpbh_ps(bf);           // VCVTBF162PS
}

static inline __m512 truncate_to_bfloat16(__m512 x)
{
    const __m512i bf16_mask = _mm512_set1_epi32(0xFFFF0000);
    __m512i xi = _mm512_castps_si512(x);
    xi = _mm512_and_si512(xi, bf16_mask);
    return _mm512_castsi512_ps(xi);
}

__m512 vector_log2_ps_bfloat16(__m512 x)
{
    // Polynomial coefficients (degree 2)
    const __m512 c0 = _mm512_set1_ps(0.5853784754214266);
    const __m512 c1 = _mm512_set1_ps(0.9842600915737905);
    const __m512 c2 = _mm512_set1_ps(-0.33688358557766296);

    // ---- exponent extraction ----
    __m512i xi = _mm512_castps_si512(x);

    __m512i exp_i = _mm512_srli_epi32(xi,23);
    exp_i = _mm512_sub_epi32(exp_i, _mm512_set1_epi32(127));
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);

    // ---- mantissa in [1,2) ----
    __m512 m = _mm512_castsi512_ps(
        _mm512_or_si512(
            _mm512_and_si512(xi, _mm512_set1_epi32(0x007FFFFF)),
            _mm512_set1_epi32(0x3F800000)
        )
    );

    // shift to [-0.5, 0.5)
    m = _mm512_sub_ps(m, _mm512_set1_ps(1.5f));

    // ---- compute m² ----
    __m512 m2 = _mm512_mul_ps(m, m);

    // ---- convert m and m² to BF16 (separately) ----
    __m256bh m_b  = _mm512_cvtneps_pbh(m);
    __m256bh m2_b = _mm512_cvtneps_pbh(m2);

    // ---- interleave per lane: [m0, m0², m1, m1², ...] ----
    __m256i poly_lo = _mm256_unpacklo_epi16((__m256i)m_b,  (__m256i)m2_b);
    __m256i poly_hi = _mm256_unpackhi_epi16((__m256i)m_b,  (__m256i)m2_b);

    __m512bh poly_m = (__m512bh)
        _mm512_inserti64x4(
            _mm512_castsi256_si512(poly_lo), poly_hi, 1
        );

    // ---- coefficients: [c1, c2, c1, c2, ...] ----
    __m256bh c1_b = _mm512_cvtneps_pbh(c1);
    __m256bh c2_b = _mm512_cvtneps_pbh(c2);

    __m256i coef_lo = _mm256_unpacklo_epi16((__m256i)c1_b, (__m256i)c2_b);
    __m256i coef_hi = _mm256_unpackhi_epi16((__m256i)c1_b, (__m256i)c2_b);

    __m512bh coeff12 = (__m512bh)
        _mm512_inserti64x4(
            _mm512_castsi256_si512(coef_lo), coef_hi, 1
        );

    // ---- dot product: c0 + exp + c1*m + c2*m² ----
    __m512 y = _mm512_dpbf16_ps(
        _mm512_add_ps(c0, exp_f),
        poly_m,
        coeff12
    );

    return y;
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

#define EXPERIMENT_SIZE 1000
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
        __m512 v_result = vector_log2_bf16_grade2(va);

        //__m512 v_result = Sleef_log2f16_u10avx512f(va);
        //__m512 v_result = Sleef_log2f16_u35avx512f(va);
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
