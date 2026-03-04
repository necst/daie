#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <limits.h>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define VECTOR_SIZE 16  // AVX-512 processes 16 floats at a time
#ifndef POLY_GRADE
#define POLY_GRADE 9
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
    
__m512 vector_inv_avx512(__m512 x) {
#if POLY_GRADE == 6
    __m512 coeff[7] = {
        _mm512_set1_ps(0.666665959577940392f),
        _mm512_set1_ps(-0.444505753875175325f),
        _mm512_set1_ps(0.296396578440146496f),
        _mm512_set1_ps(-0.195373433595698642f),
        _mm512_set1_ps(0.129535880592183489f),
        _mm512_set1_ps(-0.105932511478151165f),
        _mm512_set1_ps(0.0727138449995787112f),
    };
#elif POLY_GRADE == 7
    __m512 coeff[8] = {
        _mm512_set1_ps(0.666665959976620925f),
        _mm512_set1_ps(-0.44444214597481313f),
        _mm512_set1_ps(0.296396535391353577f),
        _mm512_set1_ps(-0.197663489741911197f),
        _mm512_set1_ps(0.129536511899777163f),
        _mm512_set1_ps(-0.0857785059753694706f),
        _mm512_set1_ps(0.0727116566368499057f),
        _mm512_set1_ps(-0.0499088994029067631f),
    };
#elif POLY_GRADE == 8
    __m512 coeff[9] = {
        _mm512_set1_ps(0.666666687550986237f),
        _mm512_set1_ps(-0.444442147287132661f),
        _mm512_set1_ps(0.296291756826901675f),
        _mm512_set1_ps(-0.197663431991547012f),
        _mm512_set1_ps(0.131841813175808092f),
        _mm512_set1_ps(-0.0857791066338371294f),
        _mm512_set1_ps(0.0567270358165310601f),
        _mm512_set1_ps(-0.0499071831276490518f),
        _mm512_set1_ps(0.0342553277069831755f),
    };
#elif POLY_GRADE == 9
    __m512 coeff[10] = {
        _mm512_set1_ps(0.666666687536081048f),
        _mm512_set1_ps(-0.444444526623654634f),
        _mm512_set1_ps(0.29629175945033398f),
        _mm512_set1_ps(-0.197523833767444312f),
        _mm512_set1_ps(0.131841744961461671f),
        _mm512_set1_ps(-0.0879570023925664579f),
        _mm512_set1_ps(0.0567275815724073082f),
        _mm512_set1_ps(-0.0374611305644436884f),
        _mm512_set1_ps(0.0342540022092024318f),
        _mm512_set1_ps(-0.0235109744065476051f),
    };
#elif POLY_GRADE == 10
    __m512 coeff[11] = {
        _mm512_set1_ps(0.666666666050510281f),
        _mm512_set1_ps(-0.444444526564061082f),
        _mm512_set1_ps(0.296296486628607247f),
        _mm512_set1_ps(-0.197523837895035942f),
        _mm512_set1_ps(0.131677857200598464f),
        _mm512_set1_ps(-0.0879569281433838501f),
        _mm512_set1_ps(0.0586943818193747871f),
        _mm512_set1_ps(-0.0374616112060816436f),
        _mm512_set1_ps(0.024700257384549066f),
        _mm512_set1_ps(-0.0235099600413569039f),
        _mm512_set1_ps(0.0161364217257831954f),
    };
#elif POLY_GRADE == 11
    __m512 coeff[12] = {
        _mm512_set1_ps(0.666666666051030532f),
        _mm512_set1_ps(-0.444444441598090489f),
        _mm512_set1_ps(0.296296486491945454f),
        _mm512_set1_ps(-0.197531202157141372f),
        _mm512_set1_ps(0.131677862698099807f),
        _mm512_set1_ps(-0.0877801727348770933f),
        _mm512_set1_ps(0.0586943067978932323f),
        _mm512_set1_ps(-0.0391787914839725054f),
        _mm512_set1_ps(0.0247006655335737652f),
        _mm512_set1_ps(-0.0162591030516601176f),
        _mm512_set1_ps(0.0161356587357275212f),
        _mm512_set1_ps(-0.0110748623001751083f),
    };
#elif POLY_GRADE == 12
    __m512 coeff[13] = {
        _mm512_set1_ps(0.666666666684837206f),
        _mm512_set1_ps(-0.44444444160041624f),
        _mm512_set1_ps(0.296296288729724189f),
        _mm512_set1_ps(-0.197531201921957528f),
        _mm512_set1_ps(0.13168775154181242f),
        _mm512_set1_ps(-0.0877801791838694057f),
        _mm512_set1_ps(0.0585149757626976866f),
        _mm512_set1_ps(-0.0391787210370729694f),
        _mm512_set1_ps(0.0261610413752282681f),
        _mm512_set1_ps(-0.0162594333730413029f),
        _mm512_set1_ps(0.0106831819754303146f),
        _mm512_set1_ps(-0.0110743076558697303f),
        _mm512_set1_ps(0.00760099001727907765f),
    };
#elif POLY_GRADE == 13
    __m512 coeff[14] = {
        _mm512_set1_ps(0.666666666684820886f),
        _mm512_set1_ps(-0.444444444540807282f),
        _mm512_set1_ps(0.296296288735736824f),
        _mm512_set1_ps(-0.197530849045023882f),
        _mm512_set1_ps(0.131687751195289804f),
        _mm512_set1_ps(-0.0877921779870241559f),
        _mm512_set1_ps(0.0585149828721524892f),
        _mm512_set1_ps(-0.0390050100925249527f),
        _mm512_set1_ps(0.0261609767958952272f),
        _mm512_set1_ps(-0.0174755064175173523f),
        _mm512_set1_ps(0.0106834479417090098f),
        _mm512_set1_ps(-0.00700567138380159271f),
        _mm512_set1_ps(0.00760058471020769438f),
        _mm512_set1_ps(-0.00521660634520795721f),
    };
#elif POLY_GRADE == 14
    __m512 coeff[15] = {
        _mm512_set1_ps(0.666666666666129504f),
        _mm512_set1_ps(-0.444444444540738393f),
        _mm512_set1_ps(0.296296296586125107f),
        _mm512_set1_ps(-0.197530849053867807f),
        _mm512_set1_ps(0.131687217356771719f),
        _mm512_set1_ps(-0.087792177658083656f),
        _mm512_set1_ps(0.0585285072703442127f),
        _mm512_set1_ps(-0.0390050153406606842f),
        _mm512_set1_ps(0.0259986767092642776f),
        _mm512_set1_ps(-0.0174754658898661173f),
        _mm512_set1_ps(0.0116789394063573793f),
        _mm512_set1_ps(-0.00700582061070717695f),
        _mm512_set1_ps(0.00458377623171839308f),
        _mm512_set1_ps(-0.00521639659397747733f),
        _mm512_set1_ps(0.00358059886240492779f),
    };
#elif POLY_GRADE == 15
    __m512 coeff[16] = {
        _mm512_set1_ps(0.666666666666132057f),
        _mm512_set1_ps(-0.444444444441154218f),
        _mm512_set1_ps(0.296296296585079f),
        _mm512_set1_ps(-0.197530864855401139f),
        _mm512_set1_ps(0.131687217428800435f),
        _mm512_set1_ps(-0.0877914570708416969f),
        _mm512_set1_ps(0.0585285054152356043f),
        _mm512_set1_ps(-0.0390194278434389669f),
        _mm512_set1_ps(0.0259986994018945317f),
        _mm512_set1_ps(-0.0173281301008987483f),
        _mm512_set1_ps(0.0116787972750930346f),
        _mm512_set1_ps(-0.00780951535498310926f),
        _mm512_set1_ps(0.00458421657731727852f),
        _mm512_set1_ps(-0.00299065189098911711f),
        _mm512_set1_ps(0.0035800641511262582f),
        _mm512_set1_ps(-0.00245906390259275232f),
    };
#elif POLY_GRADE == 16
    __m512 coeff[17] = {
        _mm512_set1_ps(0.666666666666698271f),
        _mm512_set1_ps(-0.444444444441250086f),
        _mm512_set1_ps(0.296296296277093141f),
        _mm512_set1_ps(-0.197530864840188169f),
        _mm512_set1_ps(0.13168724473425078f),
        _mm512_set1_ps(-0.0877914577651194294f),
        _mm512_set1_ps(0.0585275880309315197f),
        _mm512_set1_ps(-0.0390194139400420123f),
        _mm512_set1_ps(0.0260137696295612564f),
        _mm512_set1_ps(-0.0173282724716898005f),
        _mm512_set1_ps(0.0115448474330498933f),
        _mm512_set1_ps(-0.00780873712954696566f),
        _mm512_set1_ps(0.00524175937812164545f),
        _mm512_set1_ps(-0.00299281228198363487f),
        _mm512_set1_ps(0.0019037453173736923f),
        _mm512_set1_ps(-0.00245667067204752418f),
        _mm512_set1_ps(0.00173215885217414172f),
    };
#elif POLY_GRADE == 17
    __m512 coeff[18] = {
        _mm512_set1_ps(0.666666666666689944f),
        _mm512_set1_ps(-0.444444444439558661f),
        _mm512_set1_ps(0.296296296281535476f),
        _mm512_set1_ps(-0.197530865177177023f),
        _mm512_set1_ps(0.131687244346347959f),
        _mm512_set1_ps(-0.0877914382343359112f),
        _mm512_set1_ps(0.0585276008953140234f),
        _mm512_set1_ps(-0.0390199210180753459f),
        _mm512_set1_ps(0.0260135606516114712f),
        _mm512_set1_ps(-0.0173213044313051123f),
        _mm512_set1_ps(0.0115466869407825617f),
        _mm512_set1_ps(-0.00786296183189088595f),
        _mm512_set1_ps(0.00523280601267461266f),
        _mm512_set1_ps(-0.00275285233322097086f),
        _mm512_set1_ps(0.00192639995276494905f),
        _mm512_set1_ps(-0.00301935760228379474f),
        _mm512_set1_ps(0.00170890524225144171f),
        _mm512_set1_ps(0.00054263873528741268f),
    };
#elif POLY_GRADE == 18
    __m512 coeff[19] = {
        _mm512_set1_ps(0.66666666666675789f),
        _mm512_set1_ps(-0.44444444443913772f),
        _mm512_set1_ps(0.296296296233301615f),
        _mm512_set1_ps(-0.197530865258774002f),
        _mm512_set1_ps(0.131687249902119857f),
        _mm512_set1_ps(-0.0877914335997796447f),
        _mm512_set1_ps(0.0585273569587789894f),
        _mm512_set1_ps(-0.0390200395227033314f),
        _mm512_set1_ps(0.0260188846787473352f),
        _mm512_set1_ps(-0.0173196951185470537f),
        _mm512_set1_ps(0.0114818133457400464f),
        _mm512_set1_ps(-0.00787536901778337038f),
        _mm512_set1_ps(0.005694837030640801f),
        _mm512_set1_ps(-0.00269835753664769912f),
        _mm512_set1_ps(1.65340375648161644e-05f),
        _mm512_set1_ps(-0.00314636256187485327f),
        _mm512_set1_ps(0.00595135578382517249f),
        _mm512_set1_ps(0.000664498401915604008f),
        _mm512_set1_ps(-0.00391494362098842273f),
    };
#else
#error "Unsupported POLY_GRADE. Supported range: 6..18"
#endif

    __m512i xi = _mm512_castps_si512(x);

    // 1. Extract exponent and build reciprocal power-of-two scale.
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i    = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i recip_exp_i = _mm512_sub_epi32(_mm512_set1_epi32(254), exp_i);
    __m512 recip_scale = _mm512_castsi512_ps(_mm512_slli_epi32(recip_exp_i, 23));

    // 2. Extract Mantissa [1.0, 2.0)
    __m512i mant_mask= _mm512_set1_epi32(0x007FFFFF);
    __m512  m = _mm512_castsi512_ps(_mm512_or_si512(
                _mm512_and_si512(xi, mant_mask),
                _mm512_set1_epi32(0x3F800000)));

    // 3. Get sign
    __m512i sign_mask = _mm512_set1_epi32(0x80000000);
    __m512i sign_i    = _mm512_and_si512(xi, sign_mask);
    
    // 4. Polynomial evaluation on shifted variable z = m - 1.5.
    __m512 z = _mm512_sub_ps(m, _mm512_set1_ps(1.5f));
    __m512 y = _mm512_fmadd_ps(coeff[POLY_GRADE], z, coeff[POLY_GRADE-1]);

    for(int i = POLY_GRADE - 2; i >= 0; i--){
        y = _mm512_fmadd_ps(z, y, coeff[i]); 
    }

    // 5. Combine polynomial reciprocal mantissa with reciprocal exponent scale.
    __m512 result = _mm512_mul_ps(y, recip_scale);
    __m512i result_i = _mm512_xor_si512(_mm512_castps_si512(result), sign_i);
    result = _mm512_castsi512_ps(result_i);

    return result;
}

static inline __m512 selected_inv_impl(__m512 x) {
#if defined(INV_IMPL_DIV)
    return _mm512_div_ps(_mm512_set1_ps(1.0f), x);
#elif defined(INV_IMPL_RCP14)
    return _mm512_rcp14_ps(x);
#else
    return vector_inv_avx512(x);
#endif
}

static inline const char *selected_inv_name(void) {
#if defined(INV_IMPL_DIV)
    return "_mm512_div_ps(1.0f, x)";
#elif defined(INV_IMPL_RCP14)
    return "_mm512_rcp14_ps";
#else
    return "vector_inv_avx512(poly)";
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
    printf("Inv implementation: %s\n", selected_inv_name());

    // ---- Fill input array ----
    float epsilon = 20000.0f / EXPERIMENT_SIZE;
    for (int i = 0; i < EXPERIMENT_SIZE * VECTOR_SIZE; i++) {
        a[i] = 1.0f + epsilon * (i + 1);
    }

    FILE *csv = fopen("inv_debug.csv", "w");
    fprintf(csv, "input,simd,scalar,delta,ulp_diff,ulp_bf16\n");

    for (int i = 0; i < EXPERIMENT_SIZE; i++) {
        __m512 va       = _mm512_loadu_ps(a + i * VECTOR_SIZE);
        __m512 v_result = selected_inv_impl(va);
        _mm512_storeu_ps(result, v_result);

        for (int j = 0; j < VECTOR_SIZE; j++)
            result2[j] = 1.0f / a[i * VECTOR_SIZE + j];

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
            __m512 v_result = selected_inv_impl(va);
            sink += _mm_cvtss_f32(_mm512_castps512_ps128(v_result));
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        simd_times[rep] = ns_since(&t1, &t2);
    }

    for (int rep = 0; rep < TIMING_REPEATS; rep++) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        for (int i = 0; i < EXPERIMENT_SIZE; i++) {
            for (int j = 0; j < VECTOR_SIZE; j++) {
                sink += 1.0f / a[i * VECTOR_SIZE + j];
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
