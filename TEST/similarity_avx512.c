#include "common.h"
#include <immintrin.h>

// compute marginal and joint histograms
void compute_histograms(int rows, int columns, uint8_t *img1, uint8_t *img2, uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint);

// entropy and MI
float entropy(uint32_t* histogram, int histo_len, int img_size);
float MI(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint, int img_size);
__m512 vector_log2_avx512(__m512 x);

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s <rows> <columns>\n", argv[0]);
        return 1;
    }

    int rows = atoi(argv[1]);
    int columns = atoi(argv[2]);
    // Seed random number generator
    srand(time(NULL));

    // Allocate memory for matrices
    uint8_t *matrix1 = (uint8_t *)malloc(rows * columns * sizeof(uint8_t));
    uint8_t *matrix2 = (uint8_t *)malloc(rows * columns * sizeof(uint8_t));

    // Generate matrices
    generate_matrix(matrix1, rows, columns);
    generate_matrix(matrix2, rows, columns);

    uint32_t *marginal_x = (uint32_t *) malloc(SIZE * sizeof(uint32_t));
    uint32_t *marginal_y = (uint32_t *) malloc(SIZE * sizeof(uint32_t));
    uint32_t *joint = (uint32_t *) malloc(SIZE * SIZE * sizeof(uint32_t));
    double histogram_times[repeat];
    double mi_times[repeat];

    for(int i = 0; i < repeat; i++){
        double t0 = omp_get_wtime();
        compute_histograms(rows, columns, matrix1, matrix2, marginal_x, marginal_y, joint);
        double t1 = omp_get_wtime();
        float mi = MI(marginal_x, marginal_y, joint, rows * columns);
        double t2 = omp_get_wtime();

        histogram_times[i] = (t1 - t0) * 1000.0;
        mi_times[i] = (t2 - t1) * 1000.0;

        if(verbose){
            print_histos(marginal_x, marginal_y, joint);
            printf("MI: %.2f\n", mi);
        }
        (void)mi;
    }

    print_timing_summary(histogram_times, mi_times, repeat);

    free(matrix1);
    free(matrix2);
    free(marginal_x);
    free(marginal_y);
    free(joint);

    return 0;
}

void compute_histograms(int rows, int columns, uint8_t *img1, uint8_t *img2, uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint){
    const int total = rows * columns;
    const __m512i vzero = _mm512_setzero_si512();

    int i = 0;
    for (; i + 16 <= SIZE; i += 16) {
        _mm512_storeu_si512((__m512i*)&marginal_x[i], vzero);
        _mm512_storeu_si512((__m512i*)&marginal_y[i], vzero);
    }
    for (; i < SIZE; i++) {
        marginal_x[i] = 0;
        marginal_y[i] = 0;
    }

    const int joint_len = SIZE * SIZE;
    i = 0;
    for (; i + 16 <= joint_len; i += 16) {
        _mm512_storeu_si512((__m512i*)&joint[i], vzero);
    }
    for (; i < joint_len; i++) {
        joint[i] = 0;
    }

    const __m512i vsize = _mm512_set1_epi32(SIZE);
    uint32_t a_idx[16] __attribute__((aligned(64)));
    uint32_t b_idx[16] __attribute__((aligned(64)));
    uint32_t j_idx[16] __attribute__((aligned(64)));

    int p = 0;
    for (; p + 16 <= total; p += 16) {
        __m128i a8 = _mm_loadu_si128((const __m128i*)(img1 + p));
        __m128i b8 = _mm_loadu_si128((const __m128i*)(img2 + p));

        __m512i a32 = _mm512_cvtepu8_epi32(a8);
        __m512i b32 = _mm512_cvtepu8_epi32(b8);
        __m512i j32 = _mm512_add_epi32(_mm512_mullo_epi32(a32, vsize), b32);

        _mm512_store_si512((__m512i*)a_idx, a32);
        _mm512_store_si512((__m512i*)b_idx, b32);
        _mm512_store_si512((__m512i*)j_idx, j32);

        for (int lane = 0; lane < 16; lane++) {
            marginal_x[a_idx[lane]]++;
            marginal_y[b_idx[lane]]++;
            joint[j_idx[lane]]++;
        }
    }

    for (; p < total; p++) {
        uint8_t a = img1[p];
        uint8_t b = img2[p];
        marginal_x[a]++;
        marginal_y[b]++;
        joint[SIZE * a + b]++;
    }
}

float entropy(uint32_t* histogram, int histo_len, int img_size){
    const __m512 inv_img_size = _mm512_set1_ps(1.0f / (float)img_size);
    const __m512 vone = _mm512_set1_ps(1.0f);
    __m512 vacc = _mm512_setzero_ps();
    const __m512i vzero_i = _mm512_setzero_si512();

    int i = 0;
    for (; i + 16 <= histo_len; i += 16) {
        __m512i counts_i = _mm512_loadu_si512((const __m512i*)&histogram[i]);
        __mmask16 nonzero = _mm512_cmpneq_epi32_mask(counts_i, vzero_i);

        __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(counts_i), inv_img_size);
        __m512 p_safe = _mm512_mask_mov_ps(vone, nonzero, p);
        __m512 logp = vector_log2_avx512(p_safe);
        __m512 term = _mm512_mul_ps(p, logp);

        vacc = _mm512_mask_sub_ps(vacc, nonzero, vacc, term);
    }

    float partial[16] __attribute__((aligned(64)));
    _mm512_store_ps(partial, vacc);
    float e = 0.0f;
    for (int k = 0; k < 16; k++) {
        e += partial[k];
    }

    if (i < histo_len) {
        const int rem = histo_len - i;
        const __mmask16 tail_mask = (1u << rem) - 1u;
        __m512i counts_i = _mm512_maskz_loadu_epi32(tail_mask, (const void*)&histogram[i]);
        __mmask16 nonzero = _mm512_cmpneq_epi32_mask(counts_i, vzero_i) & tail_mask;

        __m512 p = _mm512_mul_ps(_mm512_cvtepi32_ps(counts_i), inv_img_size);
        __m512 p_safe = _mm512_mask_mov_ps(vone, nonzero, p);
        __m512 logp = vector_log2_avx512(p_safe);
        __m512 term = _mm512_mul_ps(p, logp);
        __m512 vtail = _mm512_mask_sub_ps(_mm512_setzero_ps(), nonzero, _mm512_setzero_ps(), term);

        _mm512_store_ps(partial, vtail);
        for (int k = 0; k < 16; k++) {
            e += partial[k];
        }
    }

    return e;
}

float MI(uint32_t *marginal_x, uint32_t *marginal_y, uint32_t *joint, int img_size){
    // MI = H(x)+H(y)-H(x,y)
    float Hx = entropy(marginal_x, SIZE, img_size);
    float Hy = entropy(marginal_y, SIZE, img_size);
    float Hxy = entropy(joint, SIZE*SIZE, img_size);
    //printf("Hx = %.2f, Hy = %.2f, Hxy = %.2f\n", Hx, Hy, Hxy);
    return Hx + Hy - Hxy;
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
    
    // 3. Range Reduction (Threshold 1.5)
    float thresh = 1.5f;
    __m512i threshold_i = _mm512_set1_epi32(*(int32_t*)&thresh);
    
    // Check if m >= 1.5
    __mmask16 k = _mm512_cmp_epi32_mask(_mm512_castps_si512(m), threshold_i, _MM_CMPINT_GE);

    // Update Exponent: Add 1 if m >= 1.5
    __m512i exp_bias = _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1);
    exp_i = _mm512_add_epi32(exp_i, exp_bias);

    // Update Mantissa: Multiply by 0.5 if m >= 1.5
    m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));

    // 4. Polynomial Evaluation

    // m1 for polynomial evaluation corresponds to (m - 1.125)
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
