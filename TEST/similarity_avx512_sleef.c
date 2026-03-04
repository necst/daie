#include "common.h"
#include <immintrin.h>
#include <sleef.h>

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
    return Sleef_log2f16_u35avx512f(x);
}
