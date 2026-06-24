/* Micro-benchmark: daie_log2_unsafe (multiply path) vs
 * daie_log2_bitreduce_unsafe (integer bit-trick path).
 *
 * Builds both impls, applies each to the same large array of fp32 inputs
 * many times, measures wall-clock + computes throughput. Also verifies
 * that for finite x > 0 in [1e-9, 64) the two impls produce bit-identical
 * output (they must, since the reduced mantissa is bit-exact equivalent).
 */

#include "DAIE.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__m512 daie_log2_unsafe(__m512);
__m512 daie_log2_bitreduce_unsafe(__m512);

#define LANES ((int)DAIE_VECTOR_SIZE)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Marker used to keep the compiler from hoisting/eliminating the loop. */
static volatile float sink;

static double run_bench(const char *label,
                        __m512 (*fn)(__m512),
                        const float *in,
                        float *out,
                        size_t n_floats,
                        int reps) {
    double best = 1e30;
    for (int trial = 0; trial < 5; ++trial) {
        double t0 = now_sec();
        for (int r = 0; r < reps; ++r) {
            for (size_t i = 0; i < n_floats; i += LANES) {
                __m512 x = _mm512_loadu_ps(in + i);
                __m512 y = fn(x);
                _mm512_storeu_ps(out + i, y);
            }
        }
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
        sink = out[(reps * 7919u) % n_floats];
    }
    double total_ops = (double)reps * (double)n_floats;
    double mops = total_ops / best / 1e6;
    printf("  %-36s  best=%7.4f s   throughput=%8.2f Mlog2/s\n",
           label, best, mops);
    return best;
}

static uint32_t ulp_u32(float a, float b) {
    union { float f; uint32_t u; } ua, ub;
    ua.f = a; ub.f = b;
    int32_t da = (int32_t)ua.u;
    int32_t db = (int32_t)ub.u;
    int32_t d = da - db;
    return (uint32_t)(d < 0 ? -d : d);
}

int main(void) {
    /* Inputs: a log-uniform sample over [1e-9, 64) — same range the
     * existing per-grade selection uses for ranking polynomials. */
    const size_t N = 1u << 20;            /* ~1M floats */
    const int    REPS = 200;
    float *in  = (float*)aligned_alloc(64, N * sizeof(float));
    float *out_a = (float*)aligned_alloc(64, N * sizeof(float));
    float *out_b = (float*)aligned_alloc(64, N * sizeof(float));
    if (!in || !out_a || !out_b) { fprintf(stderr, "alloc failed\n"); return 1; }

    srand(0xC0FFEEu);
    const float lo = 1e-9f, hi = 64.0f;
    const float log_lo = logf(lo), log_hi = logf(hi);
    for (size_t i = 0; i < N; ++i) {
        float u = (float)rand() / (float)RAND_MAX;
        in[i] = expf(log_lo + u * (log_hi - log_lo));
    }

    printf("DAIE_VECTOR_SIZE = %d  N = %zu floats  reps = %d  total = %.2f Glog2\n",
           LANES, N, REPS, (double)REPS * (double)N / 1e9);

    /* Warm caches. */
    for (size_t i = 0; i < N; i += LANES) {
        _mm512_storeu_ps(out_a + i, daie_log2_unsafe(_mm512_loadu_ps(in + i)));
        _mm512_storeu_ps(out_b + i, daie_log2_bitreduce_unsafe(_mm512_loadu_ps(in + i)));
    }

    /* Bit-equivalence check. */
    size_t mismatch = 0, max_ulp = 0;
    for (size_t i = 0; i < N; ++i) {
        if (memcmp(&out_a[i], &out_b[i], sizeof(float)) != 0) {
            mismatch++;
            uint32_t u = ulp_u32(out_a[i], out_b[i]);
            if (u > max_ulp) max_ulp = u;
        }
    }
    printf("bit-exact comparison vs original: %zu / %zu mismatches", mismatch, N);
    if (mismatch) printf(" (max ulp = %zu)", max_ulp);
    printf("\n\n");

    printf("=== throughput (best of 5 trials, lower-is-better wall time) ===\n");
    double t_mul = run_bench("daie_log2_unsafe (multiply path)",
                             daie_log2_unsafe, in, out_a, N, REPS);
    double t_bit = run_bench("daie_log2_bitreduce_unsafe (bit)",
                             daie_log2_bitreduce_unsafe, in, out_b, N, REPS);

    printf("\nspeedup (bit / multiply): %.3fx wall time -> %+.1f%% throughput\n",
           t_bit / t_mul, 100.0 * (t_mul / t_bit - 1.0));

    free(in); free(out_a); free(out_b);
    return 0;
}
