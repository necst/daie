/* highway_wrap.h
 *
 * Cross-arch C-callable declarations for Google Highway's portable SIMD math
 * plus the __m512-style adapter macro the harnesses register through
 * vec_impl_t. Symbols are width-agnostic (`hwy_exp_f32` etc.) — the wrapper
 * TU picks the right lane count from DAIE_VECTOR_SIZE at compile time, so
 * the same header serves both NEON (4 lanes) and AVX-512 (16 lanes) builds.
 *
 * Gated on DAIE_ENABLE_HIGHWAY so builds that don't link the wrapper TU
 * compile unchanged.
 */
#ifndef DAIE_HIGHWAY_WRAP_H
#define DAIE_HIGHWAY_WRAP_H

#if defined(DAIE_ENABLE_HIGHWAY)

#include "DAIE.h"  /* gives __m512 (real or NEON-shimmed) and load/store ps */

#ifdef __cplusplus
extern "C" {
#endif

void hwy_exp_f32(const float* in, float* out);
void hwy_exp2_f32(const float* in, float* out);
void hwy_exp10_f32(const float* in, float* out);
void hwy_log_f32(const float* in, float* out);
void hwy_log10_f32(const float* in, float* out);
void hwy_log2_f32(const float* in, float* out);

void hwy_fastexp_f32(const float* in, float* out);
void hwy_fastexp2_f32(const float* in, float* out);
void hwy_fastexp10_f32(const float* in, float* out);
void hwy_fastlog_f32(const float* in, float* out);
void hwy_fastlog10_f32(const float* in, float* out);
void hwy_fastlog2_f32(const float* in, float* out);

void hwy_inv_f32(const float* in, float* out);
void hwy_fastinv_f32(const float* in, float* out);

#ifdef __cplusplus
}
#endif

#define DAIE_HWY_DECLARE_ADAPTER(NAME, WRAPPED)                       \
    static __m512 NAME(__m512 x) {                                    \
        float in[DAIE_VECTOR_SIZE], out[DAIE_VECTOR_SIZE];            \
        _mm512_storeu_ps(in, x);                                      \
        WRAPPED(in, out);                                             \
        return _mm512_loadu_ps(out);                                  \
    }

#endif /* DAIE_ENABLE_HIGHWAY */

#endif /* DAIE_HIGHWAY_WRAP_H */
