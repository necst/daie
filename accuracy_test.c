/*
 * accuracy_test.c
 *
 * Single-invocation accuracy + throughput harness.
 *
 * Per backend (arm fp32 / arm bf16 / avx512 fp32 / avx512 bf16) this binary
 * sweeps the full input bit-pattern range for inv / exp2 / log2 and emits:
 *   - one accuracy.csv row per (function, candidate) using scalar libm
 *     (rounded to bf16 in bf16 builds) as the universal reference.
 *   - 512 error_by_input_area.csv rows per (function, candidate), one for
 *     each input sign-bit / exponent-field combination.
 *   - one throughput.csv row per (function, candidate) AND one for the
 *     reference itself, measured on the same sweep.
 *
 * Candidates always exhaustively enumerated; SLEEF u35 / u10 variants are
 * included when DAIE_ENABLE_SLEEF is defined and a corresponding intrinsic
 * exists at the active vector width.
 *
 * CLI: accuracy_test --csv accuracy.csv
 *      --error-by-area error_by_input_area.csv
 *      --throughput throughput.csv [--machine NAME]
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "DAIE.h"

#if defined(DAIE_ENABLE_SLEEF)
#include <sleef.h>
#endif

#if defined(DAIE_ENABLE_HIGHWAY)
#include "highway_wrap.h"
#endif

#define VECTOR_SIZE DAIE_VECTOR_SIZE
#define INPUT_AREA_COUNT 512u

#if !defined(DAIE_PRECISION_NAME)
#define DAIE_PRECISION_NAME "fp32"
#endif

#if defined(DAIE_VECTOR_SIZE) && DAIE_VECTOR_SIZE == 4u
#define DAIE_ISA_NAME "neon"
#else
#define DAIE_ISA_NAME "avx512"
#endif

#if !defined(DAIE_INPUT_BITS_END)
#if defined(DAIE_PRECISION_BF16)
#define DAIE_INPUT_BITS_END 0x10000ull
#else
#define DAIE_INPUT_BITS_END 0x100000000ull
#endif
#endif

typedef __m512 (*vec_impl_t)(__m512);

typedef enum {
    FUNC_INV = 0,
    FUNC_EXP2 = 1,
    FUNC_LOG2 = 2,
    FUNC_COUNT = 3,
} function_id_t;

typedef enum {
    CLASS_NEG_INF = 0,
    CLASS_NEG_FINITE = 1,
    CLASS_NEG_ZERO = 2,
    CLASS_POS_ZERO = 3,
    CLASS_POS_FINITE = 4,
    CLASS_POS_INF = 5,
    CLASS_NAN = 6,
} value_class_t;

typedef struct {
    const char *name;         // implementation symbol, e.g. "daie_inv"
    const char *library;      // "daie" | "sleef" | "libm"
    const char *variant;      // "safe" | "unsafe" | "u35" | "u10" | "reference"
    vec_impl_t impl;
} candidate_t;

typedef struct {
    function_id_t id;
    const char *func_name;
    const char *reference_name;
    vec_impl_t reference;
    int candidate_count;
    candidate_t candidates[8];
} function_spec_t;

typedef struct {
    uint64_t total;
    uint64_t finite_pairs;
    uint64_t exact_bit_matches;
    uint64_t exact_value_matches;
    uint64_t class_mismatches;
    uint64_t finite_unequal;
    uint64_t nan_payload_mismatches;
    uint64_t zero_sign_mismatches;
    uint64_t inf_sign_mismatches;
    uint64_t finite_sign_mismatches;
    long double ulp_sum;
    long double bf16_ulp_sum;
    uint32_t max_ulp;
    uint32_t max_bf16_ulp;
    uint32_t worst_input_bits;
    uint32_t worst_candidate_bits;
    uint32_t worst_reference_bits;
} stats_t;

typedef struct {
    uint64_t total_values;
    uint64_t finite_pairs;
    long double ulp_sum;
    long double bf16_ulp_sum;
} input_area_stats_t;

typedef struct {
    double seconds;
    uint64_t vectors;
    uint64_t elements;
    uint32_t checksum;
} throughput_t;

/* ------------------------------------------------------------------ */
/* Bit helpers                                                         */
/* ------------------------------------------------------------------ */

static inline float bits_to_float(uint32_t bits) {
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}
static inline uint32_t float_to_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}
static inline uint32_t input_bits_to_float_bits(uint32_t bits) {
#if defined(DAIE_PRECISION_BF16)
    return (bits & 0xffffu) << 16;
#else
    return bits;
#endif
}
static inline uint32_t round_fp32_to_bf16_bits(uint32_t bits) {
    uint32_t exp = bits & 0x7F800000u;
    if (exp == 0x7F800000u) {  /* nan / inf */
        uint32_t mant = bits & 0x007FFFFFu;
        if (mant != 0) {
            /* NaN: preserve sign, force quiet bit, drop low 16 bits. */
            return (bits & 0xFFFF0000u) | 0x00400000u;
        }
        return bits & 0xFFFF0000u;
    }
    /* IEEE round-to-nearest-even on the low 16 bits. */
    uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return (bits + rounding_bias) & 0xFFFF0000u;
}
#if defined(DAIE_PRECISION_BF16)
static inline float round_fp32_to_bf16(float v) {
    return bits_to_float(round_fp32_to_bf16_bits(float_to_bits(v)));
}
#endif
static inline uint32_t float_to_ordered_uint(float value) {
    uint32_t bits = float_to_bits(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
static inline uint32_t ulp_diff_u32(float a, float b) {
    uint32_t oa = float_to_ordered_uint(a);
    uint32_t ob = float_to_ordered_uint(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}
static inline uint32_t bf16_ulp_diff(float a, float b) {
    uint32_t ab = round_fp32_to_bf16_bits(float_to_bits(a)) >> 16;
    uint32_t bb = round_fp32_to_bf16_bits(float_to_bits(b)) >> 16;
    uint32_t oa = (ab & 0x8000u) ? (~ab & 0xFFFFu) : (ab ^ 0x8000u);
    uint32_t ob = (bb & 0x8000u) ? (~bb & 0xFFFFu) : (bb ^ 0x8000u);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}
static inline value_class_t classify(float v) {
    if (isnan(v)) return CLASS_NAN;
    if (isinf(v)) return v < 0 ? CLASS_NEG_INF : CLASS_POS_INF;
    if (v == 0.0f) {
        uint32_t bits = float_to_bits(v);
        return (bits & 0x80000000u) ? CLASS_NEG_ZERO : CLASS_POS_ZERO;
    }
    return v < 0.0f ? CLASS_NEG_FINITE : CLASS_POS_FINITE;
}
static double elapsed_seconds(const struct timespec *a,
                              const struct timespec *b) {
    return (double)(b->tv_sec - a->tv_sec) +
           (double)(b->tv_nsec - a->tv_nsec) / 1e9;
}

/* ------------------------------------------------------------------ */
/* Reference & DAIE impls                                              */
/* ------------------------------------------------------------------ */

#if defined(DAIE_PRECISION_BF16)
#define DAIE_INV_SAFE  inv_avx512
#define DAIE_EXP2_SAFE exp2_avx512
#define DAIE_LOG2_SAFE log2_avx512
#define DAIE_INV_UNSAFE  inv_neon_bf16_unsafe
#define DAIE_EXP2_UNSAFE exp2_neon_bf16_unsafe
#define DAIE_LOG2_UNSAFE log2_neon_bf16_unsafe
#else
#define DAIE_INV_SAFE  daie_inv
#define DAIE_EXP2_SAFE daie_exp2
#define DAIE_LOG2_SAFE daie_log2
#define DAIE_INV_UNSAFE  daie_inv_unsafe
#define DAIE_EXP2_UNSAFE daie_exp2_unsafe
#define DAIE_LOG2_UNSAFE daie_log2_unsafe
#endif

/* Wrappers used to live here, but the renamed externs (daie_inv,
 * daie_inv_unsafe, ...) already have the vec_impl_t signature, so the
 * candidate registration passes the DAIE_*_SAFE / DAIE_*_UNSAFE macros
 * directly. The macros let bf16 builds swap in the *_neon_bf16 names. */

/* Scalar libm reference. In bf16 builds, round the result to bf16 so the
 * comparison against a bf16 candidate sees a bf16-quantized oracle. */
static inline float ref_inv_scalar(float x) {
    float y = 1.0f / x;
#if defined(DAIE_PRECISION_BF16)
    y = round_fp32_to_bf16(y);
#endif
    return y;
}
static inline float ref_exp2_scalar(float x) {
    float y = exp2f(x);
#if defined(DAIE_PRECISION_BF16)
    y = round_fp32_to_bf16(y);
#endif
    return y;
}
static inline float ref_log2_scalar(float x) {
    float y = log2f(x);
#if defined(DAIE_PRECISION_BF16)
    y = round_fp32_to_bf16(y);
#endif
    return y;
}

#define REF_VEC_FN(NAME, SCALAR)                            \
    static __m512 NAME(__m512 x) {                          \
        float buf[VECTOR_SIZE];                             \
        _mm512_storeu_ps(buf, x);                           \
        for (unsigned i = 0; i < VECTOR_SIZE; ++i) {        \
            buf[i] = SCALAR(buf[i]);                        \
        }                                                   \
        return _mm512_loadu_ps(buf);                        \
    }

REF_VEC_FN(ref_inv_vec,  ref_inv_scalar)
REF_VEC_FN(ref_exp2_vec, ref_exp2_scalar)
REF_VEC_FN(ref_log2_vec, ref_log2_scalar)

/* "Native" reciprocal: one hardware fp32 vector divide of 1.0 by x, with no
 * Newton-Raphson refinement loop and no library wrapper. In bf16 builds we
 * use the same fp32 divide and round the result back to bf16, matching the
 * precision of the other bf16 candidates. */
#if defined(DAIE_PRECISION_BF16) && (defined(__aarch64__) || defined(__ARM_NEON))
static __m512 native_inv_vec(__m512 x) {
    return vcvt_bf16_f32(vdivq_f32(vdupq_n_f32(1.0f), vcvt_f32_bf16(x)));
}
#define DAIE_NATIVE_INV_NAME "vdivq_f32(1/x) rounded to bf16"
#define DAIE_HAS_NATIVE_INV 1
#elif !defined(DAIE_PRECISION_BF16) && (defined(__aarch64__) || defined(__ARM_NEON))
static __m512 native_inv_vec(__m512 x) {
    return vdivq_f32(vdupq_n_f32(1.0f), x);
}
#define DAIE_NATIVE_INV_NAME "vdivq_f32(1/x)"
#define DAIE_HAS_NATIVE_INV 1
#elif !defined(DAIE_PRECISION_BF16)
static __m512 native_inv_vec(__m512 x) {
    return _mm512_div_ps(_mm512_set1_ps(1.0f), x);
}
#define DAIE_NATIVE_INV_NAME "_mm512_div_ps(1/x)"
#define DAIE_HAS_NATIVE_INV 1
#endif

/* SLEEF candidates. Only defined when the active build has the matching
 * intrinsic at the right vector width; otherwise sleef_*_impl returns NULL
 * and the candidate is skipped. */

#if defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 16u && !defined(DAIE_PRECISION_BF16)
static __m512 sleef_exp2_u35(__m512 x) { return Sleef_exp2f16_u35avx512f(x); }
static __m512 sleef_exp2_u10(__m512 x) { return Sleef_exp2f16_u10avx512f(x); }
static __m512 sleef_log2_u35(__m512 x) { return Sleef_log2f16_u35avx512f(x); }
static __m512 sleef_log2_u10(__m512 x) { return Sleef_log2f16_u10avx512f(x); }
#define DAIE_HAS_SLEEF 1
#define DAIE_SLEEF_EXP2_U35_NAME "Sleef_exp2f16_u35avx512f"
#define DAIE_SLEEF_EXP2_U10_NAME "Sleef_exp2f16_u10avx512f"
#define DAIE_SLEEF_LOG2_U35_NAME "Sleef_log2f16_u35avx512f"
#define DAIE_SLEEF_LOG2_U10_NAME "Sleef_log2f16_u10avx512f"
#elif defined(DAIE_ENABLE_SLEEF) && DAIE_VECTOR_SIZE == 4u && !defined(DAIE_PRECISION_BF16)
static __m512 sleef_exp2_u35(__m512 x) { return Sleef_exp2f4_u35advsimd(x); }
static __m512 sleef_exp2_u10(__m512 x) { return Sleef_exp2f4_u10advsimd(x); }
static __m512 sleef_log2_u35(__m512 x) { return Sleef_log2f4_u35advsimd(x); }
static __m512 sleef_log2_u10(__m512 x) { return Sleef_log2f4_u10advsimd(x); }
#define DAIE_HAS_SLEEF 1
#define DAIE_SLEEF_EXP2_U35_NAME "Sleef_exp2f4_u35advsimd"
#define DAIE_SLEEF_EXP2_U10_NAME "Sleef_exp2f4_u10advsimd"
#define DAIE_SLEEF_LOG2_U35_NAME "Sleef_log2f4_u35advsimd"
#define DAIE_SLEEF_LOG2_U10_NAME "Sleef_log2f4_u10advsimd"
#endif

/* Highway candidates. The wrapper TU is lane-width agnostic, so the same
 * adapters cover fp32 NEON and fp32 AVX-512 builds. */
#if defined(DAIE_ENABLE_HIGHWAY) && !defined(DAIE_PRECISION_BF16)
DAIE_HWY_DECLARE_ADAPTER(hwy_inv_safe_vec,    hwy_inv_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_inv_fast_vec,    hwy_fastinv_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_exp2_safe_vec,   hwy_exp2_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_exp2_fast_vec,   hwy_fastexp2_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_log2_safe_vec,   hwy_log2_f32)
DAIE_HWY_DECLARE_ADAPTER(hwy_log2_fast_vec,   hwy_fastlog2_f32)
#define DAIE_HAS_HIGHWAY 1
#define DAIE_HWY_INV_SAFE_NAME    "hwy::Div(1/x)"
#define DAIE_HWY_INV_FAST_NAME    "hwy::ApproximateReciprocal+NR"
#define DAIE_HWY_EXP2_SAFE_NAME   "hwy::Exp2"
#define DAIE_HWY_EXP2_FAST_NAME   "hwy::FastExp2"
#define DAIE_HWY_LOG2_SAFE_NAME   "hwy::Log2"
#define DAIE_HWY_LOG2_FAST_NAME   "hwy::FastLog2"
#endif

/* ------------------------------------------------------------------ */
/* Function specs                                                       */
/* ------------------------------------------------------------------ */

#if defined(DAIE_PRECISION_BF16)
#define DAIE_INV_SAFE_NAME    "inv_neon_bf16"
#define DAIE_INV_UNSAFE_NAME  "inv_neon_bf16_unsafe"
#define DAIE_EXP2_SAFE_NAME   "exp2_neon_bf16"
#define DAIE_EXP2_UNSAFE_NAME "exp2_neon_bf16_unsafe"
#define DAIE_LOG2_SAFE_NAME   "log2_neon_bf16"
#define DAIE_LOG2_UNSAFE_NAME "log2_neon_bf16_unsafe"
#define REF_INV_NAME  "scalar 1.0f/x rounded to bf16"
#define REF_EXP2_NAME "scalar exp2f rounded to bf16"
#define REF_LOG2_NAME "scalar log2f rounded to bf16"
#else
#define DAIE_INV_SAFE_NAME    "daie_inv"
#define DAIE_INV_UNSAFE_NAME  "daie_inv_unsafe"
#define DAIE_EXP2_SAFE_NAME   "daie_exp2"
#define DAIE_EXP2_UNSAFE_NAME "daie_exp2_unsafe"
#define DAIE_LOG2_SAFE_NAME   "daie_log2"
#define DAIE_LOG2_UNSAFE_NAME "daie_log2_unsafe"
#define REF_INV_NAME  "scalar 1.0f/x"
#define REF_EXP2_NAME "scalar exp2f"
#define REF_LOG2_NAME "scalar log2f"
#endif

#if !defined(DAIE_PRECISION_BF16) && DAIE_VECTOR_SIZE == 4u
#define DAIE_HAS_LOG2_SLEEF_ROOT_DEG4 1
#define DAIE_LOG2_SLEEF_ROOT_DEG4_NAME "daie_log2_sleef_root_deg4"
#endif

static void build_function_specs(function_spec_t *specs) {
    /* inv */
    specs[0] = (function_spec_t){
        .id = FUNC_INV,
        .func_name = "inv",
        .reference_name = REF_INV_NAME,
        .reference = ref_inv_vec,
        .candidate_count = 0,
    };
    specs[0].candidates[specs[0].candidate_count++] =
        (candidate_t){DAIE_INV_SAFE_NAME,   "daie", "safe",   DAIE_INV_SAFE};
    specs[0].candidates[specs[0].candidate_count++] =
        (candidate_t){DAIE_INV_UNSAFE_NAME, "daie", "unsafe", DAIE_INV_UNSAFE};
#if defined(DAIE_HAS_NATIVE_INV)
    specs[0].candidates[specs[0].candidate_count++] =
        (candidate_t){DAIE_NATIVE_INV_NAME, "native", "div", native_inv_vec};
#endif
#if defined(DAIE_HAS_HIGHWAY)
    specs[0].candidates[specs[0].candidate_count++] =
        (candidate_t){DAIE_HWY_INV_SAFE_NAME, "highway", "accurate", hwy_inv_safe_vec};
    specs[0].candidates[specs[0].candidate_count++] =
        (candidate_t){DAIE_HWY_INV_FAST_NAME, "highway", "fast",     hwy_inv_fast_vec};
#endif

    /* exp2 */
    specs[1] = (function_spec_t){
        .id = FUNC_EXP2,
        .func_name = "exp2",
        .reference_name = REF_EXP2_NAME,
        .reference = ref_exp2_vec,
        .candidate_count = 0,
    };
    specs[1].candidates[specs[1].candidate_count++] =
        (candidate_t){DAIE_EXP2_SAFE_NAME,   "daie", "safe",   DAIE_EXP2_SAFE};
    specs[1].candidates[specs[1].candidate_count++] =
        (candidate_t){DAIE_EXP2_UNSAFE_NAME, "daie", "unsafe", DAIE_EXP2_UNSAFE};
#if defined(DAIE_HAS_SLEEF)
    specs[1].candidates[specs[1].candidate_count++] =
        (candidate_t){DAIE_SLEEF_EXP2_U35_NAME, "sleef", "u35", sleef_exp2_u35};
    specs[1].candidates[specs[1].candidate_count++] =
        (candidate_t){DAIE_SLEEF_EXP2_U10_NAME, "sleef", "u10", sleef_exp2_u10};
#endif
#if defined(DAIE_HAS_HIGHWAY)
    specs[1].candidates[specs[1].candidate_count++] =
        (candidate_t){DAIE_HWY_EXP2_SAFE_NAME, "highway", "accurate", hwy_exp2_safe_vec};
    specs[1].candidates[specs[1].candidate_count++] =
        (candidate_t){DAIE_HWY_EXP2_FAST_NAME, "highway", "fast",     hwy_exp2_fast_vec};
#endif

    /* log2 */
    specs[2] = (function_spec_t){
        .id = FUNC_LOG2,
        .func_name = "log2",
        .reference_name = REF_LOG2_NAME,
        .reference = ref_log2_vec,
        .candidate_count = 0,
    };
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_LOG2_SAFE_NAME,   "daie", "safe",   DAIE_LOG2_SAFE};
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_LOG2_UNSAFE_NAME, "daie", "unsafe", DAIE_LOG2_UNSAFE};
#if defined(DAIE_HAS_LOG2_SLEEF_ROOT_DEG4)
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_LOG2_SLEEF_ROOT_DEG4_NAME, "daie", "sleef-root-deg4", daie_log2_sleef_root_deg4};
#endif
#if defined(DAIE_HAS_SLEEF)
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_SLEEF_LOG2_U35_NAME, "sleef", "u35", sleef_log2_u35};
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_SLEEF_LOG2_U10_NAME, "sleef", "u10", sleef_log2_u10};
#endif
#if defined(DAIE_HAS_HIGHWAY)
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_HWY_LOG2_SAFE_NAME, "highway", "accurate", hwy_log2_safe_vec};
    specs[2].candidates[specs[2].candidate_count++] =
        (candidate_t){DAIE_HWY_LOG2_FAST_NAME, "highway", "fast",     hwy_log2_fast_vec};
#endif
}

/* ------------------------------------------------------------------ */
/* Sweep helpers                                                        */
/* ------------------------------------------------------------------ */

static void update_stats(stats_t *s,
                         input_area_stats_t *areas,
                         uint32_t input_bits,
                         float cand,
                         float ref) {
    s->total++;
    uint32_t float_bits = input_bits_to_float_bits(input_bits);
    uint32_t sign = float_bits >> 31;
    uint32_t exponent_bits = (float_bits >> 23) & 0xffu;
    input_area_stats_t *area = &areas[(sign << 8) | exponent_bits];
    area->total_values++;

    uint32_t cb = float_to_bits(cand);
    uint32_t rb = float_to_bits(ref);
    if (cb == rb) s->exact_bit_matches++;
    if (cand == ref) s->exact_value_matches++;

    value_class_t cc = classify(cand);
    value_class_t rc = classify(ref);
    if (cc != rc) {
        s->class_mismatches++;
    } else if (cc == CLASS_NAN) {
        if (cb != rb) s->nan_payload_mismatches++;
    } else if (cc == CLASS_NEG_ZERO || cc == CLASS_POS_ZERO) {
        if (cc != rc) s->zero_sign_mismatches++;
    } else if (cc == CLASS_NEG_INF || cc == CLASS_POS_INF) {
        if (cc != rc) s->inf_sign_mismatches++;
    } else { /* both finite */
        if ((cb & 0x80000000u) != (rb & 0x80000000u))
            s->finite_sign_mismatches++;
        s->finite_pairs++;
        if (cand != ref) s->finite_unequal++;
        uint32_t ulp = ulp_diff_u32(cand, ref);
        s->ulp_sum += (long double)ulp;
        area->finite_pairs++;
        area->ulp_sum += (long double)ulp;
        if (ulp > s->max_ulp) {
            s->max_ulp = ulp;
            s->worst_input_bits = input_bits;
            s->worst_candidate_bits = cb;
            s->worst_reference_bits = rb;
        }
        uint32_t bulp = bf16_ulp_diff(cand, ref);
        s->bf16_ulp_sum += (long double)bulp;
        area->bf16_ulp_sum += (long double)bulp;
        if (bulp > s->max_bf16_ulp) s->max_bf16_ulp = bulp;
    }
}

/* Phase 1: time one impl over the full input range; return throughput. */
static throughput_t time_impl(vec_impl_t impl) {
    throughput_t t = {0};
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t cursor = 0;
    while (cursor < DAIE_INPUT_BITS_END) {
        float input[VECTOR_SIZE];
        unsigned lane = 0;
        for (; lane < VECTOR_SIZE && cursor < DAIE_INPUT_BITS_END; ++lane, ++cursor) {
            input[lane] = bits_to_float(input_bits_to_float_bits((uint32_t)cursor));
        }
        for (unsigned i = lane; i < VECTOR_SIZE; ++i) {
            input[i] = bits_to_float(input_bits_to_float_bits(0u));
        }
        __m512 vx = _mm512_loadu_ps(input);
        __m512 vy = impl(vx);
        float out[VECTOR_SIZE];
        _mm512_storeu_ps(out, vy);
        for (unsigned i = 0; i < lane; ++i) {
            uint32_t b = float_to_bits(out[i]);
            t.checksum ^= b + 0x9e3779b9u + (t.checksum << 6) + (t.checksum >> 2);
        }
        t.vectors++;
        t.elements += lane;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    t.seconds = elapsed_seconds(&t0, &t1);
    return t;
}

/* Phase 2: sweep once, compute reference per vector, compare against every
 * candidate. Each `stats[c]` holds the accumulated stats vs reference. */
static void accuracy_sweep(const function_spec_t *spec,
                           stats_t *stats,
                           input_area_stats_t area_stats[][INPUT_AREA_COUNT]) {
    uint64_t cursor = 0;
    while (cursor < DAIE_INPUT_BITS_END) {
        float input[VECTOR_SIZE];
        uint32_t input_bits[VECTOR_SIZE] = {0};
        unsigned lane = 0;
        for (; lane < VECTOR_SIZE && cursor < DAIE_INPUT_BITS_END; ++lane, ++cursor) {
            input_bits[lane] = (uint32_t)cursor;
            input[lane] = bits_to_float(input_bits_to_float_bits((uint32_t)cursor));
        }
        for (unsigned i = lane; i < VECTOR_SIZE; ++i) {
            input[i] = bits_to_float(input_bits_to_float_bits(0u));
        }
        __m512 vx = _mm512_loadu_ps(input);
        float ref_out[VECTOR_SIZE];
        __m512 vref = spec->reference(vx);
        _mm512_storeu_ps(ref_out, vref);

        for (int c = 0; c < spec->candidate_count; ++c) {
            __m512 vy = spec->candidates[c].impl(vx);
            float cand_out[VECTOR_SIZE];
            _mm512_storeu_ps(cand_out, vy);
            for (unsigned i = 0; i < lane; ++i) {
                update_stats(&stats[c], area_stats[c], input_bits[i],
                             cand_out[i], ref_out[i]);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* CSV emission                                                        */
/* ------------------------------------------------------------------ */

static const char *resolve_machine(const char *override) {
    static char buf[256];
    if (override && *override) return override;
    const char *env = getenv("DAIE_MACHINE");
    if (env && *env) {
        snprintf(buf, sizeof(buf), "%s", env);
        return buf;
    }
    if (gethostname(buf, sizeof(buf)) != 0) {
        snprintf(buf, sizeof(buf), "%s", "unknown");
        return buf;
    }
    buf[sizeof(buf) - 1] = '\0';
    /* Trim domain suffix. */
    for (char *p = buf; *p; ++p) {
        if (*p == '.') { *p = '\0'; break; }
    }
    return buf;
}

static int csv_open_or_create(const char *path, const char *header) {
    FILE *probe = fopen(path, "r");
    int needs_header = (probe == NULL);
    if (probe) {
        int c = fgetc(probe);
        if (c == EOF) needs_header = 1;
        fclose(probe);
    }
    FILE *out = fopen(path, "a");
    if (!out) {
        fprintf(stderr, "ERROR: cannot open %s for append: %s\n", path, strerror(errno));
        return -1;
    }
    if (needs_header) {
        fprintf(out, "%s\n", header);
    }
    fclose(out);
    return 0;
}

static const char *ACC_HEADER =
    "machine,isa,precision,vector_lanes,function,reference,implementation,"
    "library,variant,total_values,finite_pairs,exact_bit_matches,"
    "exact_value_matches,class_mismatches,finite_unequal,finite_sign_mismatches,"
    "nan_payload_mismatches,zero_sign_mismatches,inf_sign_mismatches,"
    "mean_ulp_finite,max_ulp,mean_bf16_ulp_finite,max_bf16_ulp,"
    "worst_input_bits,worst_candidate_bits,worst_reference_bits";

static const char *TPUT_HEADER =
    "machine,isa,precision,vector_lanes,workload,function,implementation,"
    "library,variant,total_values,vectors,seconds,vectors_per_s,elements_per_s,"
    "checksum";

static const char *AREA_HEADER =
    "machine,isa,precision,vector_lanes,function,reference,implementation,"
    "library,variant,sign,exponent_bits,unbiased_exponent,input_class,"
    "total_values,finite_pairs,mean_ulp_finite,mean_bf16_ulp_finite";

static void append_accuracy(const char *path,
                            const char *machine,
                            const function_spec_t *spec,
                            const candidate_t *cand,
                            const stats_t *s) {
    FILE *out = fopen(path, "a");
    if (!out) return;
    double mean_ulp = s->finite_pairs ? (double)(s->ulp_sum / (long double)s->finite_pairs) : 0.0;
    double mean_bf16_ulp = s->finite_pairs ? (double)(s->bf16_ulp_sum / (long double)s->finite_pairs) : 0.0;
    fprintf(out,
            "%s,%s,%s,%u,%s,%s,%s,%s,%s,"
            "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
            "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
            "%.6f,%" PRIu32 ",%.6f,%" PRIu32 ","
            "0x%08" PRIx32 ",0x%08" PRIx32 ",0x%08" PRIx32 "\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME, (unsigned)VECTOR_SIZE,
            spec->func_name, spec->reference_name,
            cand->name, cand->library, cand->variant,
            s->total, s->finite_pairs, s->exact_bit_matches, s->exact_value_matches,
            s->class_mismatches, s->finite_unequal, s->finite_sign_mismatches,
            s->nan_payload_mismatches, s->zero_sign_mismatches, s->inf_sign_mismatches,
            mean_ulp, s->max_ulp, mean_bf16_ulp, s->max_bf16_ulp,
            s->worst_input_bits, s->worst_candidate_bits, s->worst_reference_bits);
    fclose(out);
}

static void append_throughput(const char *path,
                              const char *machine,
                              const function_spec_t *spec,
                              const char *impl_name,
                              const char *library,
                              const char *variant,
                              const throughput_t *t) {
    FILE *out = fopen(path, "a");
    if (!out) return;
    double vps = t->seconds > 0.0 ? (double)t->vectors / t->seconds : 0.0;
    double eps = t->seconds > 0.0 ? (double)t->elements / t->seconds : 0.0;
    fprintf(out,
            "%s,%s,%s,%u,accuracy,%s,%s,%s,%s,"
            "%" PRIu64 ",%" PRIu64 ",%.6f,%.3f,%.3f,0x%08" PRIx32 "\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME, (unsigned)VECTOR_SIZE,
            spec->func_name, impl_name, library, variant,
            t->elements, t->vectors, t->seconds, vps, eps, t->checksum);
    fclose(out);
}

static void append_input_areas(const char *path,
                               const char *machine,
                               const function_spec_t *spec,
                               const candidate_t *cand,
                               const input_area_stats_t *areas) {
    FILE *out = fopen(path, "a");
    if (!out) return;

    for (uint32_t sign = 0; sign < 2; ++sign) {
        for (uint32_t exponent_bits = 0; exponent_bits < 256; ++exponent_bits) {
            const input_area_stats_t *area =
                &areas[(sign << 8) | exponent_bits];
            const char *input_class =
                exponent_bits == 0 ? "zero_or_subnormal" :
                exponent_bits == 255 ? "inf_or_nan" : "normal";
            int unbiased_exponent =
                exponent_bits == 0 ? -126 :
                exponent_bits == 255 ? 128 : (int)exponent_bits - 127;

            fprintf(out,
                    "%s,%s,%s,%u,%s,%s,%s,%s,%s,"
                    "%" PRIu32 ",%" PRIu32 ",%d,%s,"
                    "%" PRIu64 ",%" PRIu64 ",",
                    machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME,
                    (unsigned)VECTOR_SIZE, spec->func_name,
                    spec->reference_name, cand->name, cand->library,
                    cand->variant, sign, exponent_bits, unbiased_exponent,
                    input_class, area->total_values, area->finite_pairs);
            if (area->finite_pairs) {
                fprintf(out, "%.9g,%.9g",
                        (double)(area->ulp_sum /
                                 (long double)area->finite_pairs),
                        (double)(area->bf16_ulp_sum /
                                 (long double)area->finite_pairs));
            } else {
                fprintf(out, ",");
            }
            fputc('\n', out);
        }
    }
    fclose(out);
}

/* ------------------------------------------------------------------ */
/* main                                                                 */
/* ------------------------------------------------------------------ */

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--csv ACCURACY.csv] [--error-by-area ERROR_BY_AREA.csv]\n"
            "          [--throughput THROUGHPUT.csv] [--machine NAME]\n"
            "          [--function inv|exp2|log2]\n"
            "\n"
            "Sweeps the full input bit-pattern range for inv, exp2, log2 against\n"
            "the scalar libm reference. Emits one accuracy CSV row per candidate\n"
            "512 sign/exponent error rows per candidate, and one throughput CSV\n"
            "row per candidate + reference.\n",
            argv0);
}

int main(int argc, char **argv) {
    const char *acc_path = "results/accuracy.csv";
    const char *area_path = "results/error_by_input_area.csv";
    const char *tput_path = "results/throughput.csv";
    const char *machine_override = NULL;
    const char *function_filter = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            acc_path = argv[++i];
        } else if (strcmp(argv[i], "--error-by-area") == 0 && i + 1 < argc) {
            area_path = argv[++i];
        } else if (strcmp(argv[i], "--throughput") == 0 && i + 1 < argc) {
            tput_path = argv[++i];
        } else if (strcmp(argv[i], "--machine") == 0 && i + 1 < argc) {
            machine_override = argv[++i];
        } else if (strcmp(argv[i], "--function") == 0 && i + 1 < argc) {
            function_filter = argv[++i];
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    const char *machine = resolve_machine(machine_override);

    if (csv_open_or_create(acc_path, ACC_HEADER) != 0) return 1;
    if (csv_open_or_create(area_path, AREA_HEADER) != 0) return 1;
    if (csv_open_or_create(tput_path, TPUT_HEADER) != 0) return 1;

    function_spec_t specs[FUNC_COUNT];
    build_function_specs(specs);

    fprintf(stderr,
            "[accuracy_test] machine=%s isa=%s precision=%s lanes=%u sweep=%" PRIu64 "\n",
            machine, DAIE_ISA_NAME, DAIE_PRECISION_NAME,
            (unsigned)VECTOR_SIZE, (uint64_t)DAIE_INPUT_BITS_END);

    for (int f = 0; f < FUNC_COUNT; ++f) {
        function_spec_t *spec = &specs[f];
        if (function_filter != NULL && strcmp(function_filter, spec->func_name) != 0) {
            continue;
        }
        fprintf(stderr, "\n[%s] %d candidate(s); reference=%s\n",
                spec->func_name, spec->candidate_count, spec->reference_name);

        /* Phase 1: time each candidate, then the reference. */
        throughput_t ref_t = time_impl(spec->reference);
        append_throughput(tput_path, machine, spec,
                          spec->reference_name, "libm", "reference", &ref_t);
        fprintf(stderr, "  %-40s %8.3fs %12.0f elem/s\n",
                spec->reference_name, ref_t.seconds,
                ref_t.seconds > 0 ? (double)ref_t.elements / ref_t.seconds : 0.0);
        for (int c = 0; c < spec->candidate_count; ++c) {
            throughput_t t = time_impl(spec->candidates[c].impl);
            append_throughput(tput_path, machine, spec,
                              spec->candidates[c].name,
                              spec->candidates[c].library,
                              spec->candidates[c].variant, &t);
            fprintf(stderr, "  %-40s %8.3fs %12.0f elem/s\n",
                    spec->candidates[c].name, t.seconds,
                    t.seconds > 0 ? (double)t.elements / t.seconds : 0.0);
        }

        /* Phase 2: accuracy sweep (computes reference + all candidates per vector). */
        stats_t stats[8];
        input_area_stats_t area_stats[8][INPUT_AREA_COUNT];
        memset(stats, 0, sizeof(stats));
        memset(area_stats, 0, sizeof(area_stats));
        accuracy_sweep(spec, stats, area_stats);
        for (int c = 0; c < spec->candidate_count; ++c) {
            append_accuracy(acc_path, machine, spec, &spec->candidates[c], &stats[c]);
            append_input_areas(area_path, machine, spec, &spec->candidates[c],
                               area_stats[c]);
            double mean_ulp = stats[c].finite_pairs
                ? (double)(stats[c].ulp_sum / (long double)stats[c].finite_pairs) : 0.0;
            double mean_bulp = stats[c].finite_pairs
                ? (double)(stats[c].bf16_ulp_sum / (long double)stats[c].finite_pairs) : 0.0;
            fprintf(stderr,
                    "  acc %-40s max_ulp=%-10" PRIu32 " mean_ulp=%.6f max_bf16_ulp=%-5" PRIu32 " mean_bf16_ulp=%.6f\n",
                    spec->candidates[c].name, stats[c].max_ulp, mean_ulp,
                    stats[c].max_bf16_ulp, mean_bulp);
        }
    }

    fprintf(stderr, "\nWrote: %s  +  %s  +  %s\n",
            acc_path, area_path, tput_path);
    return 0;
}
