// highway_wrap.cc
//
// Cross-arch C-callable wrappers around Google Highway's portable SIMD math
// (hwy/contrib/math/math-inl.h + fast_math-inl.h). The same source compiles
// for either backend:
//   - On Arm  (DAIE_VECTOR_SIZE = 4)  it lowers to NEON / SVE128.
//   - On x86  (DAIE_VECTOR_SIZE = 16) it lowers to AVX-512.
// In both cases the harness sees the same `hwy_exp_f32(in, out)` symbol that
// operates on a DAIE_VECTOR_SIZE-element float buffer, exactly matching the
// width the DAIE / SLEEF candidates already use in accuracy_test.c.
//
// One translation unit, statically dispatched against the build's
// -march=native baseline target. No HWY_DYNAMIC_DISPATCH, no foreach_target.

#include <stddef.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"
#include "hwy/contrib/math/fast_math-inl.h"

#if !defined(DAIE_HWY_LANES)
#if defined(__aarch64__) || defined(__ARM_NEON)
#define DAIE_HWY_LANES 4
#else
#define DAIE_HWY_LANES 16
#endif
#endif

namespace hn = hwy::HWY_NAMESPACE;

namespace hwy_wrap {

using TagF = hn::FixedTag<float, DAIE_HWY_LANES>;
using VecF = hn::Vec<TagF>;

template <class Fn>
static inline void apply(const float* in, float* out, Fn&& fn) {
    TagF d;
    VecF v = hn::LoadU(d, in);
    VecF r = fn(d, v);
    hn::StoreU(r, d, out);
}

}  // namespace hwy_wrap

extern "C" {

void hwy_exp_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::Exp(d, v); });
}
void hwy_exp2_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::Exp2(d, v); });
}
void hwy_log_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::Log(d, v); });
}
void hwy_log10_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::Log10(d, v); });
}
void hwy_log2_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::Log2(d, v); });
}
void hwy_exp10_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) {
        // Highway has no Exp10 primitive. Use its Exp2 primitive with the
        // correctly rounded fp32 log2(10) scale, matching DAIE's definition.
        return hn::Exp2(d, hn::Mul(v, hn::Set(d, 3.321928094887362f)));
    });
}

void hwy_fastexp_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::FastExp(d, v); });
}
void hwy_fastexp2_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::FastExp2(d, v); });
}
void hwy_fastlog_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::FastLog(d, v); });
}
void hwy_fastlog10_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::FastLog10(d, v); });
}
void hwy_fastlog2_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) { return hn::FastLog2(d, v); });
}
void hwy_fastexp10_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) {
        return hn::FastExp2(d, hn::Mul(v, hn::Set(d, 3.321928094887362f)));
    });
}

// Reciprocal baseline: accurate = platform fp32 division; fast = SIMD estimate
// (vrecpe / vrcp14ps) refined by one Newton-Raphson step.
void hwy_inv_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) {
        return hn::Div(hn::Set(d, 1.0f), v);
    });
}
void hwy_fastinv_f32(const float* in, float* out) {
    hwy_wrap::apply(in, out, [](auto d, auto v) {
        auto r = hn::ApproximateReciprocal(v);
        r = hn::Mul(r, hn::Sub(hn::Set(d, 2.0f), hn::Mul(v, r)));
        return r;
    });
}

}  // extern "C"
