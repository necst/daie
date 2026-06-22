#include "DAIE.h"

#include <math.h>
#include <stdio.h>
#include <stdint.h>

static bfloat16x4_t ref_bf16_from_f32x4(float32x4_t x) {
    return vcvt_bf16_f32(x);
}

static void print_vec(const char *name, bfloat16x4_t got, bfloat16x4_t ref) {
    float got_f[4];
    float ref_f[4];
    uint16_t got_bits[4];
    uint16_t ref_bits[4];
    daie_bf16_store_f32(got_f, got);
    daie_bf16_store_f32(ref_f, ref);
    daie_bf16_store_bits(got_bits, got);
    daie_bf16_store_bits(ref_bits, ref);

    printf("%s\n", name);
    for (int i = 0; i < 4; ++i) {
        int diff = (int)got_bits[i] - (int)ref_bits[i];
        if (diff < 0) {
            diff = -diff;
        }
        printf("  lane %d: got=% .8e  ref=% .8e  got_bits=0x%04x  ref_bits=0x%04x  bf16_ulp=%d\n",
               i, got_f[i], ref_f[i], got_bits[i], ref_bits[i], diff);
    }
}

static bfloat16x4_t load_bits4(const uint16_t bits[4]) {
    return vreinterpret_bf16_u16(vld1_u16(bits));
}

static uint16_t f32_to_bf16_bits(float x) {
    bfloat16x4_t v = vcvt_bf16_f32(vdupq_n_f32(x));
    uint16_t bits[4];
    vst1_u16(bits, vreinterpret_u16_bf16(v));
    return bits[0];
}

static unsigned ordered_bf16(uint16_t bits) {
    return (bits & 0x8000u) ? (unsigned)(uint16_t)~bits : (unsigned)(bits | 0x8000u);
}

static unsigned bf16_ulp_diff(uint16_t a, uint16_t b) {
    unsigned oa = ordered_bf16(a);
    unsigned ob = ordered_bf16(b);
    return oa > ob ? oa - ob : ob - oa;
}

typedef bfloat16x4_t (*unary_bf16_fn)(bfloat16x4_t);
typedef float (*ref_fn)(float);

static void sweep_range(const char *name, unary_bf16_fn fn, ref_fn ref,
                        uint16_t first, uint16_t last_exclusive) {
    unsigned long long count = 0;
    unsigned long long ulp_sum = 0;
    unsigned max_ulp = 0;
    uint16_t worst_in = 0;
    uint16_t worst_got = 0;
    uint16_t worst_ref = 0;

    for (uint32_t base = first; base < last_exclusive; base += 4) {
        uint16_t in_bits[4];
        for (int lane = 0; lane < 4; ++lane) {
            uint32_t bits = base + (uint32_t)lane;
            in_bits[lane] = bits < last_exclusive ? (uint16_t)bits : (uint16_t)(last_exclusive - 1);
        }

        bfloat16x4_t in = load_bits4(in_bits);
        bfloat16x4_t got = fn(in);
        float in_f[4];
        uint16_t got_bits[4];
        daie_bf16_store_f32(in_f, in);
        daie_bf16_store_bits(got_bits, got);

        for (int lane = 0; lane < 4; ++lane) {
            uint32_t bits = base + (uint32_t)lane;
            if (bits >= last_exclusive) {
                continue;
            }
            uint16_t ref_bits = f32_to_bf16_bits(ref(in_f[lane]));
            unsigned ulp = bf16_ulp_diff(got_bits[lane], ref_bits);
            ulp_sum += ulp;
            ++count;
            if (ulp > max_ulp) {
                max_ulp = ulp;
                worst_in = in_bits[lane];
                worst_got = got_bits[lane];
                worst_ref = ref_bits;
            }
        }
    }

    printf("%s sweep: count=%llu  mean_bf16_ulp=%.6f  max_bf16_ulp=%u"
           "  worst_in=0x%04x  got=0x%04x  ref=0x%04x\n",
           name, count, count ? (double)ulp_sum / (double)count : 0.0,
           max_ulp, worst_in, worst_got, worst_ref);
}

static void sweep_float_grid(const char *name, unary_bf16_fn fn, ref_fn ref,
                             float first, float last, int samples) {
    unsigned long long ulp_sum = 0;
    unsigned max_ulp = 0;
    uint16_t worst_in = 0;
    uint16_t worst_got = 0;
    uint16_t worst_ref = 0;

    for (int base = 0; base < samples; base += 4) {
        float in_f[4];
        for (int lane = 0; lane < 4; ++lane) {
            int idx = base + lane;
            if (idx >= samples) {
                idx = samples - 1;
            }
            in_f[lane] = first + (last - first) * (float)idx / (float)(samples - 1);
        }

        bfloat16x4_t in = daie_bf16_load_f32(in_f);
        bfloat16x4_t got = fn(in);
        float rounded_in_f[4];
        uint16_t in_bits[4];
        uint16_t got_bits[4];
        daie_bf16_store_f32(rounded_in_f, in);
        daie_bf16_store_bits(in_bits, in);
        daie_bf16_store_bits(got_bits, got);

        for (int lane = 0; lane < 4; ++lane) {
            int idx = base + lane;
            if (idx >= samples) {
                continue;
            }
            uint16_t ref_bits = f32_to_bf16_bits(ref(rounded_in_f[lane]));
            unsigned ulp = bf16_ulp_diff(got_bits[lane], ref_bits);
            ulp_sum += ulp;
            if (ulp > max_ulp) {
                max_ulp = ulp;
                worst_in = in_bits[lane];
                worst_got = got_bits[lane];
                worst_ref = ref_bits;
            }
        }
    }

    printf("%s sweep: count=%d  mean_bf16_ulp=%.6f  max_bf16_ulp=%u"
           "  worst_in=0x%04x  got=0x%04x  ref=0x%04x\n",
           name, samples, samples ? (double)ulp_sum / (double)samples : 0.0,
           max_ulp, worst_in, worst_got, worst_ref);
}

static float ref_inv(float x) {
    return 1.0f / x;
}

int main(void) {
    const float inv_in_f[4] = {0.5f, 0.75f, 1.25f, 2.0f};
    const float log_in_f[4] = {0.5f, 0.75f, 1.25f, 2.0f};
    const float exp_in_f[4] = {-2.0f, -0.5f, 0.5f, 3.0f};

    bfloat16x4_t inv_in = daie_bf16_load_f32(inv_in_f);
    bfloat16x4_t log_in = daie_bf16_load_f32(log_in_f);
    bfloat16x4_t exp_in = daie_bf16_load_f32(exp_in_f);

    float32x4_t inv_ref_f = {
        1.0f / inv_in_f[0],
        1.0f / inv_in_f[1],
        1.0f / inv_in_f[2],
        1.0f / inv_in_f[3],
    };
    float32x4_t log_ref_f = {
        log2f(log_in_f[0]),
        log2f(log_in_f[1]),
        log2f(log_in_f[2]),
        log2f(log_in_f[3]),
    };
    float32x4_t exp_ref_f = {
        exp2f(exp_in_f[0]),
        exp2f(exp_in_f[1]),
        exp2f(exp_in_f[2]),
        exp2f(exp_in_f[3]),
    };

    print_vec("inv_neon_bf16_unsafe", inv_neon_bf16_unsafe(inv_in),
              ref_bf16_from_f32x4(inv_ref_f));
    print_vec("log2_neon_bf16_unsafe", log2_neon_bf16_unsafe(log_in),
              ref_bf16_from_f32x4(log_ref_f));
    print_vec("exp2_neon_bf16_unsafe", exp2_neon_bf16_unsafe(exp_in),
              ref_bf16_from_f32x4(exp_ref_f));

    puts("");
    sweep_range("inv_neon_bf16_unsafe [0.5, 2)", inv_neon_bf16_unsafe, ref_inv,
                0x3f00u, 0x4000u);
    sweep_range("log2_neon_bf16_unsafe [0.5, 4)", log2_neon_bf16_unsafe, log2f,
                0x3f00u, 0x4080u);
    sweep_float_grid("exp2_neon_bf16_unsafe [-10, 10]", exp2_neon_bf16_unsafe, exp2f,
                     -10.0f, 10.0f, 1024);

    return 0;
}
