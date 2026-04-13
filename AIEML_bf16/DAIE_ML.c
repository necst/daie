#include "DAIE.h"

inline aie::vector<bfloat16, 32>
sigmoid_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x)
{
    auto one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);

    auto pos_mask = aie::ge(x, (bfloat16)0.0f);
    auto neg_x = aie::neg(x);
    auto abs_x = aie::select(x, neg_x, pos_mask);

    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(aie::neg(abs_x), (bfloat16)LOG2_E);
    auto exp_neg_abs =
        exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());

    auto denom = aie::add(one, exp_neg_abs);
    auto pos_branch = inv_aie2_bf16_unsafe(denom);
    auto neg_branch =
        aie::mul(exp_neg_abs, pos_branch).to_vector<bfloat16>();

    return aie::select(neg_branch, pos_branch, pos_mask);
}

inline aie::vector<bfloat16, 32>
softplus_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x)
{
    auto zero = aie::broadcast<bfloat16, 32>((bfloat16)0.0f);
    auto one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);

    auto pos_mask = aie::ge(x, (bfloat16)0.0f);
    auto neg_x = aie::neg(x);
    auto abs_x = aie::select(x, neg_x, pos_mask);
    auto max_x_zero = aie::select(zero, x, pos_mask);

    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(aie::neg(abs_x), (bfloat16)LOG2_E);
    auto exp_neg_abs =
        exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());

    auto log_arg = aie::add(one, exp_neg_abs);
    aie::accum<accfloat, 32> log_acc =
        aie::mul(log2_aie2_bf16_unsafe(log_arg), (bfloat16)0.6931471805599453f);

    return aie::add(max_x_zero, log_acc.to_vector<bfloat16>());
}

inline aie::vector<bfloat16, 32>
elu_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x)
{
    auto pos_mask = aie::gt(x, (bfloat16)0.0f);
    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(x, (bfloat16)LOG2_E);
    auto exp_x = exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());
    auto neg_branch = aie::sub(exp_x, (bfloat16)1.0f);

    return aie::select(neg_branch, x, pos_mask);
}

inline aie::vector<bfloat16, 32>
selu_aie2_bf16_unsafe(aie::vector<bfloat16, 32> x)
{
    constexpr float selu_alpha = 1.6732632423543772f;
    constexpr float selu_lambda = 1.0507009873554805f;

    auto pos_mask = aie::gt(x, (bfloat16)0.0f);
    aie::accum<accfloat, 32> scaled_acc =
        aie::mul(x, (bfloat16)LOG2_E);
    auto exp_x = exp2_aie2_bf16_unsafe(scaled_acc.to_vector<bfloat16>());
    auto elu_neg =
        aie::mul(aie::sub(exp_x, (bfloat16)1.0f), (bfloat16)selu_alpha)
            .to_vector<bfloat16>();
    auto elu_out = aie::select(elu_neg, x, pos_mask);

    return aie::mul(elu_out, (bfloat16)selu_lambda).to_vector<bfloat16>();
}
