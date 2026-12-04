#include "mutual_entropy_kernels.h"

#include "DAIE.c"

#define DAIE_ACCURACY_EVAL_FUNC_INV 0
#define DAIE_ACCURACY_EVAL_FUNC_LOG2 1
#define DAIE_ACCURACY_EVAL_FUNC_EXP2 2
#define DAIE_ACCURACY_EVAL_FUNC_LOG 3
#define DAIE_ACCURACY_EVAL_FUNC_LOG10 4
#define DAIE_ACCURACY_EVAL_FUNC_EXP 5
#define DAIE_ACCURACY_EVAL_FUNC_EXP10 6

#ifndef DAIE_ACCURACY_EVAL_FUNC
#define DAIE_ACCURACY_EVAL_FUNC DAIE_ACCURACY_EVAL_FUNC_LOG10
#endif

#ifndef DAIE_ACCURACY_EVAL_COUNT
#define DAIE_ACCURACY_EVAL_COUNT 1024
#endif

#define DAIE_ACCURACY_EVAL_LANES 8
#define DAIE_ACCURACY_EVAL_VECTORS \
    ((DAIE_ACCURACY_EVAL_COUNT + DAIE_ACCURACY_EVAL_LANES - 1) / DAIE_ACCURACY_EVAL_LANES)

static inline aie::vector<float, 8> apply_accuracy_evaluation(aie::vector<float, 8> x) {
#if DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_INV
    return inv_aie2_bf16(x);
#elif DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_LOG2
    return log2_aie2_bf16(x);
#elif DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_EXP2
    return exp2_aie2_bf16(x);
#elif DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_LOG
    return ln_aie2_bf16(x);
#elif DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_LOG10
    return log10_aie2_bf16(x);
#elif DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_EXP
    return exp_aie2_bf16(x);
#elif DAIE_ACCURACY_EVAL_FUNC == DAIE_ACCURACY_EVAL_FUNC_EXP10
    return exp10_aie2_bf16(x);
#else
#error "Unsupported DAIE_ACCURACY_EVAL_FUNC"
#endif
}

void accuracy_evaluation_kernel(input_stream<int32_t>* restrict input,
                                output_stream<int32_t>* restrict output) {
    for (int i = 0; i < DAIE_ACCURACY_EVAL_VECTORS; ++i) {
        aie::vector<int32_t, 8> input_bits = readincr_v<8>(input);
        aie::vector<float, 8> x = aie::vector_cast<float>(input_bits);
        aie::vector<float, 8> y = apply_accuracy_evaluation(x);
        writeincr(output, aie::vector_cast<int32_t>(y));
    }
}
