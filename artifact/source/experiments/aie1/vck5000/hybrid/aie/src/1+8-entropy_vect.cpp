#include "mutual_entropy_kernels.h"
#include <stdint.h>
#include <type_traits>

inline aie::vector<float, 8> logv(aie::vector<float, 8> x);

////////////////////////////////////////////KERNELS/////////////////////////////////////////////////
void log_kernel_function(input_stream<float>* restrict input, output_stream<float>* restrict output){
    for(int i = 0; i < 128; i++){
        aie::vector<float,8> x;
        x = readincr_v<8>(input);
        aie::vector<float,8> y = logv(x);
        writeincr(output, y);
    }
}

#ifdef ENTROPY_KERNELS
void entropy_vec_kernel_function(input_stream<int32_t>* restrict input, output_stream<float>* restrict output){
    aie::vector<float, 8> x;
    aie::vector<int32_t, 8> xint;
    aie::vector<float, 8> div;
    aie::vector<float, 8> acc = aie::zeros<float, 8>();

    aie::vector<int32_t,8> first_inputs = readincr_v<8>(input);
    int32_t img_size = first_inputs[0];
    div = aie::broadcast<float, 8>(1.0/img_size); //initialize a vector

    aie::vector<int32_t, 8> null_vector = aie::zeros<int32_t, 8>();

    for (int32_t i = 0; i < LOOPS_J; i++) chess_loop_range(LOOPS_J, LOOPS_J) {
        // read 8 i nt from input stream and cast to flow
        xint = readincr_v<8>(input);
        if(aie::not_equal(xint,null_vector)){
            x = aie::to_float(xint,0);
            x = fpmul(div, x);
            aie::vector<float, 8> log2x = logv(x);
            acc = fpmac(acc,log2x, x); 
        }
    }

    writeincr(output, acc);
}

void entropy_vec_pass_kernel_function(input_stream<int32_t>* restrict input_PL, input_stream<float>* restrict input_AIE, output_stream<float>* restrict output){
    aie::vector<float, 8> x;
    aie::vector<int32_t, 8> xint;
    aie::vector<int32_t, 8> null_vector = aie::zeros<int32_t, 8>();
    aie::vector<float, 8> div;
    aie::vector<float, 8> acc = aie::zeros<float, 8>();

    aie::vector<int32_t,8> first_inputs = readincr_v<8>(input_PL);
    int32_t img_size = first_inputs[0];
    div = aie::broadcast<float, 8>(1.0/img_size); //initialize a vector 

    for (int32_t i = 0; i < LOOPS_J; i++) chess_loop_range(LOOPS_J, LOOPS_J) {
        // read 8 int from input stream and cast to flow
        xint = readincr_v<8>(input_PL);
        if(aie::not_equal(xint,null_vector)){
            x = aie::to_float(xint,0);
            x = fpmul(div, x);
            aie::vector<float, 8> log2x = logv(x);
            acc = fpmac(acc,log2x, x); 
        }
    }
    
    aie::vector<float, 8> y = readincr_v<8>(input_AIE);
    acc = fpadd(y,acc);
    writeincr(output, acc);
}
#endif

#ifdef MARGINAL_ENTROPY_KERNELS
void marginal_entropy_kernel_function(input_stream<int32_t>* restrict input, output_stream<float>* restrict output){
    aie::vector<float, 8> x;
    aie::vector<float, 8> div;
    aie::vector<float, 8> acc = aie::zeros<float, 8>();

    aie::vector<int32_t,8> first_inputs = readincr_v<8>(input);
    int32_t img_size = first_inputs[0];
    div = aie::broadcast<float, 8>(1.0/img_size); //initialize a vector 

    for (int32_t i = 0; i < LOOPS_M; i++) chess_loop_range(LOOPS_M, LOOPS_M) {
        // read 8 int from input stream and cast to flow
        x = aie::to_float(readincr_v<8>(input),0);
        x = fpmul(div, x);
        aie::vector<float, 8> log2x = logv(x);
        acc = fpmac(acc,log2x, x);  
    }
    acc = fpneg(acc);
    writeincr(output, acc);
}

void alt_marginal_entropy_kernel_function(input_stream<int32_t>* restrict input, output_stream<float>* restrict output){
    aie::vector<int32, 8> x;
    aie::vector<float, 8> xf;
    aie::vector<float, 8> div;
    aie::vector<float, 8> acc = aie::zeros<float, 8>();

    aie::vector<int32_t,8> first_inputs = readincr_v<8>(input);
    int32_t img_size = first_inputs[0];
    div = aie::broadcast<float, 8>(1.0/img_size); //initialize a vector 

    float log_img_size = aie::detail::utils::log2(img_size);
    aie::vector<float, 8> divlog = aie::broadcast<float, 8>(log_img_size); //initialize a vector

    for (int32_t i = 0; i < LOOPS_M; i++) chess_loop_range(LOOPS_M, LOOPS_M) {
        // read 8 int from input stream and cast to flow
        aie::vector<float, 8> log2x;
        x = readincr_v<8>(input);
        for(int j = 0; j < 8; j++){
            int xj = x[j];
            float log_xj = aie::detail::utils::log2(xj);
            log2x[j] = log_xj;
        }
        log2x = fpsub(log2x,divlog);
        xf = fpmul(aie::to_float(x,0),div);
        acc = fpmac(acc,log2x, xf); 
    }
    acc = fpneg(acc);
    writeincr(output, acc);
}
#endif

	////////////////////////////////////////////FUNCTIONS/////////////////////////////////////////////////


#ifndef DAIE_LOG2_POLY_GRADE
#define DAIE_LOG2_POLY_GRADE 8
#endif

#define DAIE_EXP_MASK_FP32 ((int32_t)0x7F800000u)
#define DAIE_MANT_MASK_FP32 ((int32_t)0x007FFFFFu)
#define DAIE_EXP_MASK_VEC aie::broadcast<int32_t, 8>(DAIE_EXP_MASK_FP32)
#define DAIE_MANT_MASK_VEC aie::broadcast<int32_t, 8>(DAIE_MANT_MASK_FP32)

template<typename T>
inline aie::vector<int32_t, 8> as_int32(aie::vector<T, 8> v) {
    if constexpr (std::is_same_v<T, int32_t>) {
        return v;
    } else {
        return aie::vector_cast<int32_t>(v);
    }
}

template<typename T>
inline aie::vector<float, 8> int_to_float(aie::vector<T, 8> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<float>();
}

template <int N>
inline aie::vector<float, 8>
horner_fp32(aie::vector<float, 8> x,
            const aie::vector<float, 8> (&coeffs)[N]) {
    static_assert(N > 0);
    aie::vector<float, 8> y = coeffs[N - 1];
    aie::accum<accfloat, 8> acc_add;
    for (int i = N - 2; i >= 0; --i) {
        acc_add.from_vector(coeffs[i]);
        acc_add = aie::mac(acc_add, y, x);
        y = acc_add.to_vector<float>();
    }
    return y;
}

inline aie::vector<int32_t, 8> get_exp_bits_i(aie::vector<int32_t, 8> xi) {
    return aie::downshift(aie::bit_and(xi, DAIE_EXP_MASK_VEC), 23);
}

inline aie::vector<int32_t, 8> get_exp_i(aie::vector<int32_t, 8> xi) {
    return aie::sub(get_exp_bits_i(xi), (int32_t)127);
}

inline aie::vector<float, 8> logv(aie::vector<float, 8> x) {
    // From DAIE/AIE_fp32 log2_aie2_bf16_unsafe; this backend is fp32.
#if DAIE_LOG2_POLY_GRADE == 2
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3584114154453202f),
        aie::broadcast<float, 8>(-0.6438678101774133f),
        aie::broadcast<float, 8>(0.40267437392727523f),
    };
#elif DAIE_LOG2_POLY_GRADE == 3
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.358915547000179f),
        aie::broadcast<float, 8>(-0.6145405693664844f),
        aie::broadcast<float, 8>(0.39550021444423517f),
        aie::broadcast<float, 8>(-0.27799294718279943f),
    };
#elif DAIE_LOG2_POLY_GRADE == 4
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3594208669943908f),
        aie::broadcast<float, 8>(-0.6151193473540502f),
        aie::broadcast<float, 8>(0.3667650653908759f),
        aie::broadcast<float, 8>(-0.2725046486184034f),
        aie::broadcast<float, 8>(0.20430923680332408f),
    };
#elif DAIE_LOG2_POLY_GRADE == 5
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.359410186889399f),
        aie::broadcast<float, 8>(-0.6160854897927822f),
        aie::broadcast<float, 8>(0.3673728336113059f),
        aie::broadcast<float, 8>(-0.24502720083282367f),
        aie::broadcast<float, 8>(0.19998870110492614f),
        aie::broadcast<float, 8>(-0.1562997015839417f),
    };
#elif DAIE_LOG2_POLY_GRADE == 6
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.359399607177969f),
        aie::broadcast<float, 8>(-0.6160640238215058f),
        aie::broadcast<float, 8>(0.36873262751890673f),
        aie::broadcast<float, 8>(-0.24563870191775505f),
        aie::broadcast<float, 8>(0.17416843415713001f),
        aie::broadcast<float, 8>(-0.15282508486297341f),
        aie::broadcast<float, 8>(0.1224840100600436f),
    };
#elif DAIE_LOG2_POLY_GRADE == 7
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3593997889816174f),
        aie::broadcast<float, 8>(-0.6160337771559554f),
        aie::broadcast<float, 8>(0.3687056933868461f),
        aie::broadcast<float, 8>(-0.2473634072784432f),
        aie::broadcast<float, 8>(0.17468683050182676f),
        aie::broadcast<float, 8>(-0.128353014741034f),
        aie::broadcast<float, 8>(0.1200141901402579f),
        aie::broadcast<float, 8>(-0.09919049161686477f),
    };
#elif DAIE_LOG2_POLY_GRADE == 8
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.359400015419376f),
        aie::broadcast<float, 8>(-0.6160347301014202f),
        aie::broadcast<float, 8>(0.3686525833546135f),
        aie::broadcast<float, 8>(-0.24729493667704086f),
        aie::broadcast<float, 8>(0.17659994703263662f),
        aie::broadcast<float, 8>(-0.12937329046230928f),
        aie::broadcast<float, 8>(0.09822031471220295f),
        aie::broadcast<float, 8>(-0.09495825436555692f),
        aie::broadcast<float, 8>(0.07728248455800077f),
    };
#elif DAIE_LOG2_POLY_GRADE == 9
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.35940001531222f),
        aie::broadcast<float, 8>(-0.6160353586029559f),
        aie::broadcast<float, 8>(0.36865261105705116f),
        aie::broadcast<float, 8>(-0.247229408569276f),
        aie::broadcast<float, 8>(0.1765988566543205f),
        aie::broadcast<float, 8>(-0.13119009746591212f),
        aie::broadcast<float, 8>(0.09823381361043564f),
        aie::broadcast<float, 8>(-0.07650624384981448f),
        aie::broadcast<float, 8>(0.07723089601300454f),
        aie::broadcast<float, 8>(-0.06194892773833945f),
    };
#elif DAIE_LOG2_POLY_GRADE == 10
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3594000115488503f),
        aie::broadcast<float, 8>(-0.6160353753415031f),
        aie::broadcast<float, 8>(0.36865409656571996f),
        aie::broadcast<float, 8>(-0.24722764996197658f),
        aie::broadcast<float, 8>(0.17650671840518653f),
        aie::broadcast<float, 8>(-0.13123911841646874f),
        aie::broadcast<float, 8>(0.1002086449734943f),
        aie::broadcast<float, 8>(-0.07600639833851829f),
        aie::broadcast<float, 8>(0.060117596108324414f),
        aie::broadcast<float, 8>(-0.0636321642199026f),
        aie::broadcast<float, 8>(0.051525622030943484f),
    };
#else
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif

    auto xi = as_int32(x);
    auto m_bits = aie::bit_or(aie::bit_and(xi, DAIE_MANT_MASK_VEC),
                              aie::broadcast<int32_t, 8>(0x3F800000));
    auto m_shifted = aie::add(m_bits, (int32_t)0x00400000);
    aie::vector<int32_t, 8> exp_int = aie::add(
        get_exp_i(xi),
        aie::sub(aie::downshift(m_shifted, 23), (int32_t)127));
    auto m = aie::vector_cast<float>(aie::add(
        aie::bit_and(m_shifted, DAIE_MANT_MASK_VEC),
        aie::broadcast<int32_t, 8>(0x3F400000)));

    auto m1 = aie::sub(m, 1.125f);
    auto m2 = aie::sub(m, 1.0f);
    auto y = horner_fp32(m1, coeffs);
    auto poly_part = aie::mul(m2, y).to_vector<float>();
    auto exp_f = int_to_float(exp_int);
    return aie::add(exp_f, poly_part);
}
