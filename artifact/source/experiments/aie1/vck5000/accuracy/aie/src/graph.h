#pragma once
#include <adf.h>
#include "mutual_entropy_kernels.h"
#include "common.h"

using namespace adf;

class my_graph: public graph
{
private:
	// ------kernel declaration------
	kernel accuracy_evaluation;

public:
	// ------Input and Output PLIO declaration------
    input_plio test_in;
	output_plio out_1;

	my_graph()
	{
		// ------kernel creation------
	    accuracy_evaluation = kernel::create(accuracy_evaluation_kernel);

		// ------Input and Output PLIO creation------
		// I argument: a name, that will be used to refer to the port in the block design
		// II argument: the type of the PLIO that will be read/written. Test both plio_32_bits and plio_128_bits to verify the difference
		// III argument: the path to the file that will be read/written for simulation
		test_in = input_plio::create("test_log", plio_32_bits, "data/1k_test_log.txt");
		out_1 = output_plio::create("out_plio_1", plio_32_bits, "data/out_plio_sink_1.txt");

		// ------kernel connection------
        connect<stream>(test_in.out[0], accuracy_evaluation.in[0]);
		connect<stream>(accuracy_evaluation.out[0], out_1.in[0]);

		// set kernel source and headers
		source(accuracy_evaluation)  = "src/accuracy_evaluation_kernels.cpp";
		headers(accuracy_evaluation) = {"src/mutual_entropy_kernels.h","../common/common.h"};

		// set ratio
        runtime<ratio>(accuracy_evaluation) = 0.9;
	};
};
