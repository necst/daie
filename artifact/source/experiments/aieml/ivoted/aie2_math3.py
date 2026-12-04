# section-3/aie2_math3.py -*- Python -*-

import argparse
import os
import sys

import numpy as np

# Prevent aie.iron package init from probing hardware through pyxrt import.
sys.modules.setdefault("pyxrt", None)

from aie.iron.kernel import Kernel
from aie.iron.dataflow.objectfifo import ObjectFifo
from aie.iron.program import Program
from aie.iron.runtime.runtime import Runtime
from aie.iron.worker import Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1Col1, NPU2
from aie.iron.placers import SequentialPlacer


def my_math3_program(dev, in1_size, in2_size, out_size, trace_size):
    in_dtype = np.int16
    out_dtype = np.int16

    input_tensor_size = in1_size // in_dtype(0).nbytes
    tensor_size = out_size // out_dtype(0).nbytes
    tile_size = 1024
    mode_words_per_tile = 5
    if input_tensor_size != tensor_size:
        raise ValueError(
            f"in1_size ({in1_size} bytes) must produce exactly {tensor_size} bf16 values"
        )
    if tensor_size != 65536:
        raise ValueError(
            f"out_size ({out_size} bytes) must produce exactly 65536 bf16 values"
        )
    if tensor_size % tile_size != 0:
        raise ValueError(
            f"out_size ({out_size} bytes) must produce tensor_size divisible by tile_size={tile_size}"
        )

    num_tiles = tensor_size // tile_size
    expected_mode_size = num_tiles * mode_words_per_tile * np.dtype(np.int32).itemsize
    assert in2_size == expected_mode_size, (
        f"mode input must be exactly {expected_mode_size} bytes "
            f"({num_tiles} tiles * 5 int32 values)"
    )

    in_tensor_ty = np.ndarray[(input_tensor_size,), np.dtype[in_dtype]]
    tensor_ty = np.ndarray[(tensor_size,), np.dtype[out_dtype]]
    in_tile_ty = np.ndarray[(tile_size,), np.dtype[in_dtype]]
    tile_ty = np.ndarray[(tile_size,), np.dtype[out_dtype]]
    mode_ty = np.ndarray[(5,), np.dtype[np.int32]]
    mode_tensor_ty = np.ndarray[(num_tiles, 5), np.dtype[np.int32]]

    kernel_obj = os.environ.get("MATH3_KERNEL_OBJ", "math3_kernel.o")
    math3_fn = Kernel("math3_kernel", kernel_obj, [mode_ty, in_tile_ty, tile_ty, np.int32])

    of_mode = ObjectFifo(mode_ty, name="mode")
    of_in = ObjectFifo(in_tile_ty, name="in")
    of_out = ObjectFifo(tile_ty, name="out")

    def core_fn(of_mode, of_in, of_out, math3_kernel_fn):
        for _ in range_(num_tiles):
            m = of_mode.acquire(1)
            x = of_in.acquire(1)
            y = of_out.acquire(1)
            math3_kernel_fn(m, x, y, tile_size)
            of_out.release(1)
            of_in.release(1)
            of_mode.release(1)

    my_worker = Worker(core_fn, [of_mode.cons(), of_in.cons(), of_out.prod(), math3_fn])

    rt = Runtime()
    with rt.sequence(mode_tensor_ty, in_tensor_ty, tensor_ty) as (m_in, x_in, c_out):
        rt.enable_trace(trace_size, workers=[my_worker])
        rt.start(my_worker)
        rt.fill(of_mode.prod(), m_in)
        rt.fill(of_in.prod(), x_in)
        rt.drain(of_out.cons(), c_out, wait=True)

    my_program = Program(dev, rt)
    return my_program.resolve_program(SequentialPlacer())


if len(sys.argv) < 5:
    raise ValueError("[ERROR] Need at least 4 arguments (dev, in1_size, in2_size, out_size)")

p = argparse.ArgumentParser()
p.add_argument("-d", "--dev", required=True, dest="device", help="AIE Device")
p.add_argument("-i1s", "--in1_size", required=True, dest="in1_size", help="Input 1 size")
p.add_argument("-i2s", "--in2_size", required=True, dest="in2_size", help="Input 2 size")
p.add_argument("-os", "--out_size", required=True, dest="out_size", help="Output size")
p.add_argument("-t", "--trace_size", required=False, dest="trace_size", default=0, help="Trace buffer size")
opts = p.parse_args(sys.argv[1:])

if opts.device == "npu":
    dev = NPU1Col1()
elif opts.device == "npu2":
    dev = NPU2()
else:
    raise ValueError("[ERROR] Device name {} is unknown".format(sys.argv[1]))

in1_size = int(opts.in1_size)
in2_size = int(opts.in2_size)
out_size = int(opts.out_size)
trace_size = int(opts.trace_size)

module = my_math3_program(dev, in1_size, in2_size, out_size, trace_size)
print(module)
