# vector_env_accuracy.py -*- Python -*-
#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import numpy as np
from ml_dtypes import bfloat16

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1Col1
from aie.iron.placers import SequentialPlacer


def my_eltwise_inv():
    N = 65536
    n = 1024
    n_cores = 4
    tiles = (N // n) // n_cores

    tensor_ty = np.ndarray[(N,), np.dtype[bfloat16]]
    memtile_ty = np.ndarray[(n * n_cores,), np.dtype[bfloat16]]
    tile_ty = np.ndarray[(n,), np.dtype[bfloat16]]

    inv_bf16_1024 = Kernel("inv_bf16_1024", "kernels.a", [tile_ty, tile_ty])

    in_fifo = ObjectFifo(memtile_ty, name="inA")
    out_fifo = ObjectFifo(memtile_ty, name="outC")
    in_tiles = in_fifo.cons().split(
        offsets=[n * i for i in range(n_cores)], obj_types=[tile_ty] * n_cores
    )
    out_tiles = out_fifo.prod().join(
        offsets=[n * i for i in range(n_cores)], obj_types=[tile_ty] * n_cores
    )

    def core_fn(a_in, c_out, kernel):
        for _ in range_(tiles):
            out_elem = c_out.acquire(1)
            in_elem = a_in.acquire(1)
            kernel(in_elem, out_elem)
            a_in.release(1)
            c_out.release(1)

    workers = []
    for i in range(n_cores):
        workers.append(
            Worker(core_fn, fn_args=[in_tiles[i].cons(), out_tiles[i].prod(), inv_bf16_1024])
        )

    rt = Runtime()
    with rt.sequence(tensor_ty, tensor_ty) as (a_in, c_out):
        rt.start(*workers)
        rt.fill(in_fifo.prod(), a_in)
        rt.drain(out_fifo.cons(), c_out, wait=True)

    return Program(NPU1Col1(), rt).resolve_program(SequentialPlacer())


print(my_eltwise_inv())
