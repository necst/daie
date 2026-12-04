import sys
import os
N = int(os.environ['ELEMENTS'])
sys.modules.setdefault('pyxrt', None)
import numpy as np
from aie.iron.kernel import Kernel
from aie.iron.dataflow.objectfifo import ObjectFifo
from aie.iron.program import Program
from aie.iron.runtime.runtime import Runtime
from aie.iron.worker import Worker
from aie.iron.device import NPU1Col1
from aie.iron.placers import SequentialPlacer
from aie.iron.controlflow import range_
from aie.utils.trace_events_enum import CoreEvent

M = np.ndarray[(2,), np.dtype[np.int32]]
X = np.ndarray[(N,), np.dtype[np.int16]]
Y = np.ndarray[(N,), np.dtype[np.int32]]
MT = np.ndarray[(128,), np.dtype[np.int32]]
XT = np.ndarray[(64*N,), np.dtype[np.int16]]
YT = np.ndarray[(64*N,), np.dtype[np.int32]]
k = Kernel('primitive_cc', 'kernel.o', [M,X,Y])
m,x,y = ObjectFifo(M,name='mode'),ObjectFifo(X,name='input'),ObjectFifo(Y,name='output')
def core(m,x,y,k):
    for _ in range_(64):
        mm,xx,yy = m.acquire(1),x.acquire(1),y.acquire(1)
        k(mm,xx,yy)
        y.release(1)
        x.release(1)
        m.release(1)
w = Worker(core,[m.cons(),x.cons(),y.prod(),k],stack_size=4096)
r = Runtime()
with r.sequence(MT,XT,YT) as (mm,xx,yy):
    r.enable_trace(8192,workers=[w],ddr_id=4,coretile_events=[CoreEvent.INSTR_EVENT_0,CoreEvent.INSTR_EVENT_1])
    r.start(w)
    r.fill(m.prod(),mm)
    r.fill(x.prod(),xx)
    r.drain(y.cons(),yy,wait=True)
print(Program(NPU1Col1(),r).resolve_program(SequentialPlacer()))
