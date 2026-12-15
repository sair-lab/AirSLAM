#!/usr/bin/env python3
"""Make upstream output/superpoint_v1_sim_int32.onnx parseable by TensorRT 10.

The upstream model was "simplified to int32" for TensorRT 8, whose Shape op produced
int32. TensorRT 10 has native int64 shape tensors, so Concat/Mul/Slice between
Shape outputs (int64) and the int32 shape constants fail to parse
("concat input tensors 0 and 3 have incompatible types Int64 and Int32").
All INT32 initializers of this graph are shape/index constants (Slice params, Gather
indices, Reshape dims, the x8 cell size); casting them to INT64 is lossless and leaves
every float weight and every op untouched.
usage: fix_superpoint_onnx.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
n = 0
for i, init in enumerate(m.graph.initializer):
    if init.data_type == onnx.TensorProto.INT32:
        a = numpy_helper.to_array(init).astype(np.int64)
        new = numpy_helper.from_array(a, init.name)
        m.graph.initializer[i].CopyFrom(new)
        n += 1
# drop stale value_info so TRT/onnx re-infer the int64 types
del m.graph.value_info[:]
onnx.checker.check_model(m)
onnx.save(m, dst)
print(f"converted {n} INT32 initializers to INT64 -> {dst}")
