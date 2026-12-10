# Dynamic-quantization test models for the int8 MatMul / conv kernels: DynamicQuantizeLinear with tails,
# all-positive and constant inputs; DynamicQuantizeLinear + MatMulInteger with row counts and column counts
# on both sides of the SME kernel's limits; long-sum QDQ convs and a ConvInteger for the SME conv path.
# References from ONNX Runtime (without graph optimizations for the hand-built models).  Usage: python generate_onnx_models_int8_matmul_sme.py   (from testdata/dnn/onnx)
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper as h, TensorProto as TP, numpy_helper as nh
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

rng = np.random.default_rng(12)


def make_model(nodes, x_shape, inits, opset=13):
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", TP.FLOAT, x_shape)],
                                  [h.make_tensor_value_info("y", TP.FLOAT, None)], inits),
                     opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 7
    return m


def save(name, model, x):
    path = os.path.join("models", name + ".onnx")
    onnx.save(model, path)
    save_ref(name, path, x, exact=True)


def save_ref(name, path, x, exact=False):
    # exact: no graph optimizations, so ONNX Runtime keeps the ONNX integer semantics instead of its own
    # fused dynamic-quantization kernels
    so = rt.SessionOptions()
    if exact:
        so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    y = rt.InferenceSession(path, so, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), np.ascontiguousarray(y))
    print(name, x.shape, "->", y.shape)


# DynamicQuantizeLinear, dequantized again so one float output carries y, scale and zero point.
dql = [h.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
       h.make_node("DequantizeLinear", ["q", "s", "z"], ["y"])]
x = rng.uniform(-3, 5, [1, 3, 37]).astype(np.float32)             # 111 values: SIMD body and tail
save("dynamic_quantize_linear_tails", make_model(dql, [1, 3, 37], []), x)
x = rng.uniform(0.5, 4, [2, 333]).astype(np.float32)              # min > 0: the range is clamped to 0
save("dynamic_quantize_linear_positive", make_model(dql, [2, 333], []), x)
x = np.full([1, 70], -1.25, np.float32)                           # one value: max == min
save("dynamic_quantize_linear_constant", make_model(dql, [1, 70], []), x)


# x -> DynamicQuantizeLinear -> MatMulInteger(const int8 B) -> Cast -> Mul(x_scale * w_scale): the
# dynamic-quantization form that the importer fuses into MatMulInt8.
def matmul_integer(name, M, K, N):
    w = rng.integers(-127, 128, [K, N]).astype(np.int8)
    w_scale = np.float32(0.02)
    nodes = [h.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
             h.make_node("MatMulInteger", ["q", "w", "z"], ["acc"]),
             h.make_node("Cast", ["acc"], ["accf"], to=TP.FLOAT),
             h.make_node("Mul", ["s", "ws"], ["sc"]),
             h.make_node("Mul", ["accf", "sc"], ["y"])]
    x = rng.uniform(-2, 2, [1, M, K]).astype(np.float32)
    save(name, make_model(nodes, [1, M, K], [nh.from_array(w, "w"), nh.from_array(np.array(w_scale), "ws")]), x)


for M, K, N in [(3, 72, 40), (8, 64, 48), (37, 64, 48), (130, 96, 80), (37, 72, 40)]:
    matmul_integer(f"matmulinteger_dql_m{M}_k{K}_n{N}", M, K, N)


class Reader(CalibrationDataReader):
    def __init__(self, shape):
        self.data = iter([{"x": rng.uniform(-1, 1, shape).astype(np.float32)} for _ in range(8)])

    def get_next(self):
        return next(self.data, None)


# QDQ convs whose reduction (Cin * kh * kw) is long enough for the SME int8 conv path; output channel
# counts that are not a multiple of 16, a stride-2 1x1 and a fused ReLU.
for name, cin, cout, k, s, p, hw in [("k3_c16", 16, 24, 3, 1, 1, (15, 13)), ("k1_c128_s2", 128, 40, 1, 2, 0, (9, 11)),
                                     ("k3_c24_s2", 24, 40, 3, 2, 1, (17, 13))]:
    shp = [1, cin, *hw]
    w = (rng.standard_normal([cout, cin, k, k]) * 0.1).astype(np.float32)
    b = (rng.standard_normal([cout]) * 0.1).astype(np.float32)
    m = make_model([h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[k, k], strides=[s, s], pads=[p] * 4),
                    h.make_node("Relu", ["c"], ["y"])], shp, [nh.from_array(w, "w"), nh.from_array(b, "b")])
    tmp = os.path.join("models", "dummy.onnx")
    onnx.save(m, tmp)
    name = "quantized_conv_long_" + name
    path = os.path.join("models", name + ".onnx")
    quantize_static(tmp, path, Reader(shp), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    os.remove(tmp)
    save_ref(name, path, rng.uniform(-1, 1, shp).astype(np.float32))

# ConvInteger with a long reduction and 40 output channels, dequantized: the int32 output of the SME path.
w = rng.integers(-127, 128, [40, 16, 3, 3]).astype(np.int8)
nodes = [h.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
         h.make_node("ConvInteger", ["q", "w", "z"], ["acc"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
         h.make_node("Cast", ["acc"], ["accf"], to=TP.FLOAT),
         h.make_node("Mul", ["s", "ws"], ["sc"]),
         h.make_node("Mul", ["accf", "sc"], ["y"])]
save("convinteger_long_k3", make_model(nodes, [1, 16, 14, 11], [nh.from_array(w, "w"), nh.from_array(np.array(np.float32(0.01)), "ws")]),
     rng.uniform(-1, 1, [1, 16, 14, 11]).astype(np.float32))
