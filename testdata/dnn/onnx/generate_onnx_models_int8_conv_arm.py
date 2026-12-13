# int8 conv / pooling test models for the Arm int8 paths: depthwise convs that hit the dot-product and
# NEON depthwise kernels, convs with odd channel counts for the lane-indexed SDOT kernel, per-tensor
# QuantizeLinear with tails, ties and saturation, and int8 max pooling split by output rows.
# QDQ models come from onnxruntime.quantization; references from ONNX Runtime.
# Usage: python generate_onnx_models_int8_conv_arm.py   (run from testdata/dnn/onnx)
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper as h, TensorProto as TP, numpy_helper as nh
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

rng = np.random.default_rng(11)


def make_model(nodes, inputs, outputs, inits, opset=13):
    m = h.make_model(h.make_graph(nodes, "g", inputs, outputs, inits), opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 7

    return m


def save_ref(name, model_path, x):
    y = rt.InferenceSession(model_path, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), np.ascontiguousarray(y))
    print(name, x.shape, "->", y.shape)


class Reader(CalibrationDataReader):
    def __init__(self, shape):
        self.data = iter([{"x": rng.uniform(-1, 1, shape).astype(np.float32)} for _ in range(8)])

    def get_next(self):
        return next(self.data, None)


def quantized(name, float_model, shape, act=QuantType.QUInt8, per_channel=True):
    tmp = os.path.join("models", "dummy_" + name + ".onnx")
    onnx.save(float_model, tmp)
    path = os.path.join("models", name + ".onnx")
    quantize_static(tmp, path, Reader(shape), quant_format=QuantFormat.QDQ, per_channel=per_channel,
                    activation_type=act, weight_type=QuantType.QInt8)
    os.remove(tmp)
    save_ref(name, path, rng.uniform(-1, 1, shape).astype(np.float32))


def conv_model(cin, cout, k, stride, pad, group=1, dilation=1, relu=True, shape=None):
    w = (rng.standard_normal([cout, cin // group, k, k]) * 0.3).astype(np.float32)
    b = (rng.standard_normal([cout]) * 0.1).astype(np.float32)
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c" if relu else "y"], kernel_shape=[k, k], strides=[stride] * 2,
                         pads=[pad] * 4, group=group, dilations=[dilation] * 2)]
    if relu:
        nodes.append(h.make_node("Relu", ["c"], ["y"]))
    return make_model(nodes, [h.make_tensor_value_info("x", TP.FLOAT, shape)],
                      [h.make_tensor_value_info("y", TP.FLOAT, None)], [nh.from_array(w, "w"), nh.from_array(b, "b")])


# Depthwise: 20 channels (two and a half blocks of 8), odd spatial sizes. 3x3 / 5x5 with stride 1 / 2 take
# the dot-product kernel; 7x7 and dilation 2 take the NEON depthwise kernel.
C, H, W = 20, 13, 11
shape = [1, C, H, W]
for name, k, s, p, d in [("k3s1", 3, 1, 1, 1), ("k3s2", 3, 2, 1, 1), ("k5s1", 5, 1, 2, 1), ("k5s2", 5, 2, 2, 1),
                         ("k3s1_nopad", 3, 1, 0, 1), ("k7s1", 7, 1, 3, 1), ("k3d2", 3, 1, 2, 2)]:
    quantized("quantized_dw_conv_" + name, conv_model(C, C, k, s, p, group=C, dilation=d, shape=shape), shape)
quantized("quantized_dw_conv_k3s1_s8", conv_model(C, C, 3, 1, 1, group=C, shape=shape), shape, act=QuantType.QInt8)

# Dense convs with input channels that are not a multiple of 4 or 8 for the lane-indexed SDOT kernel.
for name, cin, cout, k, s, p in [("k3s1", 12, 20, 3, 1, 1), ("k3s2", 6, 12, 3, 2, 1), ("k1", 20, 36, 1, 1, 0)]:
    shp = [1, cin, 15, 9]
    quantized("quantized_conv_sdot_" + name, conv_model(cin, cout, k, s, p, shape=shp), shp)

# int8 max pooling: odd widths leave one pixel for the two-pixels-per-vector loop, 20 channels.
for name, k, s, p, ceil in [("k3s2p1", 3, 2, 1, 0), ("k2s2", 2, 2, 0, 0), ("k3s1", 3, 1, 1, 0), ("k3s2_ceil", 3, 2, 0, 1)]:
    shp = [1, C, 17, 15]
    w = (rng.standard_normal([C, C, 1, 1]) * 0.3).astype(np.float32)
    nodes = [h.make_node("Conv", ["x", "w"], ["c"], kernel_shape=[1, 1]),
             h.make_node("MaxPool", ["c"], ["y"], kernel_shape=[k, k], strides=[s, s], pads=[p] * 4, ceil_mode=ceil)]
    m = make_model(nodes, [h.make_tensor_value_info("x", TP.FLOAT, shp)], [h.make_tensor_value_info("y", TP.FLOAT, None)],
                   [nh.from_array(w, "w")])
    quantized("quantized_maxpool_rows_" + name, m, shp)
    quantized("quantized_maxpool_rows_" + name + "_s8", m, shp, act=QuantType.QInt8)

# Per-tensor QuantizeLinear, cast back to float: 105 values (not a multiple of the vector width), values on
# rounding ties and past the int range.
for name, zp, dtype in [("u8", 128, np.uint8), ("s8", -3, np.int8)]:
    scale = np.float32(0.05)
    nodes = [h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]), h.make_node("Cast", ["q"], ["y"], to=TP.FLOAT)]
    m = make_model(nodes, [h.make_tensor_value_info("x", TP.FLOAT, [1, 3, 7, 5])],
                   [h.make_tensor_value_info("y", TP.FLOAT, None)],
                   [nh.from_array(np.array(scale), "s"), nh.from_array(np.array(zp, dtype), "z")])
    path = os.path.join("models", "quantize_linear_tails_" + name + ".onnx")
    onnx.save(m, path)
    x = rng.uniform(-9, 9, [1, 3, 7, 5]).astype(np.float32)
    x.flat[::4] = (np.round(x.flat[::4] / scale) + 0.5) * scale    # ties
    x.flat[1] = 1e4; x.flat[2] = -1e4                                # saturation
    save_ref("quantize_linear_tails_" + name, path, x)

# One input and one output channel with float input: the conv counts as depthwise and also takes the
# window-packed path, which the depthwise kernel must leave alone.
shp = [1, 1, 33, 29]
quantized("quantized_dw_conv_c1_k3s2", conv_model(1, 1, 3, 2, 1, shape=shp), shp)
