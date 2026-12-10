# Generates timm-style attention test models for opencv_extra (dnn/onnx/models + data):
#   attention_split_squeeze               qkv -> Reshape -> Transpose -> Split -> 3 Squeeze, Q * const scale
#   attention_split_squeeze_runtime_scale the same with scaled_dot_product_attention's runtime scale
#                                         (Shape -> Slice -> Cast -> Sqrt -> Div(1, .) -> Sqrt) on Q and K^T
# Reference outputs come from ONNX Runtime.  Usage: python generate_onnx_model_attention_split_squeeze.py <testdata/dnn/onnx>
import os, sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, TensorProto as TP, numpy_helper as nh

N, C, H = 13, 24, 3
D = C // H


def build(name, runtime_scale):
    rng = np.random.default_rng(7)
    w_qkv = (rng.standard_normal([C, 3 * C]) * 0.3).astype(np.float32)
    b_qkv = (rng.standard_normal([3 * C]) * 0.3).astype(np.float32)
    inits = [nh.from_array(w_qkv, "w_qkv"), nh.from_array(b_qkv, "b_qkv"),
             nh.from_array(np.array([1, N, 3, H, D], np.int64), "qkv_shape"),
             nh.from_array(np.array([1, 1, 1], np.int64), "split"),
             nh.from_array(np.array([0], np.int64), "axis0"),
             nh.from_array(np.array([1, N, C], np.int64), "out_shape")]
    nodes = [
        h.make_node("MatMul", ["x", "w_qkv"], ["qkv_mm"]),
        h.make_node("Add", ["b_qkv", "qkv_mm"], ["qkv"]),
        h.make_node("Reshape", ["qkv", "qkv_shape"], ["qkv5"]),
        h.make_node("Transpose", ["qkv5"], ["qkv_t"], perm=[2, 0, 3, 1, 4]),
        h.make_node("Split", ["qkv_t", "split"], ["q0", "k0", "v0"], axis=0),
        h.make_node("Squeeze", ["q0", "axis0"], ["q"]),
        h.make_node("Squeeze", ["k0", "axis0"], ["k"]),
        h.make_node("Squeeze", ["v0", "axis0"], ["v"]),
        h.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
    ]
    if runtime_scale:
        inits += [nh.from_array(np.array([-1], np.int64), "minus1"),
                  nh.from_array(np.array([np.iinfo(np.int64).max], np.int64), "int_max"),
                  nh.from_array(np.array(1.0, np.float32), "one")]
        nodes += [
            h.make_node("Shape", ["q"], ["q_shape"]),
            h.make_node("Slice", ["q_shape", "minus1", "int_max"], ["d"]),
            h.make_node("Cast", ["d"], ["d_f"], to=TP.FLOAT),
            h.make_node("Sqrt", ["d_f"], ["sqrt_d"]),
            h.make_node("Div", ["one", "sqrt_d"], ["inv_sqrt_d"]),
            h.make_node("Sqrt", ["inv_sqrt_d"], ["s"]),
            h.make_node("Mul", ["q", "s"], ["qs"]),
            h.make_node("Mul", ["kt", "s"], ["kts"]),
            h.make_node("MatMul", ["qs", "kts"], ["scores"]),
        ]
    else:
        inits += [nh.from_array(np.array(D ** -0.5, np.float32), "scale")]
        nodes += [
            h.make_node("Mul", ["q", "scale"], ["qs"]),
            h.make_node("MatMul", ["qs", "kt"], ["scores"]),
        ]
    nodes += [
        h.make_node("Softmax", ["scores"], ["probs"], axis=-1),
        h.make_node("MatMul", ["probs", "v"], ["ctx"]),
        h.make_node("Transpose", ["ctx"], ["ctx_t"], perm=[0, 2, 1, 3]),
        h.make_node("Reshape", ["ctx_t", "out_shape"], ["y"]),
    ]
    g = h.make_graph(nodes, name, [h.make_tensor_value_info("x", TP.FLOAT, [1, N, C])],
                     [h.make_tensor_value_info("y", TP.FLOAT, [1, N, C])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def main(dst):
    for name, runtime in (("attention_split_squeeze", False), ("attention_split_squeeze_runtime_scale", True)):
        m = build(name, runtime)
        model_path = os.path.join(dst, "models", name + ".onnx")
        onnx.save(m, model_path)
        x = np.random.default_rng(3).uniform(-1, 1, [1, N, C]).astype(np.float32)
        y = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        np.save(os.path.join(dst, "data", "input_" + name + ".npy"), x)
        np.save(os.path.join(dst, "data", "output_" + name + ".npy"), y)
        print(name, y.shape)


if __name__ == "__main__":
    main(sys.argv[1])
