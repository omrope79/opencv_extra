# ConvInteger dequantization fusion test models, run from testdata/dnn/onnx
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper, numpy_helper, TensorProto


def generate_conv_integer_dequant(name, x_shape, cout, k, group=1, w_scale=None, bias=None, swish=False):
    # DynamicQuantizeLinear -> ConvInteger -> Cast -> Mul(x_scale * w_scale) [-> Add(bias)] [-> x * Sigmoid(x)],
    # as onnxruntime quantize_dynamic writes a conv; w_scale and bias are arrays of the shape to store
    cin, nsp = x_shape[1], len(x_shape) - 2
    inits = [numpy_helper.from_array(np.random.randint(-127, 128, (cout, cin // group) + (k,) * nsp).astype(np.int8), "w"),
             numpy_helper.from_array(np.array(0, np.int8), "w_zero_point"),
             numpy_helper.from_array(w_scale, "w_scale")]
    nodes = [helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "x_scale", "x_zero_point"]),
             helper.make_node("ConvInteger", ["xq", "w", "x_zero_point", "w_zero_point"], ["acc"],
                              kernel_shape=[k] * nsp, pads=[k // 2] * (2 * nsp), group=group),
             helper.make_node("Cast", ["acc"], ["acc_f"], to=TensorProto.FLOAT),
             helper.make_node("Mul", ["x_scale", "w_scale"], ["scale"]),
             helper.make_node("Mul", ["acc_f", "scale"], ["y0"])]
    cur = "y0"
    if bias is not None:
        inits.append(numpy_helper.from_array(bias, "bias"))
        nodes.append(helper.make_node("Add", [cur, "bias"], ["y1"]))
        cur = "y1"
    if swish:
        nodes += [helper.make_node("Sigmoid", [cur], ["sig"]),
                  helper.make_node("Mul", [cur, "sig"], ["y2"])]
        cur = "y2"
    out_shape = [x_shape[0], cout] + list(x_shape[2:])
    graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x_shape))],
                              [helper.make_tensor_value_info(cur, TensorProto.FLOAT, out_shape)], inits)
    model = helper.make_model(graph, producer_name="github.com/opencv/opencv_extra",
                              opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
    onnx.checker.check_model(model)
    model_path = os.path.join("models", name + ".onnx")
    onnx.save(model, model_path)

    x = np.random.uniform(-1, 3, x_shape).astype(np.float32)
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL  # follow the unfused graph
    y = rt.InferenceSession(model_path, so, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), y)
    print(name, "input", x.shape, "output", y.shape)


np.random.seed(3)
# 12 channels fill one and a half blocks of 8, and a width of 13 leaves a tail after 4-pixel steps
generate_conv_integer_dequant("convinteger_fusion_swish", (1, 8, 9, 13), 12, 3,
                              w_scale=np.array(0.004, np.float32),
                              bias=np.random.uniform(-1, 1, (1, 12, 1, 1)).astype(np.float32), swish=True)
# depthwise, a per-channel weight scale and no bias
generate_conv_integer_dequant("convinteger_fusion_depthwise", (1, 16, 10, 11), 16, 3, group=16,
                              w_scale=np.random.uniform(0.002, 0.008, (16, 1, 1)).astype(np.float32))
# a 1-D bias broadcasts along the width, not the channels, so the Add must stay
generate_conv_integer_dequant("convinteger_fusion_row_bias", (1, 8, 6, 16), 16, 1,
                              w_scale=np.array(0.004, np.float32),
                              bias=np.random.uniform(-1, 1, 16).astype(np.float32))
# a 1-D conv: its bias [1, C, 1] sits on the channel axis of the 3-D output
generate_conv_integer_dequant("convinteger_fusion_1d", (1, 8, 21), 16, 3,
                              w_scale=np.array(0.004, np.float32),
                              bias=np.random.uniform(-1, 1, (1, 16, 1)).astype(np.float32))
