# Test models for the transformer layer changes: Softmax over the last axis with odd row lengths, large
# values and masked (-inf) entries; GatherND with negative indices, with and without batch_dims; the Pow
# form of tanh GELU (gelu_new) after a MatMul; and a net whose first buffer plan is far larger than what is
# live at once, so later inferences run on the re-planned buffers.
# References from ONNX Runtime.  Usage: python generate_onnx_models_transformer_layers.py   (from testdata/dnn/onnx)
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper as h, TensorProto as TP, numpy_helper as nh

rng = np.random.default_rng(15)


def save(name, nodes, x, inits, opset=13, x_type=TP.FLOAT):
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", x_type, list(x.shape))],
                                  [h.make_tensor_value_info("y", TP.FLOAT, None)], inits),
                     opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 7
    path = os.path.join("models", name + ".onnx")
    onnx.save(m, path)
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    y = rt.InferenceSession(path, so, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), np.ascontiguousarray(y))
    print(name, x.shape, "->", y.shape)


def c(name, a, dtype=np.float32):
    return nh.from_array(np.asarray(a, dtype), name)


# Softmax over the last axis: rows of 37 (vector body + tail) and 1, values up to +-60, and an additive
# mask with -inf in some (never all) positions of each row.
mask = np.where(rng.uniform(0, 1, [2, 3, 37]) < 0.3, -np.inf, 0).astype(np.float32)
mask[..., 0] = 0
save("softmax_last_axis_masked", [h.make_node("Add", ["x", "m"], ["s"]), h.make_node("Softmax", ["s"], ["y"], axis=-1)],
     rng.uniform(-60, 60, [2, 3, 37]).astype(np.float32), [c("m", mask)])
save("softmax_last_axis_len1", [h.make_node("Softmax", ["x"], ["y"], axis=-1)],
     rng.uniform(-5, 5, [4, 5, 1]).astype(np.float32), [])

# GatherND with negative indices.
save("gathernd_negative_indices", [h.make_node("GatherND", ["x", "i"], ["y"])],
     rng.standard_normal([5, 4, 3]).astype(np.float32), [c("i", [[-1, 2], [0, -4], [3, -1], [-5, 0]], np.int64)])
save("gathernd_negative_indices_batch_dims", [h.make_node("GatherND", ["x", "i"], ["y"], batch_dims=1)],
     rng.standard_normal([2, 5, 3]).astype(np.float32), [c("i", [[[-1], [0]], [[2], [-5]]], np.int64)])

# gelu_new as GPT-2 exports it: 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * pow(x, 3)))).
K, N = 32, 48
nodes = [h.make_node("MatMul", ["x", "w"], ["mm"]), h.make_node("Add", ["mm", "b"], ["a"]),
         h.make_node("Pow", ["a", "three"], ["p"]), h.make_node("Mul", ["p", "k"], ["pk"]),
         h.make_node("Add", ["a", "pk"], ["inner"]), h.make_node("Mul", ["inner", "sq"], ["arg"]),
         h.make_node("Tanh", ["arg"], ["th"]), h.make_node("Add", ["th", "one"], ["th1"]),
         h.make_node("Mul", ["a", "half"], ["ah"]), h.make_node("Mul", ["ah", "th1"], ["y"])]
save("gelu_pow_tanh", nodes, rng.uniform(-2, 2, [1, 9, K]).astype(np.float32),
     [c("w", rng.standard_normal([K, N]) * 0.3), c("b", rng.standard_normal([N]) * 0.1), c("three", 3.0),
      c("k", 0.044715), c("sq", np.sqrt(2 / np.pi)), c("one", 1.0), c("half", 0.5)])

# Buffers are first handed out without sizes, the most recently freed first. Each round frees a big and a
# small buffer, the small one last, right before the next 32 MB Tile output: the first plan grows the small
# buffer while the big one stays free, so it ends up with a big buffer per round, while a plan by size reuses
# them. Later inferences run on the re-planned buffers. Only max reductions, so the result is exact.
reps = c("reps", [1, 2048, 1, 1], np.int64)
n = 5
nodes = [h.make_node("Mul", ["x", f"k{i}"], [f"p{i}"]) for i in range(n)]
inits = [reps] + [c(f"k{i}", 0.5 + i) for i in range(n)] + [c("two", 2.0)]
for i in range(n):
    nodes.append(h.make_node("Tile", ["x" if i == 0 else f"q{i - 1}", "reps"], [f"b{i}"]))
    if i > 0:
        nodes.append(h.make_node("ReduceMax", [f"c{i - 1}"], [f"m{i - 1}"], keepdims=1))
    nodes += [h.make_node("Mul", [f"p{i}", "two"], [f"q{i}"]),
              h.make_node("Concat", [f"p{i}", f"b{i}"], [f"c{i}"], axis=1)]
nodes += [h.make_node("ReduceMax", [f"c{n - 1}"], [f"m{n - 1}"], keepdims=1),
          h.make_node("ReduceMax", [f"q{n - 1}"], [f"m{n}"], keepdims=1),
          h.make_node("Concat", [f"m{i}" for i in range(n + 1)], ["y"], axis=1)]
save("buffer_replan_sizes", nodes, rng.uniform(-1, 1, [1, 1, 64, 64]).astype(np.float32), inits)
