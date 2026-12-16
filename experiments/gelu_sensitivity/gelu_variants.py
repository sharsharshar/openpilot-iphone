"""How sensitive is the driving model to the way GELU is computed?

Replaces all Gelu nodes in the float32 ONNX model (20 nodes, all `approximate="tanh"`, in the v0.11.2 model; 37 nodes in the
openpilot 1.0 model, 19 `approximate="none"` (exact erf) and 18 `tanh`) with alternatives built only from operations every
accelerator has, runs the reference sequence with state carried, and reports the difference from the reference outputs.
The form of each node is read from its `approximate` attribute. Variants: "tanh"/"exact" set all nodes to that form (a no-op for
nodes that already have it); "sigmoid" and "pwl" replace every node; the piecewise-linear function approximates each node's OWN
form (tanh or erf). The state input shapes are read from the model, so the script works for either model.

Usage: python -I gelu_variants.py <driving_supercombo_fp32.onnx> <driving_reference_fp32.npz>
(the reference must be the outputs of that same model: keys frames, desire, traffic_convention, action_t, outputs)
"""
import sys, os, math
import collections
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

model_path, ref_path = sys.argv[1], sys.argv[2]
_z = np.load(ref_path); ref = {k: _z[k] for k in _z.files}      # in memory (an npz would be re-read at every access)
if "frames" not in ref:       # a reference that stores only outputs: the frames are the ones of real_reference_fp32.npz next to it
    ref["frames"] = np.load(os.path.join(os.path.dirname(os.path.abspath(ref_path)), "real_reference_fp32.npz"))["frames"]

def gelu_tanh(x): return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
_erf = np.vectorize(math.erf)
def gelu_exact(x): x = np.asarray(x, float); return 0.5 * x * (1 + _erf(x / math.sqrt(2)))
def node_form(n):
    """'tanh' or 'none' (exact erf): the node's `approximate` attribute (ONNX default: none)"""
    return next((a.s.decode() for a in n.attribute if a.name == "approximate"), "none")
FORMS = collections.Counter(node_form(n) for n in onnx.load(model_path, load_external_data=False).graph.node if n.op_type == "Gelu")

def const(name, arr): return numpy_helper.from_array(np.asarray(arr, np.float32), name)

def variant_model(kind, **kw):
    m = onnx.load(model_path); g = m.graph
    new_nodes, inits = [], []
    for n in g.node:
        if n.op_type != "Gelu":
            new_nodes.append(n); continue
        x, y, p = n.input[0], n.output[0], n.name.replace("/", "_") + "_"
        if kind == "asis":           # unchanged
            new_nodes.append(n)
        elif kind in ("tanh", "exact"):   # all nodes in the tanh form / in the erf form
            new_nodes.append(n if node_form(n) == ("tanh" if kind == "tanh" else "none") else helper.make_node("Gelu", [x], [y], approximate=("tanh" if kind == "tanh" else "none")))
        elif kind == "sigmoid":      # x * sigmoid(1.702 x)
            inits.append(const(p + "k", 1.702))
            new_nodes += [helper.make_node("Mul", [x, p + "k"], [p + "a"]), helper.make_node("Sigmoid", [p + "a"], [p + "b"]),
                          helper.make_node("Mul", [x, p + "b"], [y])]
        elif kind == "pwl":          # piecewise linear: g(t0) + sum_k c_k * relu(x - t_k)
            K, lo, hi = kw["segments"], kw.get("lo", -6.0), kw.get("hi", 6.0)
            t = np.linspace(lo, hi, K + 1); gv = (gelu_tanh if node_form(n) == "tanh" else gelu_exact)(t)    # the node's own form
            slopes = np.diff(gv) / np.diff(t)
            c = np.concatenate([[slopes[0]], np.diff(slopes), [1.0 - slopes[-1]]])   # slope 0 left of lo, 1 right of hi
            inits += [const(p + "t", t), const(p + "c", c), const(p + "g0", gv[0]), numpy_helper.from_array(np.array([-1], np.int64), p + "ax")]
            new_nodes += [helper.make_node("Unsqueeze", [x, p + "ax"], [p + "u"]), helper.make_node("Sub", [p + "u", p + "t"], [p + "d"]),
                          helper.make_node("Relu", [p + "d"], [p + "r"]), helper.make_node("Mul", [p + "r", p + "c"], [p + "m"]),
                          helper.make_node("ReduceSum", [p + "m", p + "ax"], [p + "s"], keepdims=0), helper.make_node("Add", [p + "s", p + "g0"], [y])]
    del g.node[:]; g.node.extend(new_nodes); g.initializer.extend(inits); del g.value_info[:]
    return m.SerializeToString()

def run(model_bytes):
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", 0))      # 0 = onnxruntime default
    sess = ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"]); outs = [o.name for o in sess.get_outputs()]
    T = {"tensor(uint8)": np.uint8, "tensor(float16)": np.float16, "tensor(float)": np.float32}
    st = {i.name: np.zeros(i.shape, T[i.type]) for i in sess.get_inputs() if "next_" + i.name in outs}      # state shapes from the model
    res = []
    for t in range(len(ref["frames"])):
        o = dict(zip(outs, sess.run(outs, {"new_img": ref["frames"][t], "desire": ref["desire"][t], "traffic_convention": ref["traffic_convention"][t], "action_t": ref["action_t"][t], **st})))
        res.append(o["outputs"][0]); st = {k: o["next_" + k] for k in st}
    d = np.abs(np.stack(res) - ref["outputs"]); return d.max(), d.mean(1).max(), d.mean()

xs = np.linspace(-8, 8, 200001)
def fn_err_vs(f, g): e = np.abs(f(xs) - g(xs)); return e.max()
def pwl_fn(K, base, lo=-6.0, hi=6.0):
    t = np.linspace(lo, hi, K + 1); gv = base(t)
    return lambda x: np.where(x < lo, gv[0], np.where(x > hi, gv[-1] + (x - hi), np.interp(x, t, gv)))
exact = gelu_exact
def case_list():
    """(label, kind, kwargs, function that the variant computes for a tanh-form node). Labels of the v0.11.2 study are kept."""
    one = len(FORMS) == 1
    c = [(("tanh form (as shipped)" if one and "tanh" in FORMS else "exact erf form (as shipped)" if one else "as shipped (mixed forms: %s)" % ", ".join("%d %s" % (v, "erf" if k == "none" else k) for k, v in FORMS.items())), "asis", {}, None)]
    if not one or "tanh" not in FORMS: c.append(("tanh form, all nodes", "tanh", {}, gelu_tanh))
    c.append(("exact erf form", "exact", {}, exact))
    c.append(("x * sigmoid(1.702 x)", "sigmoid", {}, lambda x: x / (1 + np.exp(-1.702 * x))))
    c += [(f"piecewise linear, {K} segments", "pwl", {"segments": K}, pwl_fn(K, gelu_tanh)) for K in (8, 16, 32, 64)]
    return c
if __name__ == "__main__":
    print("Gelu nodes by form (approximate attribute):", dict(FORMS))
    print(f"{'GELU implementation':44} {'max fn err vs tanh':>18} {'vs erf':>8} | model outputs vs reference: {'worst':>8} {'worst step mean':>16} {'overall mean':>13}")
    for label, kind, kw, f in case_list():
        mx, wm, om = run(variant_model(kind, **kw))
        e = (lambda g: "%8.5f" % fn_err_vs(f, g)) if f else None
        print(f"{label:44} {e(gelu_tanh) if f else '       -':>18} {e(gelu_exact) if f else '       -':>8} | {'':28} {mx:8.3f} {wm:16.4f} {om:13.5f}", flush=True)
