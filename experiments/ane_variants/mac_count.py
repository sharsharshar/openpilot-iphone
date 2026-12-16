"""Multiply-accumulates and weight sizes of a model by part (Conv / Gemm / MatMul), to put the variants in proportion.
Usage: python -I mac_count.py <model.onnx> [--json out.json]

Works on any of the models (old or new openpilot small model, lean or full, any variant): everything comes from the graph.
Classes: Conv dense kxk (stem), Conv 1x1, Conv depthwise KxK (one line per kernel size), Conv grouped (other), Gemm (vector x matrix),
MatMul with weights (token linears; rows = product of the leading dims), MatMul activation x activation (attention).
MACs of Conv = output elements * (in channels per group) * kernel area; Gemm / MatMul = rows * K * N. Nothing else (Add, Mul, Gelu,
LayerNorm, Softmax, data movement) is counted, so the total is the multiply-accumulate work, not a time estimate.
"""
import json, sys
import numpy as np, onnx
from onnx import shape_inference, numpy_helper


def count(path):
    m = shape_inference.infer_shapes(onnx.load(path)); g = m.graph
    S = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input) + list(g.output)}
    I = {i.name: numpy_helper.to_array(i).shape for i in g.initializer}
    tot = {}
    def add(k, macs, params):
        a = tot.setdefault(k, [0, 0, 0]); a[0] += macs; a[1] += params; a[2] += 1
    for n in g.node:
        if n.op_type == "Conv":
            w = I[n.input[1]]; o = S[n.output[0]]
            grp = [a.i for a in n.attribute if a.name == "group"][0]; cin = S[n.input[0]][1]
            if grp > 1 and grp == cin:
                kind = f"Conv depthwise {w[2]}x{w[3]}"
            elif grp > 1:
                kind = "Conv grouped (other)"
            else:
                kind = "Conv 1x1" if w[2] * w[3] == 1 else f"Conv dense {w[2]}x{w[3]}"
            add(kind, int(np.prod(o)) * w[1] * w[2] * w[3], int(np.prod(w)))
        elif n.op_type == "Gemm":
            w = I[n.input[1]]; rows = int(np.prod(S[n.input[0]][:-1])); add("Gemm (vector x matrix)", rows * w[0] * w[1], int(np.prod(w)))
        elif n.op_type == "MatMul" and n.input[1] in I:
            w = I[n.input[1]]; rows = int(np.prod(S[n.input[0]][:-1])); add("MatMul with weights (token linears)", rows * w[0] * w[1], int(np.prod(w)))
        elif n.op_type == "MatMul":
            a, b = S[n.input[0]], S[n.input[1]]; add("MatMul activation x activation (attention)", int(np.prod(a[:-1])) * a[-1] * b[-1], 0)
    T = sum(v[0] for v in tot.values()); P = sum(v[1] for v in tot.values())
    rows = [{"part": k, "nodes": v[2], "macs": v[0], "share": v[0] / T, "params": v[1]} for k, v in sorted(tot.items(), key=lambda kv: -kv[1][0])]
    return {"file": path, "total_macs": T, "total_params": P, "parts": rows}


def show(r):
    print(f"{'part':46s} {'nodes':>5s} {'MMACs':>9s} {'share':>7s} {'M params':>9s}")
    for p in r["parts"]:
        print(f"{p['part']:46s} {p['nodes']:5d} {p['macs'] / 1e6:9.1f} {100 * p['share']:6.2f}% {p['params'] / 1e6:9.2f}")
    print(f"{'total':46s} {'':5s} {r['total_macs'] / 1e6:9.1f} {'':7s} {r['total_params'] / 1e6:9.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    jout = a[a.index("--json") + 1] if "--json" in a else None
    paths = [x for i, x in enumerate(a) if x != "--json" and (i == 0 or a[i - 1] != "--json")]
    res = {}
    for p in paths:
        print(p); res[p] = count(p); show(res[p])
    if jout:
        json.dump(res, open(jout, "w"), indent=1)
