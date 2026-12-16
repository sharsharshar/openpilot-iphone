"""Inventory of an ONNX graph for Neural Engine purposes: op counts and the attribute variants that matter.

Usage: python -I inventory.py <model.onnx> [more.onnx ...] [--json out.json]

Reads everything from the graph (no node names, no constants about the model). Per model it prints and records:
  ops            op histogram
  conv           by kind (dense kxk / 1x1 / depthwise / grouped) with kernel, stride, groups, count
  gelu           `approximate` attribute variants
  layernorm      axis, input shape (so the normalised size), count
  matmul, gemm   operand shapes, whether the second operand is a constant weight, count
  softmax        axis and shape
  indexing       Gather / GatherND / Where / Slice-with-step / Split / Expand / ReduceMax ...: what the constants are
  casts          Cast from -> to (dtypes from shape inference; float->float casts are listed separately)
  non_float      nodes that compute on tensors that are not float (excluding Cast, Shape-like constants); input / output dtypes
  rank_gt4       tensors of rank above 4, with shapes
  dims           largest single dimension, largest tensors by element count
"""
import json, sys
from collections import Counter, defaultdict
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

DT = {v: k for k, v in TensorProto.DataType.items()}


def attr(n, k, default=None):
    for a in n.attribute:
        if a.name == k:
            v = helper.get_attribute_value(a)
            return v.decode() if isinstance(v, bytes) else (list(v) if hasattr(v, "__len__") and not isinstance(v, str) else v)
    return default


def inventory(path):
    m = shape_inference.infer_shapes(onnx.load(path))
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shape, dtype = {}, {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        if v.type.HasField("tensor_type"):
            shape[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
            dtype[v.name] = DT[v.type.tensor_type.elem_type]
    for k, a in init.items():
        shape[k] = list(a.shape); dtype[k] = DT[onnx.helper.np_dtype_to_tensor_dtype(a.dtype)]
    R = {"file": path, "nodes": len(g.node), "inputs": {i.name: [shape[i.name], dtype[i.name]] for i in g.input},
         "outputs": {o.name: [shape[o.name], dtype[o.name]] for o in g.output}}
    R["ops"] = dict(Counter(n.op_type for n in g.node).most_common())

    conv = Counter()
    for n in g.node:
        if n.op_type != "Conv":
            continue
        w = init[n.input[1]].shape; grp = attr(n, "group", 1); cin = shape[n.input[0]][1]
        k = f"{w[2]}x{w[3]}"
        kind = "depthwise" if grp == cin and grp > 1 else ("grouped" if grp > 1 else ("1x1" if k == "1x1" else "dense"))
        conv[(kind, k, "stride " + "x".join(map(str, attr(n, "strides", [1, 1]))), f"in {cin} out {w[0]} groups {grp}" if kind == "grouped" else "")] += 1
    R["conv"] = [{"kind": k[0], "kernel": k[1], "stride": k[2], "note": k[3], "count": c} for k, c in sorted(conv.items(), key=lambda x: (-x[1], x[0]))]
    R["conv_by_kind"] = dict(Counter({k: sum(c for (kk, *_), c in conv.items() if kk == k) for k in {kk for (kk, *_) in conv}}))

    R["gelu"] = dict(Counter(attr(n, "approximate", "none") for n in g.node if n.op_type == "Gelu"))
    R["layernorm"] = [{"axis": a, "input_shape": s, "scale_shape": sc, "has_bias": hb, "count": c} for (a, s, sc, hb), c in sorted(
        Counter((attr(n, "axis", -1), tuple(shape[n.input[0]]), tuple(shape[n.input[1]]), len([x for x in n.input if x]) > 2) for n in g.node if n.op_type == "LayerNormalization").items(),
        key=lambda x: -x[1])]
    for e in R["layernorm"]:
        e["input_shape"] = list(e["input_shape"]); e["scale_shape"] = list(e["scale_shape"])

    mm = Counter(); gm = Counter()
    for n in g.node:
        if n.op_type == "MatMul":
            mm[(tuple(shape[n.input[0]]), tuple(shape[n.input[1]]), n.input[1] in init)] += 1
        elif n.op_type == "Gemm":
            gm[(tuple(shape[n.input[0]]), tuple(shape[n.input[1]]), n.input[1] in init, len([x for x in n.input if x]) > 2, attr(n, "transB", 0))] += 1
    R["matmul"] = [{"a": list(a), "b": list(b), "b_is_weight": w, "count": c} for (a, b, w), c in sorted(mm.items(), key=lambda x: -x[1])]
    R["gemm"] = [{"a": list(a), "b": list(b), "b_is_weight": w, "has_bias": bi, "transB": tb, "count": c} for (a, b, w, bi, tb), c in sorted(gm.items(), key=lambda x: -x[1])]
    R["softmax"] = [{"axis": a, "shape": list(s), "count": c} for (a, s), c in Counter((attr(n, "axis", -1), tuple(shape[n.input[0]])) for n in g.node if n.op_type == "Softmax").items()]

    idx = []
    for n in g.node:
        if n.op_type == "Gather":
            ix = init.get(n.input[1])
            idx.append({"op": "Gather", "axis": attr(n, "axis", 0), "data_shape": shape[n.input[0]], "indices": "constant " + (str(ix.tolist()) if ix is not None and ix.size <= 4 else f"{ix.size} values, min {ix.min()} max {ix.max()}") if ix is not None else "computed",
                        "negative": bool(ix is not None and (ix < 0).any())})
        elif n.op_type == "GatherND":
            ix = init.get(n.input[1]); idx.append({"op": "GatherND", "data_shape": shape[n.input[0]], "indices": f"constant {ix.shape} {ix.ravel().tolist()[:12]}" if ix is not None else "computed", "negative": bool(ix is not None and (ix < 0).any())})
        elif n.op_type == "Where":
            c = init.get(n.input[0]); idx.append({"op": "Where", "cond": f"constant {list(c.shape)} true {int(c.sum())} of {c.size}" if c is not None else "computed",
                                                  "fill": "constant" if n.input[1] in init else "computed", "shape": shape[n.output[0]]})
        elif n.op_type == "Slice" and len(n.input) > 4 and n.input[4] in init and int(init[n.input[4]].ravel()[0]) != 1:
            idx.append({"op": "Slice with step", "step": init[n.input[4]].tolist(), "data_shape": shape[n.input[0]]})
        elif n.op_type in ("Split", "Expand", "ReduceMax", "ReduceMean", "ReduceL2", "Concat", "Pad", "Clip", "Unsqueeze", "Squeeze"):
            extra = {}
            if n.op_type == "Concat":
                extra = {"axis": attr(n, "axis"), "inputs": len(n.input), "constant_operands": sum(x in init for x in n.input)}
            if n.op_type == "Split":
                extra = {"axis": attr(n, "axis"), "num_outputs": attr(n, "num_outputs", len(n.output)), "in_shape": shape[n.input[0]]}
            if n.op_type == "Expand":
                extra = {"to": init[n.input[1]].tolist() if n.input[1] in init else "computed", "in_shape": shape[n.input[0]]}
            if n.op_type in ("ReduceMax", "ReduceMean", "ReduceL2"):
                extra = {"axes": init[n.input[1]].tolist() if len(n.input) > 1 and n.input[1] in init else attr(n, "axes"), "in_shape": shape[n.input[0]]}
            idx.append({"op": n.op_type, **extra})
    agg = Counter(json.dumps(e, sort_keys=True) for e in idx)
    R["indexing"] = [{**json.loads(k), "count": c} for k, c in sorted(agg.items())]

    casts = Counter((dtype[n.input[0]], DT[attr(n, "to")]) for n in g.node if n.op_type == "Cast")
    R["casts"] = [{"from": a, "to": b, "count": c, "float_to_same": a == b} for (a, b), c in casts.items()]

    skip = {"Cast", "Shape", "Constant", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Concat", "Slice", "Gather", "GatherND", "Split", "Expand", "Identity"}
    nf = []
    for n in g.node:
        ts = [x for x in list(n.input) + list(n.output) if x and x in dtype and x not in init]
        bad = sorted({dtype[x] for x in ts if dtype[x] not in ("FLOAT", "FLOAT16")})
        if bad:
            nf.append((n.op_type, tuple(bad), n.op_type in skip))
    R["non_float"] = [{"op": o, "dtypes": list(d), "data_movement_only": mv, "count": c} for (o, d, mv), c in Counter(nf).items()]
    R["non_float_constants"] = dict(Counter(DT[onnx.helper.np_dtype_to_tensor_dtype(a.dtype)] for a in init.values()))
    R["where_mask_constants_bool"] = sum(1 for n in g.node if n.op_type == "Where" and n.input[0] in init and init[n.input[0]].dtype == bool)

    ranks = Counter(len(s) for k, s in shape.items() if k not in init)
    R["rank_hist"] = {str(k): v for k, v in sorted(ranks.items())}
    R["rank_gt4"] = [{"shape": list(s), "count": c} for s, c in Counter(tuple(s) for k, s in shape.items() if k not in init and len(s) > 4).most_common()]
    acts = {k: s for k, s in shape.items() if k not in init}
    R["max_dim"] = max(max(s) for s in acts.values() if s)
    R["largest_activations"] = [{"name": k, "shape": s, "elements": int(np.prod(s))} for k, s in sorted(acts.items(), key=lambda kv: -int(np.prod(kv[1])))[:5]]
    R["largest_weights"] = [{"shape": list(init[k].shape), "elements": int(init[k].size)} for k in sorted(init, key=lambda k: -init[k].size)[:4]]
    R["weight_elements"] = int(sum(a.size for a in init.values() if a.dtype.kind == "f"))
    return R


def show(R):
    print(f"== {R['file']}: {R['nodes']} nodes")
    print("  inputs ", R["inputs"]); print("  outputs", R["outputs"])
    print("  ops    ", R["ops"])
    print("  conv by kind", R["conv_by_kind"])
    for e in R["conv"]:
        print(f"    {e['count']:3d} x {e['kind']:9s} {e['kernel']:4s} {e['stride']} {e['note']}")
    print("  gelu approximate:", R["gelu"])
    for e in R["layernorm"]:
        print(f"  LayerNorm {e['count']:2d} x axis {e['axis']} input {e['input_shape']} scale {e['scale_shape']} bias {e['has_bias']}")
    for e in R["matmul"]:
        print(f"  MatMul {e['count']:2d} x {e['a']} @ {e['b']} {'(weight)' if e['b_is_weight'] else '(activation)'}")
    for e in R["gemm"]:
        print(f"  Gemm   {e['count']:2d} x {e['a']} x {e['b']} {'(weight)' if e['b_is_weight'] else ''} bias {e['has_bias']} transB {e['transB']}")
    for e in R["softmax"]:
        print(f"  Softmax {e['count']} x axis {e['axis']} shape {e['shape']}")
    for e in R["indexing"]:
        print("  ", e)
    print("  casts:", R["casts"])
    print("  non-float tensor compute:", R["non_float"], " initializer dtypes:", R["non_float_constants"])
    print("  rank histogram (activations):", R["rank_hist"], " rank>4:", R["rank_gt4"])
    print("  max dimension:", R["max_dim"], " largest activations:", [(e["shape"], e["elements"]) for e in R["largest_activations"]])
    print("  largest weights:", R["largest_weights"], " float weight elements:", R["weight_elements"])


if __name__ == "__main__":
    a = sys.argv[1:]
    jout = a[a.index("--json") + 1] if "--json" in a else None
    paths = [x for i, x in enumerate(a) if x != "--json" and (i == 0 or a[i - 1] != "--json")]
    out = {}
    for p in paths:
        out[p] = inventory(p); show(out[p])
    if jout:
        json.dump(out, open(jout, "w"), indent=1)
