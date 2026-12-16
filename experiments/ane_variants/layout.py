"""Read the interface and the state layout of a lean driving model from its graph, so that no script has to hard-code them.

`describe(model)` takes the lean float32 ModelProto (scripts/make_lean.py output) and returns a dict:

  qd, qf          rows of the state queues (state_desire_q [qd,1,8], state_feat_q [qf,1,512])
  desire_dim      8,  feat_dim 512
  out_len         length of `outputs`
  stride          step of the Slice that reads the feature queue (4)
  n_tokens        tokens the temporal transformer sees (the GatherND picks this many rows of the strided queue plus the new one)
  hist_rows       n_tokens - 1: rows of the feature queue the model reads
  hist_start      first queue row it reads: qf - stride * hist_rows ; rows hist_start, hist_start+stride, ... qf-stride
  group           desire queue rows that are max-reduced into one (the ReduceMax input is [qd/group, group, 1, 8])
  desire_groups   qd / group
  window          rows (of the max-reduced desire queue) each token sees; token t sees rows t .. t+window-1
  feat_slice      [start, end) of `outputs` that is the pooled feature row fed back into the feature queue
  feat_piece      index of that piece in the final Concat of `outputs`, and how the final Concat is laid out: [(width), ...]

Every value is derived from node attributes, constants and shapes. Nothing uses node names except the interface names
(state_desire_q, state_feat_q, outputs), and the function asserts what it relies on.
"""
import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


def describe(model):
    m = shape_inference.infer_shapes(model)
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shp = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input) + list(g.output)}
    prod = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    attr = lambda n, k, d=None: next((onnx.helper.get_attribute_value(a) for a in n.attribute if a.name == k), d)
    L = {}
    qd, _, dd = shp["state_desire_q"]; qf, _, fd = shp["state_feat_q"]
    L.update(qd=qd, qf=qf, desire_dim=dd, feat_dim=fd, out_len=shp["outputs"][1])
    # feature queue: the Slice with a step > 1 reading state_feat_q
    sl = [n for n in users["state_feat_q"] if n.op_type == "Slice" and len(n.input) > 4 and int(init[n.input[4]][0]) > 1]
    assert len(sl) == 1
    stride = int(init[sl[0].input[4]][0]); assert init[sl[0].input[1]].tolist() == [0] and qf % stride == 0
    L["stride"] = stride
    gn = [n for n in g.node if n.op_type == "GatherND"]
    assert len(gn) == 1
    ix = init[gn[0].input[1]][:, 0]; n_tok = len(ix)
    assert ix.tolist() == list(range(-n_tok, 0)), "the token rows are not the last n rows"
    L["n_tokens"], L["hist_rows"] = n_tok, n_tok - 1
    L["hist_start"] = qf - stride * (n_tok - 1)
    # desire queue: ReduceMax over groups of rows
    rm = [n for n in g.node if n.op_type == "ReduceMax"]
    assert len(rm) == 1
    G, grp, one, _ = shp[rm[0].input[0]]
    assert G * grp == qd and one == 1
    L["group"], L["desire_groups"] = grp, G
    ga = [n for n in g.node if n.op_type == "Gather" and n.input[1] in init and init[n.input[1]].ndim == 1 and init[n.input[1]].size > 1]
    assert len(ga) == 1
    wi = init[ga[0].input[1]]; assert len(wi) % n_tok == 0
    K = len(wi) // n_tok
    assert wi.reshape(n_tok, K).tolist() == [list(range(t, t + K)) for t in range(n_tok)], "desire windows are not sliding windows"
    L["window"] = K; assert G == n_tok + K - 1
    # pooled feature row inside `outputs`: the Slice that feeds next_state_feat_q
    cat = prod["next_state_feat_q"]; assert cat.op_type == "Concat"
    row = prod[cat.input[1]]
    while row.op_type != "Slice":
        row = prod[row.input[0]]
    assert row.input[0] == "outputs", row.name
    s, e = int(init[row.input[1]][0]), int(init[row.input[2]][0])
    assert e - s == fd
    L["feat_slice"] = [s, e]
    # layout of the final Concat that builds outputs (widths of the pieces), to say which piece is the feature row
    p = prod["outputs"]
    while p.op_type != "Concat":
        p = prod[p.input[0]]
    widths = [(shp[x][1] if x not in init else init[x].shape[-1]) for x in p.input]
    assert sum(widths) == L["out_len"]
    offs = np.cumsum([0] + widths)
    L["concat_widths"] = widths
    L["feat_piece"] = [k for k in range(len(widths)) if offs[k] == s and offs[k + 1] == e][0]
    return L


if __name__ == "__main__":
    import json, sys
    print(json.dumps(describe(onnx.load(sys.argv[1])), indent=1))
