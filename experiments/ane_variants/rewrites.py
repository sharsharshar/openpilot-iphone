"""Graph rewrites of the lean openpilot 1.0 small driving model (models/driving_supercombo_lean_fp32.onnx).

(The rewrites for the openpilot v0.11.2 model, which hard-coded that graph's node names, are in this repository's history, commit 5856dc7.)

Every function takes and returns a `GB` (see gb.py) and changes the graph without changing what it computes
(bit-identical, or float32-rounding-level where a sum is re-ordered or a constant is folded; each docstring says which).
Nothing here quantises, approximates GELU, or changes a weight's value other than by an exact constant fold.

How the graph is found: shapes, queue lengths, the number of tokens, the desire windows and the position of the feature row
in `outputs` come from `layout.describe`, from node attributes and from constants. Tensor names are used only for the model
interface (img_stack, state_*, outputs, next_state_*, desire, ...). Everything else is found by walking the graph from a node
kind (the Softmax nodes, the GatherND, the Concat that builds `outputs`, ...). Each function asserts the structure it expects,
so a different model fails loudly instead of being rewritten wrongly.

Rewrites that exist because the openpilot 1.0 graph has things the 0.11.2 graph did not are marked NEW in their docstrings.
"""
import copy
import numpy as np
from onnx import TensorProto, helper

from gb import GB, tensor_info
import layout as LAYOUT

NEG_BIG = np.float32(-60000.0)   # stands in for -inf in the causal mask (see rw_A)
F32 = np.float32


# ----------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------
def _scalar_idx(gb, n):
    """The constant scalar index of a Gather, or None."""
    a = gb.init.get(n.input[1])
    return int(a) if a is not None and a.ndim == 0 else None


def hidden_info(gb):
    """The pooled feature of the vision model, as the lean graph passes it on. Returns (cf4, tok3, tok4): the [1,C,1,1] tensor
    (output of the global ReduceMean), the [1,1,C] tensor and the [1,1,1,C] tensor built from it. Found as the Unsqueeze whose input is
    a Reshape of a Transpose(0,2,3,1) of a [1,C,1,1] tensor (unique in the graph)."""
    lay = gb.lay
    sh = gb.shapes(); found = []
    for un in gb.find(op="Unsqueeze"):
        rs = gb.producer(un.input[0])
        if rs is None or rs.op_type != "Reshape":
            continue
        tr = gb.producer(rs.input[0])
        if tr is not None and tr.op_type == "Transpose" and gb.attr(tr, "perm") == [0, 2, 3, 1] and sh[tr.input[0]] == [1, lay["feat_dim"], 1, 1]:
            found.append((tr.input[0], un.input[0], un.output[0]))
    assert len(found) == 1, found
    return found[0]


def token_tensor(gb):
    """The tensor holding the 9 feature tokens [1,T,1,C] and the Transpose that produces it (the first LayerNormalization on a
    rank-4 token tensor reads it). Works before and after rw_A (GatherND or Slice in the chain)."""
    sh = gb.shapes()
    for ln in gb.find(op="LayerNormalization"):
        s = sh[ln.input[0]]
        if len(s) == 4 and s[2] == 1 and s[1] > 1:
            return ln.input[0], gb.producer(ln.input[0])
    raise AssertionError("no token tensor")


# ----------------------------------------------------------------------------------------------------------------
# A. exact replacements for the nodes the ANEForge importer cannot take
# ----------------------------------------------------------------------------------------------------------------
def rw_A(gb, parts=("gathernd", "where", "gather_neg", "pad")):
    """Replacements for what the ANEForge importer rejects. `parts` selects which (each is separately verified as a variant):

    gathernd   GatherND with constant indices -9..-1 on 33 rows -> Slice[24:33]: pure data movement, bit-identical.
    where      Where(causal mask, -inf, x) (5 nodes) -> Add(x, bias), bias -60000 where masked, 0 elsewhere. x + 0 == x exactly;
               exp(-60000 - rowmax) is exactly 0 in float32 and float16, so the softmax is bit-identical as long as no row is
               fully masked (asserted). -60000 instead of -inf so float16 hardware never sees an infinity.
    pad        Concat with a constant all-zero [1,2] operand (the `pad` at the end of `outputs`) -> the zeros come from a new tiny
               Gemm (weight 0, bias 0, 2x512) on the pooled feature, which outputs 0*x+0 = 0 for finite x. In the 0.11.2 graph the
               operand before the zeros was a Gemm that could simply get two more rows; here it is a Reshape, so this is an
               ADAPTED version of the old rewrite, with one extra 1024-weight node.
    gather_neg NEW. Gather with a constant negative scalar index (-1; 4 nodes: the [1,1,2] traffic / action vectors and the last
               token of the two transformers) -> the same Gather with the non-negative index (size - 1). ANEForge's Gather handler does
               not normalise negative indices ("index -1 out of range"). Bit-identical (the same element).
    """
    if "gathernd" in parts:
        for n in gb.find(op="GatherND"):
            idx = gb.init[n.input[1]]
            assert idx.ndim == 2 and idx.shape[1] == 1 and gb.attr(n, "batch_dims", 0) == 0
            shp = gb.shapes()[n.input[0]]
            ix = [int(v) % shp[0] for v in idx[:, 0]]
            assert ix == list(range(ix[0], ix[0] + len(ix)))
            gb.remove(n)
            gb.add("Slice", [n.input[0], gb.ints([ix[0]]), gb.ints([ix[-1] + 1]), gb.ints([0])], out=n.output[0], hint="gathernd_as_slice")
            gb.log.append(f"GatherND {n.name} -> Slice[{ix[0]}:{ix[-1] + 1}]")
    if "where" in parts:
        for n in gb.find(op="Where"):
            cond, val = gb.init[n.input[0]].astype(bool), gb.init[n.input[1]]
            assert n.input[2] not in gb.init and np.all(np.isneginf(val))
            assert not cond.all(axis=-1).any(), "a fully masked row would not be exact"
            bias = np.where(cond, NEG_BIG, np.float32(0)).astype(np.float32)
            gb.remove(n)
            gb.add("Add", [n.input[2], gb.const(bias, "maskbias")], out=n.output[0], hint="where_as_add")
            gb.log.append(f"Where {n.name} -> Add(const bias {{0,-60000}})")
    if "gather_neg" in parts:
        for n in gb.find(op="Gather"):
            k = _scalar_idx(gb, n)
            if k is not None and k < 0:
                size = gb.shapes()[n.input[0]][gb.attr(n, "axis", 0) % len(gb.shapes()[n.input[0]])]
                n.input[1] = gb.const(np.array(size + k, np.int64), "gather_idx")
                gb.log.append(f"Gather {n.name}: index {k} -> {size + k} (size {size})")
    if "pad" in parts:
        for n in gb.find(op="Concat"):
            consts = [x for x in n.input if x in gb.init]
            if not consts:
                continue
            assert len(consts) == 1 and not gb.init[consts[0]].any() and gb.init[consts[0]].ndim == 2 and gb.init[consts[0]].shape[0] == 1
            width = gb.init[consts[0]].shape[1]
            pos = list(n.input).index(consts[0])
            src = n.input[pos - 1]
            ssh = gb.shapes()[src]
            assert len(ssh) == 2 and ssh[0] == 1
            w = np.zeros((width, ssh[1]), np.float32); b = np.zeros(width, np.float32)
            z = gb.add("Gemm", [src, gb.const(w, "zero_w"), gb.const(b, "zero_b")], hint="zero_pad", transB=1, alpha=1.0, beta=1.0, transA=0)
            n.input[pos] = z
            gb.invalidate_shapes()
            gb.log.append(f"Concat {n.name}: zero operand {width} made by a zero-weight Gemm on {src}")
    return gb


# ----------------------------------------------------------------------------------------------------------------
# B. fold (x - 127.5) / 63.75 into the first convolution
# ----------------------------------------------------------------------------------------------------------------
def rw_B(gb):
    """Cast -> Sub(127.5) -> Div(63.75) -> Conv(3x3, stride 2, pad 1) becomes Pad(127.5) -> Conv(pad 0) on the raw values.

    Folding the scale and offset into the weights is exact in real arithmetic, except at the image border: the original
    zero-pads the NORMALISED image, i.e. pads with raw value 127.5, whereas a plain conv with zero padding on the raw image
    would pad with raw 0 (= -2.0 normalised). So the padding is made explicit: Pad(constant 127.5) on the raw input, then the
    conv with pads 0. Weights: w' = w / 63.75, bias: b' = b - sum(w * 127.5 / 63.75) over the 24 channels and 3x3 taps.
    The fold is computed in float64 and rounded to float32 once. Not bit-identical to the original (w / 63.75 is a new
    rounding, and the products are summed in a different order) but equal to float32 rounding level.
    The float->float Cast at the input disappears too. The mean and std are per-channel constants in the 1.0 graph
    (shape [1,24,1,1]); they are asserted to be the same for all channels, as the scalar Pad value needs.
    """
    sub = gb.one(op="Sub")
    div = gb.one(op="Div")
    assert gb.consumers(sub.output[0])[0] is div
    cast = gb.producer(sub.input[0])
    assert cast.op_type == "Cast" and gb.attr(cast, "to") == TensorProto.FLOAT and cast.input[0] == "img_stack"
    mean, std = gb.init[sub.input[1]], gb.init[div.input[1]]
    assert np.all(mean == mean.ravel()[0]) and np.all(std == std.ravel()[0]), "per-channel statistics differ"
    m, s = float(mean.ravel()[0]), float(std.ravel()[0])
    (conv,) = gb.consumers(div.output[0])
    assert conv.op_type == "Conv" and gb.attr(conv, "pads") == [1, 1, 1, 1] and gb.attr(conv, "group") == 1
    w, b = gb.init[conv.input[1]].astype(np.float64), gb.init[conv.input[2]].astype(np.float64)
    w2 = (w / s).astype(np.float32)
    b2 = (b - (w * (m / s)).sum(axis=(1, 2, 3))).astype(np.float32)
    gb.init[conv.input[1] + "/folded"], gb.init[conv.input[2] + "/folded"] = w2, b2
    conv.input[1], conv.input[2] = conv.input[1] + "/folded", conv.input[2] + "/folded"
    pads = gb.ints([0, 0, 1, 1, 0, 0, 1, 1])
    padded = gb.add("Pad", ["img_stack", pads, gb.const(np.float32(m), "padval")], hint="pad_raw_127_5", mode="constant")
    conv.input[0] = padded
    for a in conv.attribute:
        if a.name == "pads":
            del a.ints[:]
            a.ints.extend([0, 0, 0, 0])
    for n in (cast, sub, div):
        gb.remove(n)
    gb.log.append(f"normalisation folded into stem conv {conv.name}; Pad value {m}")
    return gb


# ----------------------------------------------------------------------------------------------------------------
# D. the queues are kept by the app
# ----------------------------------------------------------------------------------------------------------------
def rw_D(gb, cf):
    """The model no longer shifts the queues. The app passes only what the model reads and the model returns only `outputs`.

    Feature queue state_feat_q [qf,1,512]: the model reads every 4th row (a stride-4 slice), keeps the last 8 of those
    (rows qf-32, qf-28, ..., qf-4), appends the new feature vector (the 512 values that are also outputs[:, feat_slice]) and uses these 9
    tokens. It writes next = concat(q[1:], new). New input `feat_hist` = those 8 rows ([1,8,512], or [1,512,1,8] channel-first when
    cf); the app keeps the full ring and takes the new row from `outputs`. next_state_feat_q is no longer an output.

    Desire queue state_desire_q [qd,1,8]: next = concat(q[1:], desire); the model reduces next.view(33,4,1,8) with max over each group of 4
    (all 33 groups are used: 9 tokens each see a window of 25 groups). New input `desire_q` = that already-shifted queue shaped
    [1,33,4,8] (same bytes as the app's [132,1,8] ring after it appended `desire`), or [1,8,4,33] when cf (channel = desire feature,
    height = group member, width = group; the app writes a transposed copy of 1056 floats); the model does one ReduceMax over the group
    member axis. `desire` is no longer an input, next_state_desire_q no longer an output.
    Bit-identical (data selection and max only). With cf, rw_C turns the desire windows into a Gather on the width axis (+ 3 layout ops) or,
    with window=True (NEW), into a 1x25 convolution.
    """
    lay = gb.lay
    assert any(i.name == "state_feat_q" for i in gb.inputs)
    G, grp, dd = lay["desire_groups"], lay["group"], lay["desire_dim"]
    nh, fd = lay["hist_rows"], lay["feat_dim"]
    cf4, tok3, tok4 = hidden_info(gb)
    tokens, tr_out = token_tensor(gb)
    # ---- desire queue
    rm = gb.one(op="ReduceMax")
    tr_d = gb.consumers(rm.output[0])[0]; assert tr_d.op_type == "Transpose"
    dtensor = tr_d.output[0]                                 # [1,G,8]
    gb.remove(tr_d)
    gb.seeds = getattr(gb, "seeds", {})
    if cf:
        dm = gb.add("ReduceMax", ["desire_q", gb.ints([2])], hint="desire_max", keepdims=1)       # [1,8,1,G]
        gb.seeds[dtensor] = (dm, "T3", (dd, G))
        dq = ("desire_q", [1, dd, grp, G])
        # the original path from `dtensor` stays valid for non-channel-first users: Transpose of the [1,8,1,G] result
        t0 = gb.add("Reshape", [dm, gb.ints([1, dd, G])], hint="desire_3d")
        gb.add("Transpose", [t0], out=dtensor, hint="desire_tok_major", perm=[0, 2, 1])
    else:
        dq = ("desire_q", [1, G, grp, dd])
        gb.add("ReduceMax", ["desire_q", gb.ints([2])], out=dtensor, hint="desire_max", keepdims=0)
    # ---- feature queue -> tokens
    assert tr_out.op_type == "Transpose" and gb.attr(tr_out, "perm") == [1, 0, 2, 3]
    gb.remove(tr_out)
    if cf:
        hist = "feat_hist"
        tok = gb.add("Concat", [hist, cf4], hint="tok4_concat", axis=3)                              # [1,512,1,9]
        gb.seeds[tokens] = (tok, "T4", (fd, nh + 1))
        t0 = gb.add("Reshape", [tok, gb.ints([1, fd, nh + 1])], hint="tok_3d")
        t1 = gb.add("Transpose", [t0], hint="tok_major", perm=[0, 2, 1])
        gb.add("Reshape", [t1, gb.ints([1, nh + 1, 1, fd])], out=tokens, hint="tok_4d")
        hist_info = ("feat_hist", [1, fd, 1, nh])
    else:
        r = gb.add("Reshape", ["feat_hist", gb.ints([1, nh, 1, fd])], hint="hist4")
        gb.add("Concat", [r, tok4], out=tokens, hint="tok_concat", axis=1)
        hist_info = ("feat_hist", [1, nh, fd])
    ins = {i.name: i for i in gb.inputs}
    gb.inputs = [ins["img_stack"], tensor_info(*dq), ins["traffic_convention"], ins["action_t"], tensor_info(*hist_info)]
    gb.outputs = [o for o in gb.outputs if o.name == "outputs"]
    gb.invalidate_shapes()
    gb.log.append(f"queues moved to the app (cf={cf}): inputs {[i.name for i in gb.inputs]}, outputs ['outputs']")
    return gb


# ----------------------------------------------------------------------------------------------------------------
# E. other exact simplifications
# ----------------------------------------------------------------------------------------------------------------
def rw_E_simple(gb, folds=False, new_identities=False, old_kinds=True):
    """Remove no-op nodes and small redundancies. Bit-identical except the folds (rounding level, only with folds=True).

    old_kinds (the same kinds of simplification as in the 0.11.2 study):
      E1  Cast(float32 -> float32): 6 nodes, removed.
      E5  (only with folds=True) layer_scale: Conv -> Mul(gamma per channel): gamma folded into that conv's weights and bias
          (12 Mul nodes). Not bit-identical (w*gamma is a new rounding), and the folded weights are NOT float16 numbers any more
          (see fp16_exactness.py): in a float16 package this moves the rounding point.
      E7  (only with folds=True) Mul(Gemm output, per-feature constant): folded into the Gemm rows (4 nodes). Same caveat as E5.
      E8  the next-state feature row is sliced out of `outputs` again; use the tensor `outputs` was built from (the Concat piece at
          [feat_slice) is checked to be a Reshape of the pooled feature). Slice and Unsqueeze go. Bit-identical.
    new_identities (NEW, things in the 1.0 graph that are exact no-ops):
      N1  Unsqueeze(x) -> Expand(to all ones) -> Reshape back to x's shape (2 chains of 3 nodes: the "repeat_interleave" of the desire embedding)
      N2  Unsqueeze(axis 1) -> Gather(index -1 on that size-1 axis) on the traffic-convention and action_t vectors (2 chains of 2 nodes)
      N3  ReduceMean over an axis of size 1 (the "mean over tokens" of the single pooled feature; 1 node): replaced by the Reshape
          of the same input that already exists, or by a Reshape.
    """
    if old_kinds:
        for n in list(gb.find(op="Cast")):
            assert gb.attr(n, "to") == TensorProto.FLOAT
            gb.bypass(n)
    folded = 0
    for n in (list(gb.find(op="Mul")) if folds else []):
        if n.input[1] in gb.init and gb.init[n.input[1]].ndim == 3 and gb.init[n.input[1]].shape[1:] == (1, 1):
            conv = gb.producer(n.input[0])
            if conv is None or conv.op_type != "Conv" or len(gb.consumers(conv.output[0])) != 1:
                continue
            g = gb.init[n.input[1]].reshape(-1).astype(np.float64)
            w, b = gb.init[conv.input[1]].astype(np.float64), gb.init[conv.input[2]].astype(np.float64)
            gb.init[conv.input[1] + "/ls"] = (w * g[:, None, None, None]).astype(np.float32)
            gb.init[conv.input[2] + "/ls"] = (b * g).astype(np.float32)
            conv.input[1], conv.input[2] = conv.input[1] + "/ls", conv.input[2] + "/ls"
            gb.replace_uses(n.output[0], conv.output[0])
            gb.remove(n)
            folded += 1
    folded7 = 0
    for n in (list(gb.find(op="Mul")) if folds else []):
        if n.input[1] in gb.init and gb.init[n.input[1]].ndim == 1:
            gm = gb.producer(n.input[0])
            if gm is None or gm.op_type != "Gemm" or len(gb.consumers(gm.output[0])) != 1 or len(gm.input) < 3:
                continue
            sc = gb.init[n.input[1]].astype(np.float64)
            w, b = gb.init[gm.input[1]].astype(np.float64), gb.init[gm.input[2]].astype(np.float64)
            assert w.shape[0] == sc.shape[0]
            gb.init[gm.input[1] + "/sc"] = (w * sc[:, None]).astype(np.float32)
            gb.init[gm.input[2] + "/sc"] = (b * sc).astype(np.float32)
            gm.input[1], gm.input[2] = gm.input[1] + "/sc", gm.input[2] + "/sc"
            gb.replace_uses(n.output[0], gm.output[0])
            gb.remove(n)
            folded7 += 1
    if folds:
        assert folded > 0 and folded7 > 0
    if new_identities:
        # N1: Unsqueeze -> Expand(no-op) -> Reshape back
        n1 = 0
        for rs in list(gb.find(op="Reshape")):
            ex = gb.producer(rs.input[0])
            if ex is None or ex.op_type != "Expand" or not np.all(gb.init.get(ex.input[1], np.array([0])) == 1):
                continue
            un = gb.producer(ex.input[0])
            if un is None or un.op_type != "Unsqueeze" or len(gb.consumers(ex.output[0])) != 1 or len(gb.consumers(un.output[0])) != 1:
                continue
            sh = gb.shapes()
            assert sh[un.input[0]] == sh[rs.output[0]] and sh[ex.output[0]] == sh[un.output[0]], "not a no-op chain"
            gb.replace_uses(rs.output[0], un.input[0])
            for x in (rs, ex, un):
                gb.remove(x)
            n1 += 1
        # N2: Unsqueeze(axis a) -> Gather(scalar index on axis a), size 1
        n2 = 0
        for ga in list(gb.find(op="Gather")):
            k = _scalar_idx(gb, ga)
            un = gb.producer(ga.input[0])
            if k is None or un is None or un.op_type != "Unsqueeze" or len(gb.consumers(un.output[0])) != 1:
                continue
            ax = gb.attr(ga, "axis", 0)
            axes = [int(v) for v in gb.init[un.input[1]].tolist()]
            if axes != [ax] or gb.shapes()[ga.input[0]][ax] != 1 or k not in (0, -1):
                continue
            gb.replace_uses(ga.output[0], un.input[0]); gb.remove(ga); gb.remove(un)
            n2 += 1
        # N3: ReduceMean over a size-1 axis
        n3 = 0
        for rm in list(gb.find(op="ReduceMean")):
            sh = gb.shapes()
            axes = [int(v) for v in gb.init[rm.input[1]].tolist()] if len(rm.input) > 1 and rm.input[1] in gb.init else None
            if axes is None or not all(sh[rm.input[0]][a] == 1 for a in axes) or gb.attr(rm, "keepdims", 1) != 0:
                continue
            twin = [r for r in gb.find(op="Reshape") if r.input[0] == rm.input[0] and sh[r.output[0]] == sh[rm.output[0]]]
            if twin:
                gb.replace_uses(rm.output[0], twin[0].output[0]); gb.remove(rm)
            else:
                gb.add("Reshape", [rm.input[0], gb.ints(sh[rm.output[0]])], out=rm.output[0], hint="mean_of_one")
                gb.remove(rm)
            n3 += 1
        gb.log.append(f"N1 Expand chains removed: {n1}; N2 Unsqueeze+Gather(-1) chains removed: {n2}; N3 ReduceMean over size-1 axis removed: {n3}")
        gb.invalidate_shapes()
    # E8
    if old_kinds and any(o.name == "next_state_feat_q" for o in gb.outputs):
        cat = gb.one(out="next_state_feat_q")
        un = gb.producer(cat.input[1]); assert un.op_type == "Unsqueeze"
        sl = gb.producer(un.input[0]); assert sl.op_type == "Slice" and sl.input[0] == "outputs"
        s, e = int(gb.init[sl.input[1]][0]), int(gb.init[sl.input[2]][0])
        # the piece of the Concat that builds `outputs` at [s, e)
        p = gb.producer("outputs")
        while p.op_type != "Concat":
            p = gb.producer(p.input[0])
        sh = gb.shapes(); off = 0; piece = None
        for x in p.input:
            w = sh[x][1] if x not in gb.init else gb.init[x].shape[-1]
            if off == s and off + w == e:
                piece = x
            off += w
        assert piece is not None
        pr = gb.producer(piece); assert pr.op_type == "Reshape" and sh[pr.input[0]] == [1, 1, e - s]
        gb.replace_uses(cat.input[1], pr.input[0])
        gb.remove(un); gb.remove(sl)
        gb.log.append("E8: next-state feature row taken from the pooled feature directly (Slice of outputs + Unsqueeze removed)")
        gb.invalidate_shapes()
    gb.log.append(f"E simple: casts removed={old_kinds}, folds={folds} (layer scale {folded}, output scale {folded7}), new identities={new_identities}")
    return gb


def rw_tokens_shortcut(gb, cf):
    """(no D) The 9 tokens are the 8 rows qf-32, qf-28, ..., qf-4 of state_feat_q plus the new pooled feature.
    The original reads the stride-4 slice of all rows (32 rows), transposes, reshapes, casts, concatenates with the new row (33 rows),
    transposes, GatherND-selects the last 9 and transposes again; this takes Slice(start qf-32, step 4) of the queue directly.
    Bit-identical (data movement only). cf: the result is also made channel-first [1,512,1,9] (tokens along the last axis) for rw_C."""
    lay = gb.lay
    assert any(i.name == "state_feat_q" for i in gb.inputs)
    nh, fd, st, qf = lay["hist_rows"], lay["feat_dim"], lay["stride"], lay["qf"]
    cf4, tok3, tok4 = hidden_info(gb)
    tokens, tr_out = token_tensor(gb)
    assert tr_out.op_type == "Transpose" and gb.attr(tr_out, "perm") == [1, 0, 2, 3]
    gb.remove(tr_out)
    sl = gb.add("Slice", ["state_feat_q", gb.ints([lay["hist_start"]]), gb.ints([qf]), gb.ints([0]), gb.ints([st])], hint="feat_rows")   # [8,1,512]
    gb.seeds = getattr(gb, "seeds", {})
    if cf:
        r = gb.add("Reshape", [sl, gb.ints([nh, fd, 1, 1])], hint="feat_r4")
        t = gb.add("Transpose", [r], hint="feat_t4", perm=[3, 1, 2, 0])                                                   # [1,512,1,8]
        tok = gb.add("Concat", [t, cf4], hint="tok4_concat", axis=3)
        gb.seeds[tokens] = (tok, "T4", (fd, nh + 1))
        t0 = gb.add("Reshape", [tok, gb.ints([1, fd, nh + 1])], hint="tok_3d")
        t1 = gb.add("Transpose", [t0], hint="tok_major", perm=[0, 2, 1])
        gb.add("Reshape", [t1, gb.ints([1, nh + 1, 1, fd])], out=tokens, hint="tok_4d")
    else:
        r = gb.add("Reshape", [sl, gb.ints([1, nh, 1, fd])], hint="feat_r")
        gb.add("Concat", [r, tok4], out=tokens, hint="tok_concat", axis=1)
    gb.invalidate_shapes()
    gb.log.append(f"token path: GatherND chain replaced by Slice(start {lay['hist_start']}, step {st}) + Reshape + Concat (cf={cf})")
    return gb


# ----------------------------------------------------------------------------------------------------------------
# attention blocks: recognise, and re-emit
# ----------------------------------------------------------------------------------------------------------------
class Unit:
    pass


def match_attention(gb, sm):
    """Recognise one attention block by walking from its Softmax:
        x_in -> MatMul(Wqkv) -> Add(bqkv) -> Reshape [1,T,3,H,D] -> Transpose(2,0,3,1,4) -> Split(3) -> Squeeze x3
        q, k -> LayerNormalization over D (QK-norm);  scores = q @ k^T * scale; masked (Where or Add bias); Softmax; @ v
        -> Transpose(0,2,1,3) -> Reshape [1,T,E] -> MatMul(Wproj) -> Add(bproj) = proj_out
    Returns a Unit with the weights and the list of nodes it consists of."""
    I = gb.init
    u = Unit(); u.softmax = sm; nodes = [sm]
    P = gb.producer
    pre = P(sm.input[0]); nodes.append(pre)
    if pre.op_type == "Where":
        cond = I[pre.input[0]].astype(bool); assert np.all(np.isneginf(I[pre.input[1]])) and pre.input[2] not in I
        u.mask = cond.reshape(cond.shape[-2:]); sc_t = pre.input[2]
    else:
        assert pre.op_type == "Add"
        c = [x for x in pre.input if x in I]; assert len(c) == 1
        b = I[c[0]]; u.mask = b.reshape(b.shape[-2:]) <= -1e4; sc_t = [x for x in pre.input if x not in I][0]
    mul = P(sc_t); nodes.append(mul)
    assert mul.op_type == "Mul" and mul.input[1] in I and I[mul.input[1]].size == 1
    u.scale = float(I[mul.input[1]])
    mm = P(mul.input[0]); nodes.append(mm)
    assert mm.op_type == "MatMul"
    lnq, kt = P(mm.input[0]), P(mm.input[1]); nodes += [lnq, kt]
    assert lnq.op_type == "LayerNormalization" and kt.op_type == "Transpose" and gb.attr(kt, "perm") == [0, 1, 3, 2]
    lnk = P(kt.input[0]); nodes.append(lnk); assert lnk.op_type == "LayerNormalization"
    sq = [P(lnq.input[0]), P(lnk.input[0])]
    ctx = [n for n in gb.consumers(sm.output[0])]; assert len(ctx) == 1 and ctx[0].op_type == "MatMul"; ctx = ctx[0]; nodes.append(ctx)
    sqv = P(ctx.input[1]); sq.append(sqv); nodes += sq
    assert all(s.op_type == "Squeeze" for s in sq)
    split = P(sq[0].input[0]); nodes.append(split)
    assert split.op_type == "Split" and [s.input[0] for s in sq] == list(split.output) and gb.attr(split, "axis") == 0
    tr5 = P(split.input[0]); rs5 = P(tr5.input[0]); add = P(rs5.input[0]); mq = P(add.input[0] if add.input[0] not in I else add.input[1])
    nodes += [tr5, rs5, add, mq]
    assert tr5.op_type == "Transpose" and gb.attr(tr5, "perm") == [2, 0, 3, 1, 4] and rs5.op_type == "Reshape" and add.op_type == "Add" and mq.op_type == "MatMul"
    bq = [x for x in add.input if x in I][0]
    u.x_in = mq.input[0]; u.Wqkv = I[mq.input[1]]; u.bqkv = I[bq]
    t5 = gb.shapes()[rs5.output[0]]; assert len(t5) == 5 and t5[2] == 3
    u.T, u.H, u.D = t5[1], t5[3], t5[4]; u.E = u.H * u.D
    assert u.Wqkv.shape == (u.E, 3 * u.E)
    u.qln = (I[lnq.input[1]], I[lnq.input[2]], gb.attr(lnq, "epsilon")); u.kln = (I[lnk.input[1]], I[lnk.input[2]], gb.attr(lnk, "epsilon"))
    assert gb.attr(lnq, "axis") == -1 and gb.attr(lnk, "axis") == -1
    (tr,) = gb.consumers(ctx.output[0]); (rs,) = gb.consumers(tr.output[0]); (pj,) = gb.consumers(rs.output[0]); (pb,) = gb.consumers(pj.output[0])
    nodes += [tr, rs, pj, pb]
    assert tr.op_type == "Transpose" and gb.attr(tr, "perm") == [0, 2, 1, 3] and rs.op_type == "Reshape" and pj.op_type == "MatMul" and pb.op_type == "Add"
    u.Wproj = I[pj.input[1]]; u.bproj = I[[x for x in pb.input if x in I][0]]
    u.proj_out = pb.output[0]; u.last_node = pb
    u.nodes = nodes
    # nothing inside may be used from outside, except x_in (input) and proj_out
    ids = {id(n) for n in nodes}
    for n in nodes:
        for o in n.output:
            if o == u.proj_out:
                continue
            assert all(id(c) in ids for c in gb.consumers(o)), (n.name, o)
    assert u.mask.shape == (u.T, u.T) and u.mask.sum() == u.T * (u.T - 1) // 2 and not u.mask.diagonal().any()
    return u


def find_units(gb):
    units = [match_attention(gb, sm) for sm in gb.find(op="Softmax")]
    # order them by topological position
    pos = {id(n): k for k, n in enumerate(gb.nodes)}
    return sorted(units, key=lambda u: pos[id(u.last_node)])


TOKWISE = {"LayerNormalization", "MatMul", "Add", "Gelu", "Sigmoid", "Mul", "Cast", "Relu"}


def last_cone(gb, units):
    """Tensors that only matter for the LAST token. The transformers' outputs are read through a Gather of the last token
    ([1,T,E] -> [1,E]). Walking back from there: an operation whose results are used only by this cone computes values for tokens
    nobody reads. Returns (L, selects): L = set of tensor names (token tensors [1,T,E] or [1,T,1,E]) that can be computed for the
    last token only; selects = the Gather nodes. The attention block's proj_out is in L when its consumers are in L."""
    sh = gb.shapes(); I = gb.init
    atoms = {u.proj_out for u in units}
    sels = []
    for n in gb.find(op="Gather"):
        k = _scalar_idx(gb, n)
        s = sh[n.input[0]]
        if k is not None and len(s) == 3 and gb.attr(n, "axis", 0) == 1 and s[1] > 1 and k in (-1, s[1] - 1):
            sels.append(n)
    L = set(n.input[0] for n in sels)
    tok = lambda t: t not in I and len(sh[t]) in (3, 4) and sh[t][1] > 1
    changed = True
    while changed:
        changed = False
        for t in list(L):
            if t in atoms:
                continue
            p = gb.producer(t)
            if p is None or p.op_type not in TOKWISE:
                continue
            if p.op_type == "MatMul":
                assert p.input[1] in I
            for i in p.input:
                if i in I or i in L or not i or not tok(i):
                    continue
                if all(c.output[0] in L for c in gb.consumers(i)):
                    L.add(i); changed = True
    return L, sels


# ---- token-major emitter (variant E) ------------------------------------------------------------------------------
def _lin(gb, x, W, b, hint):
    mm = gb.add("MatMul", [x, gb.const(np.ascontiguousarray(W), hint + "_w")], hint=hint + "_mm")
    return gb.add("Add", [mm, gb.const(b, hint + "_b")], hint=hint + "_add")


def emit_attn_tok(gb, u, last, out):
    """Token-major attention block without rank-5 tensors, Squeeze, Split-of-5D or Where.
    x_in [1,T,E] -> q/k/v by Linear -> Reshape [1,T,H,D] -> QK LayerNorm over D (kept as LayerNormalization) -> heads first -> scores,
    mask (as an Add of a constant bias; none when only the last token's query is computed: its mask row is empty), Softmax, context,
    Reshape [1,Tq,E], projection. last: only the last token's query (and everything after it) is computed; K and V still use all T tokens.
    Mathematically the same as the original; float32 rounding level (the q/k/v and proj matrix products are separate)."""
    T, H, D, E = u.T, u.H, u.D, u.E
    Wq, Wk, Wv = (u.Wqkv[:, i * E:(i + 1) * E] for i in range(3)); bq, bk, bv = (u.bqkv[i * E:(i + 1) * E] for i in range(3))
    x = u.x_in
    if last:
        xq = gb.add("Slice", [x, gb.ints([T - 1]), gb.ints([T]), gb.ints([1])], hint="x_last")
        q = _lin(gb, xq, Wq, bq, "q")
        kv = _lin(gb, x, np.concatenate([Wk, Wv], 1), np.concatenate([bk, bv]), "kv")
        k, v = gb.add("Split", [kv], n_out=2, hint="kv_split", axis=2, num_outputs=2)
    else:
        qkv = _lin(gb, x, u.Wqkv, u.bqkv, "qkv")
        q, k, v = gb.add("Split", [qkv], n_out=3, hint="qkv_split", axis=2, num_outputs=3)
    Tq = 1 if last else T
    def heads(t, n): return gb.add("Reshape", [t, gb.ints([1, n, H, D])], hint="heads")
    qn = gb.add("LayerNormalization", [heads(q, Tq), gb.const(u.qln[0], "qg"), gb.const(u.qln[1], "qb")], hint="qln", axis=-1, epsilon=u.qln[2])
    kn = gb.add("LayerNormalization", [heads(k, T), gb.const(u.kln[0], "kg"), gb.const(u.kln[1], "kb")], hint="kln", axis=-1, epsilon=u.kln[2])
    qh = gb.add("Transpose", [qn], hint="qh", perm=[0, 2, 1, 3])                      # [1,H,Tq,D]
    kt = gb.add("Transpose", [kn], hint="kt", perm=[0, 2, 3, 1])                      # [1,H,D,T]
    vh = gb.add("Transpose", [heads(v, T)], hint="vh", perm=[0, 2, 1, 3])             # [1,H,T,D]
    sc = gb.add("Mul", [gb.add("MatMul", [qh, kt], hint="scores"), gb.const(F32(u.scale), "scale")], hint="scores_scaled")
    if last:
        assert not u.mask[T - 1].any()
    else:
        sc = gb.add("Add", [sc, gb.const(np.where(u.mask, NEG_BIG, F32(0)).astype(F32).reshape(1, 1, T, T), "maskbias")], hint="masked")
    att = gb.add("Softmax", [sc], hint="softmax", axis=-1)
    ctx = gb.add("MatMul", [att, vh], hint="ctx")                                      # [1,H,Tq,D]
    ctx = gb.add("Reshape", [gb.add("Transpose", [ctx], hint="ctxT", perm=[0, 2, 1, 3]), gb.ints([1, Tq, E])], hint="ctx_r")
    return _lin(gb, ctx, u.Wproj, u.bproj, "proj") if out is None else _lin_out(gb, ctx, u.Wproj, u.bproj, "proj", out)


def _lin_out(gb, x, W, b, hint, out):
    mm = gb.add("MatMul", [x, gb.const(np.ascontiguousarray(W), hint + "_w")], hint=hint + "_mm")
    return gb.add("Add", [mm, gb.const(b, hint + "_b")], out=out, hint=hint + "_add")


def rw_E_tokens(gb, prune=True):
    """E: re-emit the five attention blocks token-major (emit_attn_tok) and, with prune, compute only the last token after the
    last block of each transformer (see last_cone). The Where nodes disappear (mask as Add), the 5D tensors disappear."""
    units = find_units(gb)
    L, sels = last_cone(gb, units) if prune else (set(), [])
    last_units = {u.proj_out for u in units if u.proj_out in L}
    gb.sort(); nodes = list(gb.nodes); gb.nodes = []
    unit_node_ids = {id(n) for u in units for n in u.nodes}
    by_last = {id(u.last_node): u for u in units}
    sh = gb.shapes(); I = gb.init
    gb.sink = out_nodes = []
    mapping = {}
    T = units[0].T
    def lastof(t):
        if t in mapping:
            return mapping[t]
        if t in I or t not in sh or len(sh[t]) not in (3, 4) or sh[t][1] != T:
            return t                                                   # constants, vectors, [1,1,E] embeddings
        r = gb.add("Slice", [t, gb.ints([T - 1]), gb.ints([T]), gb.ints([1])], hint="last_of")
        mapping[t] = r; return r
    for n in nodes:
        if id(n) in unit_node_ids:
            u = by_last.get(id(n))
            if u is None:
                continue
            if u.proj_out in L:
                mapping[u.proj_out] = emit_attn_tok(gb, u, True, None)
            else:
                emit_attn_tok(gb, u, False, u.proj_out)
            continue
        if n in sels:
            r = mapping[n.input[0]] if n.input[0] in L else None
            assert r is not None
            gb.add("Reshape", [r, gb.ints([1, sh[n.input[0]][-1]])], out=n.output[0], hint="select_last")
            continue
        if n.output[0] in L:
            n2 = copy.deepcopy(n)
            n2.input[:] = [lastof(i) if (i in L or (i not in I and i in sh and len(sh[i]) in (3, 4) and sh[i][1] == T)) else i for i in n.input]
            new = n.output[0] + "/last"; n2.output[:] = [new]; n2.name = gb.uid("last")
            out_nodes.append(n2); mapping[n.output[0]] = new
            continue
        out_nodes.append(n)
    gb.nodes = out_nodes; gb.sink = None
    gb.invalidate_shapes()
    gb.log.append(f"E tokens: {len(units)} attention blocks re-emitted token-major; last-token pruning: {prune} ({len(L)} tensors restricted)")
    return gb


# ----------------------------------------------------------------------------------------------------------------
# C. fully connected layers and the token path as 1x1 convolutions on channel-first tensors
# ----------------------------------------------------------------------------------------------------------------
class CFPass:
    """Channel-first conversion. A tensor is converted to [1,C,1,S] (S tokens on the last axis, as in Apple's ANE transformer
    article); a vector [1,C] is [1,C,1,1]. Original tensors are never edited: converted ("shadow") nodes are emitted next to them
    and dead originals are removed by the final dead-code elimination, so anything this pass has no rule for simply stays as it was
    (entering and leaving the channel-first form through Reshape/Transpose).

    Layout tags of an original tensor: V [1,C]; T3 [1,S,C]; T4 [1,S,1,C]; S [1,C,1,1].
    Rules: Gemm and MatMul-with-weights -> Conv 1x1 (a directly following Add of a vector is the Conv bias); Gelu / Sigmoid / Relu /
    Cast; Add / Sub / Mul / Div with constants broadcast in the channel-first form; LayerNormalization over channels written out
    (mean, subtract, square, mean, add eps, sqrt, reciprocal, multiply, scale, shift: coremltools fuses the rsqrt form into one
    layer_norm op after convert_variants.py has fused Sqrt+Reciprocal); Concat / Slice / Split with the axis mapped; Gather of the
    last token -> Slice; Reshape / Transpose / Unsqueeze / Squeeze / Expand(no-op) that only add or drop singleton axes are aliases;
    attention blocks are re-emitted channel-first (emit_attn_cf).
    window=True (NEW): the desire embedding's MatMul over the 9 sliding windows of 25 groups is a convolution over time:
    Conv(kernel 1x25) on [1,8,1,33] -> [1,512,1,9], with the weight re-ordered from [200,512] to [512,8,1,25] (exact).
    prune=True: tokens after the last block are computed for the last token only (last_cone)."""

    def __init__(self, gb, window, prune, qk_axis1=False):
        self.gb, self.window, self.prune, self.qk_axis1 = gb, window, prune, qk_axis1
        gb.sort()
        self.osh = dict(gb.shapes()); self.I = gb.init
        self.units = find_units(gb)
        self.L, self.sels = last_cone(gb, self.units) if prune else (set(), [])
        self.cf, self.cfl, self.cs = {}, {}, {}
        self.dropped, self.back_done = set(), {}
        self.new = []
        self.T = self.units[0].T
        self.consumed = set()
        self.nconv = 0
        self.cache = {}
        self.win_view = {}
        self.win_gather = {}

    # ---- bookkeeping
    def classify(self, shape):
        if len(shape) == 2 and shape[0] == 1:
            return "V", shape[1], 1
        if len(shape) == 3 and shape[0] == 1:
            return "T3", shape[2], shape[1]
        if len(shape) == 4 and shape[0] == 1 and shape[2] == 1 and shape[3] == 1:
            return "S", shape[1], 1
        if len(shape) == 4 and shape[0] == 1 and shape[2] == 1:
            return "T4", shape[3], shape[1]
        return None

    def emit(self, op, ins, cs, hint, n_out=1, **attrs):
        o = self.gb.add(op, ins, hint=hint, n_out=n_out, **attrs)
        if n_out == 1:
            self.cs[o] = cs
        else:
            for k, name in enumerate(o):
                self.cs[name] = cs[k]
        return o

    def reg(self, t, name, layout, last=False):
        (self.cfl if last else self.cf)[t] = (name, layout)

    def enter(self, t):
        """channel-first form of original tensor t (an activation; constants go through const_cf)."""
        if t in self.cf:
            return self.cf[t]
        gb = self.gb
        if t in gb.seeds_used:
            nm, lay, cs = gb.seeds_used[t]; self.cs[nm] = cs; self.cf[t] = (nm, lay); return self.cf[t]
        shp = self.osh[t]
        lay, C, S = self.classify(shp)
        if lay == "S":
            self.cs[t] = (C, 1); self.cf[t] = (t, "S"); return self.cf[t]
        if lay == "V" or S == 1:
            nm = self.emit("Reshape", [t, gb.ints([1, C, 1, 1])], (C, 1), "enter")
        elif lay == "T3":
            tr = self.gb.add("Transpose", [t], hint="enter_t", perm=[0, 2, 1])
            nm = self.emit("Reshape", [tr, gb.ints([1, C, 1, S])], (C, S), "enter")
        else:
            nm = self.emit("Transpose", [t], (C, S), "enter_t4", perm=[0, 3, 2, 1])
        self.cf[t] = (nm, lay); return self.cf[t]

    def ensure_orig(self, t):
        """Make original tensor t exist (as the original layout) when a node that was not converted needs it."""
        if t not in self.dropped or t in self.back_done:
            return
        nm, lay = self.cf[t]
        C, S = self.cs[nm]
        shp = self.osh[t]
        if lay in ("V", "S") or (S == 1):
            self.gb.add("Reshape", [nm, self.gb.ints(shp)], out=t, hint="leave")
        elif lay == "T3":
            r = self.gb.add("Reshape", [nm, self.gb.ints([1, C, S])], hint="leave_r")
            self.gb.add("Transpose", [r], out=t, hint="leave_t", perm=[0, 2, 1])
        else:
            self.gb.add("Transpose", [nm], out=t, hint="leave_t4", perm=[0, 3, 2, 1])
        self.back_done[t] = True

    def const_cf(self, name, S):
        """constant operand of an elementwise op, shaped for broadcasting against [1,C,1,S']."""
        a = self.I[name]
        if a.size == 1:
            return name if a.ndim == 0 else self.gb.const(a.reshape(()), "c0")
        if a.ndim == 1:
            return self.gb.const(a.reshape(1, -1, 1, 1), "c4")
        if a.ndim == 2 and a.shape[0] == 1:
            return self.gb.const(a.reshape(1, -1, 1, 1), "c4")
        if a.ndim == 3 and a.shape[0] == 1:                       # [1,S,C]
            return self.gb.const(np.ascontiguousarray(a.transpose(0, 2, 1))[:, :, None, :], "c4t")
        if a.ndim == 4 and a.shape[0] == 1 and a.shape[2] == 1:   # [1,S,1,C]
            return self.gb.const(np.ascontiguousarray(a.transpose(0, 3, 2, 1)), "c4t")
        raise AssertionError((name, a.shape))

    def slice_last(self, name):
        key = ("last", name)
        if key in self.cache:
            return self.cache[key]
        C, S = self.cs[name]
        r = self.emit("Slice", [name, self.gb.ints([S - 1]), self.gb.ints([S]), self.gb.ints([3])], (C, 1), "last_of")
        self.cache[key] = r; return r

    def fetch(self, t, last):
        """channel-first tensor for original tensor t, in last-token mode if `last`."""
        if last and t in self.cfl:
            return self.cfl[t][0]
        nm, lay = self.enter(t)
        if last and self.cs[nm][1] > 1:
            return self.slice_last(nm)
        return nm

    def in_cf(self, t, last):
        return (last and t in self.cfl) or t in self.cf or t in self.gb.seeds_used

    # ---- emitters
    def conv(self, x, W_oi, b, hint):
        gb = self.gb
        C, S = self.cs[x]
        ins = [x, gb.const(np.ascontiguousarray(W_oi), hint + "_w")] + ([b] if isinstance(b, str) else ([gb.const(b, hint + "_b")] if b is not None else []))
        self.nconv += 1
        return self.emit("Conv", ins, (W_oi.shape[0], S), hint, kernel_shape=list(W_oi.shape[2:]), strides=[1, 1], pads=[0, 0, 0, 0], group=1, dilations=[1, 1])

    def ln_cf(self, x, gamma, beta, eps, axis, hint, nd=None):
        gb = self.gb
        C, S = self.cs[x]
        shape = [1, 1, 1, 1]; shape[axis] = -1
        g4 = gb.const(np.asarray(gamma).reshape(shape), hint + "_g"); b4 = gb.const(np.asarray(beta).reshape(shape), hint + "_b")
        ax = gb.ints([axis])
        mean = self.emit("ReduceMean", [x, ax], self.cs[x], hint + "_mean", keepdims=1)
        zm = self.emit("Sub", [x, mean], self.cs[x], hint + "_zm")
        var = self.emit("ReduceMean", [self.emit("Mul", [zm, zm], self.cs[x], hint + "_sq"), ax], self.cs[x], hint + "_var", keepdims=1)
        den = self.emit("Sqrt", [self.emit("Add", [var, gb.const(F32(eps), hint + "_eps")], self.cs[x], hint + "_ve")], self.cs[x], hint + "_sqrt")
        y = self.emit("Mul", [zm, self.emit("Reciprocal", [den], self.cs[x], hint + "_rsqrt")], self.cs[x], hint + "_norm")
        return self.emit("Add", [self.emit("Mul", [y, g4], self.cs[x], hint + "_scale"), b4], self.cs[x], hint + "_shift")

    def emit_attn_cf(self, u, last):
        """Attention block in (B, C, 1, S) form. x_in [1,E,1,T]. q, k, v by 1x1 conv (one conv + Split when no pruning; q separate with last),
        heads = a reshape of the channel axis ([1,H,D,T]), QK LayerNorm over D (axis 2) written out, scores = q^T k via MatMul on
        [1,H,Tq,D] x [1,H,D,T], scale, mask as a constant Add (none when last), Softmax, context = v @ att^T, Reshape [1,E,1,Tq], projection conv."""
        gb = self.gb
        T, H, D, E = u.T, u.H, u.D, u.E
        x = self.enter(u.x_in)[0]
        Wq, Wk, Wv = (u.Wqkv[:, i * E:(i + 1) * E] for i in range(3)); bq, bk, bv = (u.bqkv[i * E:(i + 1) * E] for i in range(3))
        Tq = 1 if last else T
        cw = lambda W: np.ascontiguousarray(W.T)[:, :, None, None]
        if last:
            xq = self.slice_last(x)
            q4 = self.conv(xq, cw(Wq), bq, "q")
            kv = self.conv(x, cw(np.concatenate([Wk, Wv], 1)), np.concatenate([bk, bv]), "kv")
            k4, v4 = self.emit("Split", [kv], [(E, T), (E, T)], "kv_split", n_out=2, axis=1, num_outputs=2)
        else:
            qkv = self.conv(x, cw(u.Wqkv), u.bqkv, "qkv")
            q4, k4, v4 = self.emit("Split", [qkv], [(E, T)] * 3, "qkv_split", n_out=3, axis=1, num_outputs=3)
        def heads(t, n): return self.emit("Reshape", [t, gb.ints([1, H, D, n])], (E, n), "heads")
        vh = heads(v4, T)
        if self.qk_axis1:
            # NEW: put the head dimension D on axis 1 ([1,D,H,n]) so that the QK LayerNormalization is a LayerNorm over the channel axis,
            # the form coremltools fuses into one layer_norm op; the transposes after it bring q and k into the matmul layouts
            def dfirst(t, n): return self.emit("Transpose", [heads(t, n)], (E, n), "dfirst", perm=[0, 2, 1, 3])
            qn1 = self.ln_cf(dfirst(q4, Tq), *u.qln[:2], u.qln[2], 1, "qln")
            kn1 = self.ln_cf(dfirst(k4, T), *u.kln[:2], u.kln[2], 1, "kln")
            kn = self.emit("Transpose", [kn1], (E, T), "kn", perm=[0, 2, 1, 3])                      # [1,H,D,T]
            qT = self.emit("Transpose", [qn1], (E, Tq), "qT", perm=[0, 2, 3, 1])                     # [1,H,Tq,D]
        else:
            qn = self.ln_cf(heads(q4, Tq), *u.qln[:2], u.qln[2], 2, "qln")
            kn = self.ln_cf(heads(k4, T), *u.kln[:2], u.kln[2], 2, "kln")
            qT = self.emit("Transpose", [qn], (E, Tq), "qT", perm=[0, 1, 3, 2])                     # [1,H,Tq,D]
        sc = self.emit("Mul", [self.emit("MatMul", [qT, kn], (E, Tq), "scores"), gb.const(F32(u.scale), "scale")], (E, Tq), "scores_scaled")   # [1,H,Tq,T]
        if last:
            assert not u.mask[T - 1].any()
        else:
            sc = self.emit("Add", [sc, gb.const(np.where(u.mask, NEG_BIG, F32(0)).astype(F32).reshape(1, 1, T, T), "maskbias")], (E, Tq), "masked")
        att = self.emit("Softmax", [sc], (E, Tq), "softmax", axis=-1)
        attT = self.emit("Transpose", [att], (E, Tq), "attT", perm=[0, 1, 3, 2])                     # [1,H,T,Tq]
        ctx = self.emit("MatMul", [vh, attT], (E, Tq), "ctx")                                        # [1,H,D,Tq]
        ctx = self.emit("Reshape", [ctx, gb.ints([1, E, 1, Tq])], (E, Tq), "ctx_r")
        return self.conv(ctx, cw(u.Wproj), u.bproj, "proj")

    # ---- the pass
    def run(self):
        gb = self.gb
        gb.seeds_used = dict(getattr(gb, "seeds", {}))
        sink = gb.sink; gb.sink = self.new
        # the pooled feature [1,C,1,1] is already channel-first
        try:
            cf4, _, _ = hidden_info(gb)
        except AssertionError:
            cf4 = None
        if cf4 is not None:
            self.cs[cf4] = (self.osh[cf4][1], 1); self.cf[cf4] = (cf4, "S")
        tokens, _ = token_tensor(gb)
        self.enter(tokens)                       # the first consumer of the tokens is a LayerNormalization: they must be channel-first already
        # desire windows: Gather(sliding window indices) -> Reshape [1,n_tok,K*C]
        for ga in gb.find(op="Gather"):
            ix = self.I.get(ga.input[1])
            if ix is not None and ix.ndim == 1 and ix.size > 1:
                (rs,) = gb.consumers(ga.output[0])
                assert rs.op_type == "Reshape"
                n_tok = self.osh[rs.output[0]][1]; K = ix.size // n_tok
                assert ix.reshape(n_tok, K).tolist() == [list(range(t, t + K)) for t in range(n_tok)]
                self.win_gather[id(ga)] = (rs, K, n_tok)
                if self.window:
                    self.win_view[rs.output[0]] = (ga.input[0], K, n_tok)
        by_last = {id(u.last_node): u for u in self.units}
        in_unit = {id(n) for u in self.units for n in u.nodes}
        for n in list(gb.nodes):
            if id(n) in self.consumed:
                continue
            if id(n) in in_unit:
                u = by_last.get(id(n))
                if u is not None:
                    last = u.proj_out in self.L
                    out = self.emit_attn_cf(u, last)
                    self.reg(u.proj_out, out, "T3", last)
                    if not last:
                        self.dropped.add(u.proj_out)
                continue
            if not self.rule(n):
                self.keep(n)
        # graph outputs that live in channel-first form
        for o in gb.outputs:
            if o.name in self.cf and o.name in self.dropped:
                self.ensure_orig(o.name)
        gb.nodes = self.new; gb.sink = sink
        gb.invalidate_shapes()
        # dead originals are removed by finalize()

    def keep(self, n):
        for i in n.input:
            if i:
                self.ensure_orig(i)
        self.new.append(n)

    def drop_out(self, n):
        for o in n.output:
            self.dropped.add(o)

    def rule(self, n):
        gb, I = self.gb, self.I
        op = n.op_type; out = n.output[0]
        last = out in self.L
        nonconst = [i for i in n.input if i and i not in I]

        if op == "Gemm":
            assert gb.attr(n, "transB", 0) == 1 and gb.attr(n, "transA", 0) == 0 and gb.attr(n, "alpha", 1.0) == 1.0 and gb.attr(n, "beta", 1.0) == 1.0
            x = self.fetch(n.input[0], last)
            W = I[n.input[1]]
            b = n.input[2] if len(n.input) > 2 else None
            o = self.conv(x, W[:, :, None, None], b, "fc")
            self.reg(out, o, "V", last)
            if not last:
                self.drop_out(n)
            return True
        if op == "MatMul" and n.input[1] in I and n.input[0] not in I:
            lhs = n.input[0]
            W = I[n.input[1]]
            cons = gb.consumers(out)
            bias = None; fused = None
            if len(cons) == 1 and cons[0].op_type == "Add" and out in cons[0].input:
                other = [x for x in cons[0].input if x != out]
                if len(other) == 1 and other[0] in I and I[other[0]].ndim == 1 and I[other[0]].size == W.shape[1]:
                    bias, fused = I[other[0]], cons[0]
            if self.window and lhs in self.win_view:
                X, K, n_tok = self.win_view[lhs]
                xs = self.fetch(X, last)
                Ci = self.cs[xs][0]
                assert W.shape[0] == K * Ci
                Wc = np.ascontiguousarray(W.reshape(K, Ci, W.shape[1]).transpose(2, 1, 0))[:, :, None, :]       # [N, Ci, 1, K]
                o = self.conv(xs, Wc, bias, "winconv")
                self.cs[o] = (W.shape[1], n_tok)
            else:
                x = self.fetch(lhs, last)
                o = self.conv(x, np.ascontiguousarray(W.T)[:, :, None, None], bias, "lin")
            lay = self.classify(self.osh[out])[0]
            tgt = fused.output[0] if fused is not None else out
            self.reg(tgt, o, lay, last)
            if fused is not None:
                self.consumed.add(id(fused))
            if not last:
                self.drop_out(n)
                if fused is not None:
                    self.dropped.add(tgt)
            return True
        if op in ("Gelu", "Sigmoid", "Relu", "Cast", "Tanh") and n.input[0] and self.in_cf(n.input[0], last):
            x = self.fetch(n.input[0], last)
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            o = self.emit(op, [x], self.cs[x], "act", **attrs)
            self.reg(out, o, self.layout_of(n.input[0], last), last)
            if not last:
                self.drop_out(n)
            return True
        if op in ("Add", "Sub", "Mul", "Div") and any(self.in_cf(i, last) for i in nonconst):
            ins = []
            S = None
            for i in n.input:
                if i in I:
                    ins.append(None)
                else:
                    f = self.fetch(i, last); ins.append(f)
            ref = [f for f in ins if f is not None]
            cs = max((self.cs[f] for f in ref), key=lambda c: c[1])
            ins = [self.const_cf(i, cs[1]) if f is None else f for i, f in zip(n.input, ins)]
            o = self.emit(op, ins, cs, "bin")
            lay = self.layout_of([i for i in nonconst if self.in_cf(i, last)][0], last)
            self.reg(out, o, lay, last)
            if not last:
                self.drop_out(n)
            return True
        if op == "LayerNormalization" and self.in_cf(n.input[0], last):
            assert gb.attr(n, "axis", -1) in (-1, len(self.osh[n.input[0]]) - 1)
            x = self.fetch(n.input[0], last)
            o = self.ln_cf(x, I[n.input[1]], I[n.input[2]] if len(n.input) > 2 and n.input[2] else np.zeros_like(I[n.input[1]]), gb.attr(n, "epsilon", 1e-5), 1, "ln")
            self.reg(out, o, self.layout_of(n.input[0], last), last)
            if not last:
                self.drop_out(n)
            return True
        if op == "Concat" and any(self.in_cf(i, last) for i in nonconst):
            lay = self.layout_of([i for i in nonconst if self.in_cf(i, last)][0], last)
            rank = {"V": 2, "T3": 3, "T4": 4, "S": 4}[lay]
            ax = gb.attr(n, "axis") % rank
            cfax = {"V": {1: 1}, "T3": {1: 3, 2: 1}, "T4": {1: 3, 3: 1}, "S": {1: 1}}[lay].get(ax)
            if cfax is None:
                return False
            ins, parts = [], []
            for i in n.input:
                if i in I:
                    assert lay == "V" and I[i].ndim == 2
                    ins.append(self.const_cf(i, 1)); parts.append((I[i].shape[1], 1))
                else:
                    f = self.fetch(i, last); ins.append(f); parts.append(self.cs[f])
            cs = (sum(p[0] for p in parts), parts[0][1]) if cfax == 1 else (parts[0][0], sum(p[1] for p in parts))
            o = self.emit("Concat", ins, cs, "cat", axis=cfax)
            self.reg(out, o, lay, last)
            if not last:
                self.drop_out(n)
            return True
        if op == "Slice" and self.in_cf(n.input[0], last):
            lay = self.layout_of(n.input[0], last)
            axes = gb.init[n.input[3]].tolist() if len(n.input) > 3 else [0]
            assert len(axes) == 1
            if len(n.input) > 4 and gb.init[n.input[4]].tolist() != [1]:
                return False
            ax = axes[0] % {"V": 2, "T3": 3, "T4": 4, "S": 4}[lay]
            cfax = {"V": {1: 1}, "T3": {1: 3, 2: 1}, "T4": {1: 3, 3: 1}, "S": {1: 1}}[lay].get(ax)
            if cfax is None:
                return False
            x = self.fetch(n.input[0], last)
            st, en = int(gb.init[n.input[1]][0]), int(gb.init[n.input[2]][0])
            ln = min(en, self.cs[x][0] if cfax == 1 else self.cs[x][1]) - st
            cs = (ln, self.cs[x][1]) if cfax == 1 else (self.cs[x][0], ln)
            o = self.emit("Slice", [x, n.input[1], n.input[2], gb.ints([cfax])], cs, "slice")
            self.reg(out, o, lay, last)
            if not last:
                self.drop_out(n)
            return True
        if op == "Split" and self.in_cf(n.input[0], last):
            lay = self.layout_of(n.input[0], last)
            if lay != "V" or gb.attr(n, "axis") not in (1, -1):
                return False
            x = self.fetch(n.input[0], last)
            k = gb.attr(n, "num_outputs", len(n.output)); C = self.cs[x][0]
            outs = self.emit("Split", [x], [(C // k, 1)] * k, "split", n_out=k, axis=1, num_outputs=k)
            for o_orig, o_new in zip(n.output, outs):
                self.reg(o_orig, o_new, "V", last)
                if not last:
                    self.dropped.add(o_orig)
            return True
        if op == "Gather" and id(n) in self.win_gather and not self.window and (n.input[0] in self.cf or n.input[0] in gb.seeds_used):
            rs, K, n_tok = self.win_gather[id(n)]
            x = self.fetch(n.input[0], False); C, S = self.cs[x]
            g = self.emit("Gather", [x, n.input[1]], (C, K * n_tok), "win_gather", axis=3)                         # [1,C,1,n_tok*K]
            r = self.emit("Reshape", [g, gb.ints([1, C, n_tok, K])], (C, K * n_tok), "win_r")
            t = self.emit("Transpose", [r], (K * C, n_tok), "win_t", perm=[0, 3, 1, 2])                           # [1,K,C,n_tok]
            v = self.emit("Reshape", [t, gb.ints([1, K * C, 1, n_tok])], (K * C, n_tok), "win_v")
            self.reg(rs.output[0], v, "T3"); self.dropped.add(rs.output[0]); self.consumed.add(id(rs))
            return True
        if op == "Gather" and any(n is sel for sel in self.sels) and n.input[0] in self.cfl:
            nm = self.cfl[n.input[0]][0]                                        # last-token tensor: the token axis has size 1 already
            self.reg(out, nm, "V"); self.dropped.add(out)
            return True
        if op == "Gather" and self.in_cf(n.input[0], last) and _scalar_idx(gb, n) is not None and gb.attr(n, "axis", 0) == 1 and len(self.osh[n.input[0]]) == 3 and n.input[0] in self.cf:
            k = _scalar_idx(gb, n)
            x = self.fetch(n.input[0], False); C, S = self.cs[x]
            o = self.emit("Slice", [x, gb.ints([k % S]), gb.ints([k % S + 1]), gb.ints([3])], (C, 1), "select")
            self.reg(out, o, "V"); self.dropped.add(out)
            return True
        if op in ("Reshape", "Transpose", "Unsqueeze", "Squeeze", "Expand") and self.in_cf(n.input[0], last):
            src = n.input[0]
            nm, lay0 = (self.cfl[src] if (last and src in self.cfl) else self.enter(src))
            C, S = self.cs[nm]
            c = self.classify(self.osh[out])
            if op == "Expand":
                ok = c is not None and self.osh[out] == self.osh[src] and np.all(I[n.input[1]] == 1)
            else:
                ok = c is not None and (c[1], c[2]) == (C, S) and int(np.prod(self.osh[out])) == int(np.prod(self.osh[src]))
                if ok and op == "Transpose" and S > 1:
                    ok = False
            if ok:
                self.reg(out, nm, c[0], last)
                if not last:
                    self.dropped.add(out)
                return True
            return False
        if op == "ReduceMean" and self.in_cf(n.input[0], last) and len(n.input) > 1 and n.input[1] in I and gb.attr(n, "keepdims", 1) == 0:
            axes = [int(v) for v in I[n.input[1]].tolist()]
            if all(self.osh[n.input[0]][a] == 1 for a in axes):                  # mean of one element: a layout no-op
                nm, _ = (self.cfl[n.input[0]] if (last and n.input[0] in self.cfl) else self.enter(n.input[0]))
                c = self.classify(self.osh[out])
                if c is not None and (c[1], c[2]) == self.cs[nm]:
                    self.reg(out, nm, c[0], last)
                    if not last:
                        self.dropped.add(out)
                    return True
        return False

    def layout_of(self, t, last):
        if last and t in self.cfl:
            return self.cfl[t][1]
        if t in self.cf:
            return self.cf[t][1]
        return self.classify(self.osh[t])[0]


def rw_C(gb, window=False, prune=False, qk_axis1=False):
    """C. Every Gemm and MatMul-with-weights becomes a 1x1 Conv on channel-first tensors ((B,C,1,S), see CFPass); the 5 attention blocks
    are re-emitted channel-first with their weights split/concatenated as needed; the Where masks become constant Adds; the vector path
    of the vision head and the heads between the Gemms stays in 4D [1,C,1,1], so the Reshapes and Unsqueezes around the Gemms
    disappear. LayerNormalization (33 nodes) is written out over channels. The same sums are computed per output (a 1x1 conv over C
    channels is a dot product); equal to float32 rounding level.
    window (NEW): the two desire embeddings use a 1x25 convolution over time instead of Gather + Reshape + MatMul.
    prune: last-token pruning after the last block of each transformer (see last_cone).
    qk_axis1 (NEW): the per-head LayerNorm of q and k is done over axis 1 after moving D there (see emit_attn_cf).
    Importer-relevant nodes (GatherND, Concat with a constant, Gather with a negative index) are not touched here."""
    p = CFPass(gb, window, prune, qk_axis1)
    p.run()
    gb.log.append(f"C: channel-first conversion, {p.nconv} Conv 1x1 emitted, window={window}, prune={prune}, qk_axis1={qk_axis1}")
    return gb


def rw_cleanup_reshapes(gb):
    """Collapse Reshape(Reshape(x)) and drop Reshapes that do not change the shape. Pure metadata; bit-identical."""
    changed = True
    while changed:
        changed = False
        shp = gb.shapes()
        for n in list(gb.nodes):
            if n.op_type != "Reshape":
                continue
            if shp[n.input[0]] == shp[n.output[0]] and n.output[0] not in {o.name for o in gb.outputs}:
                gb.replace_uses(n.output[0], n.input[0]); gb.remove(n); changed = True; break
            p = gb.producer(n.input[0])
            if p is not None and p.op_type == "Reshape" and len(gb.consumers(p.output[0])) == 1:
                n.input[0] = p.input[0]; gb.remove(p); changed = True; break
        gb.invalidate_shapes()
    return gb
