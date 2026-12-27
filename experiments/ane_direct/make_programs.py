"""Writes the MIL programs the direct Neural Engine runner compiles (ios/ANEPrograms/).

    python -I experiments/ane_direct/make_programs.py [--variants DIR] [--out DIR] [--no-golden]

Reads the committed Core ML package and two variant packages of it (A, ALL_DROPIN_noB). Without --variants the two are
built from the committed ONNX with experiments/ane_variants (needs onnx, onnxruntime, torch, onnx2torch, coremltools;
a few minutes). Writes per program <name>.mil and <name>.recipe, plus extra.bin, golden.bin, golden_state.bin and manifest.json.

No weight file is written: a recipe says how to build a program's weight.bin from the shipped package's weight.bin
(most blobs are copies or transposes of blobs in it) and from extra.bin (the few that are not).

Two changes are made to the packages' MIL, both exact: float16 inputs (the input casts are dropped), and each
gather with constant indices becomes slices and a concat. --verify (default on) runs every written program with
milsim.py against the reference outputs and checks the rebuilt weights against the packages' blobs.
"""
import argparse, hashlib, json, os, struct, subprocess, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE_PKG = os.path.join(ROOT, "coreml", "driving_supercombo.mlpackage")
PROGRAMS = [("dropin_io16", "ALL_DROPIN_noB"), ("A_io16", "A"), ("base_io16", None)]
BUILD_INFO = ('[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, '
              '{"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]')
GOLDEN_STEP = 12          # fixture step the per-piece reference values are taken at (state carried from step 0)
GOLDEN_DESIRE = 3         # desire entry pulsed at that step, so the desire path is not all zeros
GOLDEN_SAMPLES = 512
MIL_DTYPE = {1: "bool", 2: "string", 10: "fp16", 11: "fp32", 23: "int32", 32: "uint16"}
BLOB_DTYPE_FP16 = 1


def fnv1a64(data):
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def align64(n):
    return (n + 63) // 64 * 64


# ------------------------------------------------------------------------------------------------ reading a package
class Value:
    def __init__(self, name, dtype, shape):
        self.name, self.dtype, self.shape = name, dtype, shape


def type_of(t):
    tt = t.tensorType
    return MIL_DTYPE[tt.dataType], [int(d.constant.size) for d in tt.dimensions]


def load_package(path):
    """-> (params, ops, consts, outputs, weight bytes). ops: (type, name, [(key, [value names])], [Value])."""
    from coremltools.proto import Model_pb2
    d = os.path.join(path, "Data", "com.apple.CoreML")
    m = Model_pb2.Model()
    m.ParseFromString(open(os.path.join(d, "model.mlmodel"), "rb").read())
    w = open(os.path.join(d, "weights", "weight.bin"), "rb").read()
    fn = m.mlProgram.functions["main"]
    blk = fn.block_specializations[fn.opset]
    params = [Value(i.name, *type_of(i.type)) for i in fn.inputs]
    ops, consts = [], {}
    for op in blk.operations:
        outs = [Value(o.name, *type_of(o.type)) for o in op.outputs]
        if op.type == "const":
            v = op.attributes["val"]
            c = {"value": outs[0]}
            if v.WhichOneof("value") == "blobFileValue":
                off = v.blobFileValue.offset
                sent, dt, size, data = struct.unpack_from("<IIQQ", w, off)
                assert sent == 0xDEADBEEF
                c["blob"], c["blob_dtype"] = w[data:data + size], dt
            else:
                t = v.immediateValue.tensor
                kind = t.WhichOneof("value")
                if kind == "bytes":
                    c["items"] = list(np.frombuffer(t.bytes.values, np.float16).astype(float))
                else:
                    c["items"] = list(getattr(t, kind).values)
            consts[outs[0].name] = c
            continue
        name = op.attributes["name"].immediateValue.tensor.strings.values[0] if "name" in op.attributes else outs[0].name
        args = [(k, [b.name for b in a.arguments]) for k, a in sorted(op.inputs.items())]     # a protobuf map: sort it
        ops.append((op.type, name, args, outs))
    return params, ops, consts, list(blk.outputs), w


# ------------------------------------------------------------------------------------------------ exact rewrites
def to_io16(params, ops, consts):
    """fp16 inputs: drop the cast of each input. fp32 -> fp16 of the values the app feeds (pixels 0..255, one-hot,
    small constants, states that are already fp16) happens in the app instead."""
    names = {p.name for p in params}
    alias, kept = {}, []
    for typ, name, args, outs in ops:
        a = dict(args)
        if typ == "cast" and a["x"][0] in names:
            assert consts[a["dtype"][0]]["items"] == ["fp16"] and outs[0].dtype == "fp16"
            alias[outs[0].name] = a["x"][0]
            continue
        kept.append((typ, name, args, outs))
    kept = [(t, n, [(k, [alias.get(v, v) for v in vs]) for k, vs in args], o) for t, n, args, o in kept]
    return [Value(p.name, "fp16", p.shape) for p in params], kept


def lower_gathers(ops, consts):
    """gather(x, constant indices, axis) -> slice_by_index per run of consecutive indices, then concat."""
    out = []
    shapes = {}
    for _, _, _, outs in ops:
        for o in outs:
            shapes[o.name] = o.shape

    def const(name, dtype, shape, items):
        consts[name] = {"value": Value(name, dtype, shape), "items": items}
        return name

    for typ, name, args, outs in ops:
        if typ != "gather":
            out.append((typ, name, args, outs))
            continue
        a = {k: v[0] for k, v in args}
        ic = consts[a["indices"]]
        idx = list(np.frombuffer(ic["blob"], np.uint16).astype(int)) if "blob" in ic else [int(z) for z in ic["items"]]
        res = outs[0]
        axis = int(consts[a["axis"]]["items"][0])
        batch = int(consts[a["batch_dims"]]["items"][0]) if "batch_dims" in a else 0
        rank = len(res.shape)
        axis %= rank
        assert batch == 0 and len(ic["value"].shape) == 1 and res.shape[axis] == len(idx)
        runs = []
        for i in idx:
            assert i >= 0
            if runs and i == runs[-1][1]:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1])
        parts = []
        for k, (lo, hi) in enumerate(runs):
            part = res if len(runs) == 1 else Value(f"{res.name}__run{k}", res.dtype, res.shape[:axis] + [hi - lo] + res.shape[axis + 1:])
            begin = [0] * rank
            end = list(res.shape)
            begin[axis], end[axis] = lo, hi
            mask = [d != axis for d in range(rank)]
            sargs = [("begin", [const(f"{part.name}__b", "int32", [rank], begin)]),
                     ("end", [const(f"{part.name}__e", "int32", [rank], end)]),
                     ("end_mask", [const(f"{part.name}__m", "bool", [rank], mask)]),
                     ("x", [a["x"]])]
            out.append(("slice_by_index", part.name, sargs, [part]))
            parts.append(part.name)
        if len(runs) > 1:
            cargs = [("axis", [const(f"{res.name}__axis", "int32", [], [axis])]),
                     ("interleave", [const(f"{res.name}__il", "bool", [], [False])]),
                     ("values", parts)]
            out.append(("concat", name, cargs, [res]))
    return out


# ------------------------------------------------------------------------------------------------ weights
class Weights:
    """Lays out one program's weight.bin and records how to rebuild it."""

    def __init__(self, base, base_index, extra):
        self.base, self.base_index, self.extra = base, base_index, extra
        self.blobs = []          # (meta offset, dtype, data)
        self.lines = []
        self.total = 64
        self.from_extra = 0

    def add(self, data, dtype, shape):
        off = self.total
        self.total = align64(off + 64 + len(data))
        self.blobs.append((off, dtype, data))
        self.lines.append(f"blob {off} {dtype} {len(data)} {fnv1a64(data):016x}")
        self.lines.append(self.source(data, shape))
        return off

    def source(self, data, shape):
        by_hash, concat, two_d = self.base_index
        n = len(data) // 2
        hit = by_hash.get(hashlib.sha1(data).digest())
        if hit is not None:
            return f"copy b {hit} 1 {n} 0 1"
        dims = [s for s in shape if s != 1]
        if len(dims) == 2:          # transpose of a base blob
            for (rows, cols), off, arr in two_d:
                if [cols, rows] == dims and arr.T.tobytes() == data:
                    return f"copy b {off} {dims[0]} {dims[1]} 1 {dims[0]}"
        if len(data) > 256:         # a contiguous part of a base blob
            for off, blob in concat:
                i = blob.find(data)
                if i >= 0 and i % 2 == 0:
                    return f"copy b {off + i} 1 {n} 0 1"
        key = hashlib.sha1(data).digest()
        if key not in self.extra["at"]:
            self.extra["at"][key] = len(self.extra["data"])
            self.extra["data"] += data
        self.from_extra += len(data)
        return f"copy e {self.extra['at'][key]} 1 {n} 0 1"

    def recipe(self):
        return "\n".join(["anerecipe 1", f"total {self.total}"] + self.lines) + "\n"

    def build(self):
        w = bytearray(self.total)
        struct.pack_into("<II", w, 0, len(self.blobs), 2)
        for off, dtype, data in self.blobs:
            struct.pack_into("<IIQQ", w, off, 0xDEADBEEF, dtype, len(data), off + 64)
            w[off + 64:off + 64 + len(data)] = data
        return bytes(w)


def index_base(params, ops, consts, w):
    by_hash, concat, two_d = {}, [], []
    for c in consts.values():
        if "blob" not in c:
            continue
        data = c["blob"]
        off = w.find(data) if len(data) < 64 else None
        if off is None:
            off = w.index(data)
        by_hash.setdefault(hashlib.sha1(data).digest(), off)
        concat.append((off, data))
        dims = [s for s in c["value"].shape if s != 1]
        if len(dims) == 2 and c["value"].dtype == "fp16":
            two_d.append(((dims[0], dims[1]), off, np.frombuffer(data, np.uint16).reshape(dims)))
    return by_hash, concat, two_d


# ------------------------------------------------------------------------------------------------ emitting MIL
def mil_type(dtype, shape):
    return dtype if not shape else f"tensor<{dtype}, [{', '.join(map(str, shape))}]>"


def literal(dtype, shape, items):
    def one(x):
        if dtype == "bool":
            return "true" if x else "false"
        if dtype == "string":
            return '"' + x + '"'
        if dtype.startswith("fp"):
            x = float(np.float16(x)) if dtype == "fp16" else float(np.float32(x))
            assert np.isfinite(x)
            return repr(x)
        return str(int(x))
    if not shape:
        return f"{mil_type(dtype, shape)}({one(items[0])})"
    assert int(np.prod(shape)) == len(items), (shape, len(items))
    return f"{mil_type(dtype, shape)}([{', '.join(one(x) for x in items)}])"


def emit(params, ops, consts, outputs, weights):
    lines = []
    done = set()
    for typ, name, args, outs in ops:
        for _, vs in args:
            for v in vs:
                if v in consts and v not in done:
                    done.add(v)
                    c = consts[v]
                    val = c["value"]
                    if "blob" in c:
                        assert val.dtype == "fp16" and c["blob_dtype"] == BLOB_DTYPE_FP16, val.name
                        off = weights.add(c["blob"], BLOB_DTYPE_FP16, val.shape)
                        body = f'{mil_type(val.dtype, val.shape)}(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({off})))'
                    else:
                        body = literal(val.dtype, val.shape, c["items"])
                    lines.append(f'        {mil_type(val.dtype, val.shape)} {v} = const()[name=string("{v}"), val={body}];')
        a = ", ".join(f"{k}={vs[0]}" if len(vs) == 1 and k != "values" else f"{k}=({', '.join(vs)})" for k, vs in args)
        lhs = ", ".join(f"{mil_type(o.dtype, o.shape)} {o.name}" for o in outs)
        lines.append(f'        {lhs} = {typ}({a})[name=string("{name}")];')
    sig = ", ".join(f"{mil_type(p.dtype, p.shape)} {p.name}" for p in params)
    return ("program(1.3)\n" + BUILD_INFO + "\n{\n    func main<ios18>(" + sig + ") {\n" + "\n".join(lines) +
            "\n    } -> (" + ", ".join(outputs) + ");\n}\n")


# ------------------------------------------------------------------------------------------------ cuts and references
def live_after(ops, consts, outputs):
    """For each position i: the values computed by ops[..i] that are still needed afterwards."""
    last = {}
    for i, (_, _, args, _) in enumerate(ops):
        for _, vs in args:
            for v in vs:
                last[v] = i
    for o in outputs:
        last[o] = len(ops)
    live, res = {}, []
    for i, (_, _, args, outs) in enumerate(ops):
        for o in outs:
            if o.name in last:
                live[o.name] = o
        for n in [n for n in live if last[n] <= i]:
            if n not in outputs:
                del live[n]
        res.append(list(live.values()))
    return res


def pick_cuts(ops, consts, outputs):
    """Ends of the pieces the ladder tries, smallest first: the first convolution, then the places with the fewest live
    values near landmarks of the graph (before each downsampling convolution, the end of the image encoder, then
    quarters of what follows), then the whole program."""
    live = live_after(ops, consts, outputs)
    n = len(ops)
    first_conv = next(i for i, o in enumerate(ops) if o[0] == "conv")
    down = [i for i, (t, _, args, _) in enumerate(ops)
            if t == "conv" and consts[dict(args)["strides"][0]]["items"][0] == 2]
    pooled = [i for i, (t, _, args, _) in enumerate(ops)
              if t == "reduce_mean" and list(consts[dict(args)["axes"][0]]["items"]) in ([2, 3], [-2, -1])]
    enc_end = pooled[-1] if pooled else n // 2
    first_attn = next((i for i, o in enumerate(ops) if o[0] == "softmax" and i > enc_end), None)

    def best(lo, hi):
        lo, hi = max(lo, first_conv), min(hi, n - 2)
        return min(range(lo, hi + 1), key=lambda i: (sum(int(np.prod(v.shape)) > 0 for v in live[i]), -i)) if hi >= lo else None

    cuts = [(first_conv, "first convolution")]
    for k, d in enumerate(down[1:], 1):
        cuts.append((best(d - 12, d - 1), f"before downsampling conv {k + 1}"))
    cuts.append((best(enc_end, enc_end + 6), "end of image encoder"))
    rest = n - 1 - enc_end
    if first_attn:
        cuts.append((best(first_attn - 4, first_attn + 12), "first attention block"))
    for q, label in ((0.5, "half of the temporal part"), (0.8, "four fifths of the temporal part")):
        m = enc_end + int(rest * q)
        cuts.append((best(m - 10, m + 10), label))
    out, prev = [], -1
    for i, label in sorted((c for c in cuts if c[0] is not None), key=lambda c: c[0]):
        if i - prev >= 4 or not out:
            out.append((i, label))
            prev = i
    out.append((n - 1, "whole program"))
    return out, live


def stack(frames, s):
    """The app's img_stack at step s: per camera the image 4 steps earlier and the newest one."""
    old = frames[s - 4] if s >= 4 else np.zeros_like(frames[0])
    return np.concatenate([old[0], frames[s][0], old[1], frames[s][1]]).astype(np.float32)[None]


def load_reference():
    z = np.load(os.path.join(ROOT, "reference", "driving_reference_fp32.npz"))
    return {k: z[k] for k in z.files}


def step_feeds(ref, s, state, desire=None):
    d = ref["desire"][s].copy() if desire is None else desire
    return {"img_stack": stack(ref["frames"], s), "desire": d, "traffic_convention": ref["traffic_convention"][s],
            "action_t": ref["action_t"][s], "state_desire_q": state["state_desire_q"], "state_feat_q": state["state_feat_q"]}


def zero_state():
    return {"state_desire_q": np.zeros((132, 1, 8), np.float32), "state_feat_q": np.zeros((128, 1, 512), np.float32)}


def run_steps(prog, ref, steps):
    """-> (outputs per step, recurrent state after them), starting from zero state."""
    state, outs = zero_state(), []
    for s in range(steps):
        r = prog.run(step_feeds(ref, s, state))
        outs.append(r["outputs"].ravel())
        state = {k: r["next_" + k] for k in state}
    return np.stack(outs), state


def sample_stride(n):
    s = max(1, n // GOLDEN_SAMPLES)
    return s if s % 2 else s + 1


# ------------------------------------------------------------------------------------------------ main
def build_variants(tmp):
    py = sys.executable
    av = os.path.join(ROOT, "experiments", "ane_variants")

    def run(*a):
        print("  $", " ".join(os.path.relpath(x, ROOT) if x.startswith(ROOT) else x for x in a[1:]))
        subprocess.run([py, "-I"] + list(a[1:]), check=True, cwd=ROOT)

    fp32, lean = os.path.join(tmp, "_fp32.onnx"), os.path.join(tmp, "_lean")
    run(py, os.path.join(ROOT, "scripts", "make_fp32.py"), os.path.join(ROOT, "models", "driving_supercombo.onnx"), fp32)
    run(py, os.path.join(ROOT, "scripts", "make_lean.py"), fp32, lean)
    run(py, os.path.join(av, "make_variants.py"), os.path.join(lean, "driving_supercombo_lean_fp32.onnx"), tmp, "base,A,ALL_DROPIN_noB")
    run(py, os.path.join(av, "convert_variants.py"), tmp, "A,ALL_DROPIN_noB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", help="directory with A.mlpackage and ALL_DROPIN_noB.mlpackage")
    ap.add_argument("--out", default=os.path.join(ROOT, "ios", "ANEPrograms"))
    ap.add_argument("--no-golden", action="store_true", help="skip the interpreter runs (no golden.bin, no checks)")
    a = ap.parse_args()
    tmp = None
    if not a.variants:
        tmp = tempfile.TemporaryDirectory()
        build_variants(tmp.name)
        a.variants = tmp.name
    os.makedirs(a.out, exist_ok=True)

    bparams, bops, bconsts, bouts, bw = load_package(BASE_PKG)
    base_index = index_base(bparams, bops, bconsts, bw)
    extra = {"data": bytearray(), "at": {}}
    ref = None if a.no_golden else load_reference()
    golden = bytearray()
    manifest = {"version": 1, "base_weights_bytes": len(bw), "golden_step": GOLDEN_STEP, "golden_desire": GOLDEN_DESIRE,
                "programs": []}

    for name, variant in PROGRAMS:
        pkg = BASE_PKG if variant is None else os.path.join(a.variants, variant + ".mlpackage")
        params, ops, consts, outputs, w = load_package(pkg)
        params, ops = to_io16(params, ops, consts)
        ops = lower_gathers(ops, consts)
        weights = Weights(bw, base_index, extra)
        text = emit(params, ops, consts, outputs, weights)
        open(os.path.join(a.out, name + ".mil"), "w").write(text)
        open(os.path.join(a.out, name + ".recipe"), "w").write(weights.recipe())
        cuts, live = pick_cuts(ops, consts, outputs)
        entry = {"name": name, "variant": variant or "base", "mil": name + ".mil", "recipe": name + ".recipe",
                 "weight_bytes": weights.total, "weight_bytes_from_extra": weights.from_extra, "ops": len(ops),
                 "cuts": [{"end": i + 1, "label": label} for i, label in cuts]}
        counts = {}
        for o in ops:
            counts[o[0]] = counts.get(o[0], 0) + 1
        print(f"{name}: {len(ops)} ops {dict(sorted(counts.items()))}")
        print(f"   weights {weights.total} bytes, {weights.from_extra} of them from extra.bin; mil {len(text)} bytes")

        if not a.no_golden:
            import milsim
            prog = milsim.Program(text, weights.build())
            outs, state = run_steps(prog, ref, GOLDEN_STEP)
            d = np.abs(outs - ref["outputs"][:GOLDEN_STEP])
            print(f"   interpreter vs float32 reference, {GOLDEN_STEP} steps: max {d.max():.3f} mean {d.mean():.5f}")
            assert d.mean() < 0.02 and d.max() < 3.0, "the program does not compute the model"
            desire = np.zeros(8, np.float32)
            desire[GOLDEN_DESIRE] = 1
            state = {k: v.astype(np.float16).astype(np.float32) for k, v in state.items()}
            feeds = step_feeds(ref, GOLDEN_STEP, state, desire)
            names = [v.name for i, _ in cuts for v in live[i]]
            vals = prog.run(feeds, keep=names)
            for c, (i, _) in zip(entry["cuts"], cuts):
                c["values"] = []
                for v in live[i]:
                    flat = vals[v.name].ravel()
                    st = sample_stride(flat.size)
                    sm = flat[::st][:GOLDEN_SAMPLES].astype("<f4")
                    c["values"].append({"name": v.name, "elements": int(flat.size), "stride": st, "offset": len(golden) // 4, "count": int(sm.size)})
                    golden += sm.tobytes()
            if name == PROGRAMS[0][0]:
                # the recurrent state at the golden step (fp16). The app builds the images and the other inputs itself.
                entry_in, blob = [], bytearray()
                for pname in ("state_desire_q", "state_feat_q"):
                    h = np.asarray(feeds[pname], np.float32).ravel().astype("<f2")
                    entry_in.append({"name": pname, "offset": len(blob) // 2, "count": int(h.size)})
                    blob += h.tobytes()
                manifest["golden_inputs"] = entry_in
                open(os.path.join(a.out, "golden_state.bin"), "wb").write(bytes(blob))
        manifest["programs"].append(entry)

    open(os.path.join(a.out, "extra.bin"), "wb").write(bytes(extra["data"]))
    if not a.no_golden:
        open(os.path.join(a.out, "golden.bin"), "wb").write(bytes(golden))
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"extra.bin {len(extra['data'])} bytes, golden.bin {len(golden)} bytes -> {a.out}")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
