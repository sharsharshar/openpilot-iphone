"""Verify variants with onnxruntime (float32, CPU) against the reference outputs of the original model.

Usage: python -I verify_variants.py <variants_dir> <names,comma,separated|all> [--steps N] [--real fixtures|<real_reference_fp32.npz>]
                                    [--fp16w] [--json out.json]

The app side is emulated exactly as the app would do it: a 5-frame history per camera builds `img_stack`; the recurrent state
(desire queue [qd,1,8], feature queue [qf,1,512]) is carried either by the model (lean interface: next_state_* outputs fed back)
or, for variants D / ALL / ..., by this script (it builds the model's `desire_q` / `feat_hist` inputs from its own rings and takes the
new feature row from outputs[:, feat_slice]). Queue lengths, the rows the model reads and the position of the feature row in `outputs`
are read from the lean graph (`<variants_dir>/base.onnx`) by layout.py, not hard-coded.
References: reference/driving_reference_fp32.npz (40 synthetic steps with a desire pulse) and, with --real fixtures, the 40 real road
frames fixtures/real_frames_u8.bin with the float32 outputs fixtures/real_outputs_f32.bin (traffic_convention [1,0], action_t [0.2,0.5],
no desire), or with --real <npz> a longer real reference.
--fp16w also runs every variant with all float32 weights rounded to the nearest float16 (activations stay float32): the float16
package-equivalent of precision_controls.py. Reports max and mean |outputs - reference| over all steps and outputs.
ONNXRUNTIME threads: env ORT_THREADS (default 2).
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)


class History:
    """Last 5 model images per camera as uint8; img_stack = [cam0 old, cam0 new, cam1 old, cam1 new] (see scripts/verify_lean.py)."""
    def __init__(self, frame_shape):
        self.q = np.zeros((5,) + tuple(frame_shape), np.uint8)               # frame_shape [cameras, channels, H, W] from the reference frames
    def push(self, frame):
        self.q[:-1] = self.q[1:].copy(); self.q[-1] = frame
    def stack(self):
        return np.concatenate([self.q[k, c] for c in range(self.q.shape[1]) for k in (0, 4)], axis=0)       # [cameras*2*channels,H,W] uint8


def precompute_stacks(frames):
    h = History(frames.shape[1:]); out = np.empty((len(frames), frames.shape[1] * 2 * frames.shape[2]) + tuple(frames.shape[3:]), np.uint8)
    for t in range(len(frames)):
        h.push(frames[t]); out[t] = h.stack()
    return out


def load_refs(real=None):
    """[(label, ref dict, stacks)] for the synthetic reference and, if `real` is given, the real one."""
    syn = np.load(os.path.join(ROOT, "reference", "driving_reference_fp32.npz"))
    syn = {k: syn[k] for k in ("frames", "desire", "traffic_convention", "action_t", "outputs")}
    data = [("synthetic", syn, precompute_stacks(syn["frames"]))]
    if real:
        if real == "fixtures":
            n = 40
            fr = np.fromfile(os.path.join(ROOT, "fixtures", "real_frames_u8.bin"), np.uint8).reshape(n, 2, 6, 128, 256)
            out = np.fromfile(os.path.join(ROOT, "fixtures", "real_outputs_f32.bin"), "<f4").reshape(n, -1)
            rr = {"frames": fr, "outputs": out, "desire": np.zeros((n, 8), np.float32),
                  "traffic_convention": np.tile(np.array([[1, 0]], np.float32), (n, 1, 1)), "action_t": np.tile(np.array([[0.2, 0.5]], np.float32), (n, 1, 1))}
        else:
            r = np.load(real); rr = {k: r[k] for k in ("frames", "desire", "traffic_convention", "action_t", "outputs")}
        data.append(("real", rr, precompute_stacks(rr["frames"])))
    return data


def run_variant(path, ref, stacks, steps, label, lay, predict=None, in_shapes=None, outs=None):
    """predict(feed) -> list of output arrays in graph-output order; default: onnxruntime float32 CPU on `path`.
    lay: layout.describe() of the lean model."""
    if predict is None:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2")); so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        in_shapes = {i.name: i.shape for i in sess.get_inputs()}
        outs = [o.name for o in sess.get_outputs()]
        predict = lambda feed: sess.run(outs, feed)
    lean_iface = "state_desire_q" in in_shapes
    qd, qf, dd, fd = lay["qd"], lay["qf"], lay["desire_dim"], lay["feat_dim"]
    fs, fe = lay["feat_slice"]
    G, grp, nh, st, h0 = lay["desire_groups"], lay["group"], lay["hist_rows"], lay["stride"], lay["hist_start"]
    dq = np.zeros((qd, 1, dd), np.float32); fq = np.zeros((qf, 1, fd), np.float32)
    diffs, means = [], []
    t0 = time.time()
    for t in range(steps):
        feed = {"img_stack": stacks[t][None].astype(np.float32), "traffic_convention": ref["traffic_convention"][t], "action_t": ref["action_t"][t]}
        desire = ref["desire"][t].astype(np.float32)
        if lean_iface:
            feed.update(desire=desire, state_desire_q=dq, state_feat_q=fq)
        else:
            nxt = np.concatenate([dq[1:], desire.reshape(1, 1, dd)], 0)                      # the queue after this step's desire is appended
            if list(in_shapes["desire_q"]) == [1, G, grp, dd]:
                feed["desire_q"] = nxt.reshape(1, G, grp, dd)
            else:
                assert list(in_shapes["desire_q"]) == [1, dd, grp, G], in_shapes["desire_q"]
                feed["desire_q"] = np.ascontiguousarray(nxt.reshape(G, grp, dd).transpose(2, 1, 0)).reshape(1, dd, grp, G)    # (c, k, g)
            rows = fq[h0:qf:st, 0, :]                                                        # [8,512]
            assert rows.shape[0] == nh
            if list(in_shapes["feat_hist"]) == [1, nh, fd]:
                feed["feat_hist"] = rows.reshape(1, nh, fd)
            else:
                assert list(in_shapes["feat_hist"]) == [1, fd, 1, nh]
                feed["feat_hist"] = np.ascontiguousarray(rows.T).reshape(1, fd, 1, nh)
        res = dict(zip(outs, predict(feed)))
        o = res["outputs"]
        if lean_iface:
            dq, fq = res["next_state_desire_q"], res["next_state_feat_q"]
        else:
            dq = nxt
            fq = np.concatenate([fq[1:], o[:, fs:fe].reshape(1, 1, fd)], 0)
        d = np.abs(o[0] - ref["outputs"][t])
        diffs.append(float(d.max())); means.append(float(d.mean()))
    d = np.array(diffs)
    r = {"steps": steps, "max_abs": float(d.max()), "mean_abs": float(np.mean(means)), "worst_step": int(d.argmax()),
         "seconds": round(time.time() - t0, 1), "per_step_max": [float(f"{x:.3e}") for x in d]}
    print(f"  {label:14s} steps {steps:4d}  max|d| {r['max_abs']:.3e} (step {r['worst_step']})  mean|d| {r['mean_abs']:.3e}  {r['seconds']}s", flush=True)
    return r


def fp16_weights(path, out):
    """Copy of an ONNX model with every float32 initializer of more than one element rounded to float16 and back."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    for i, t in enumerate(m.graph.initializer):
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32 and a.size > 1:
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(a.astype(np.float16).astype(np.float32), t.name))
    onnx.save(m, out)


def main():
    a = [x for x in sys.argv[1:]]
    def opt(k, default=None):
        if k in a:
            i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
        return default
    steps_lim = opt("--steps"); real = opt("--real"); jout = opt("--json")
    fp16w = "--fp16w" in a
    if fp16w:
        a.remove("--fp16w")
    vdir, names = a[0], a[1]
    names = sorted(f[:-5] for f in os.listdir(vdir) if f.endswith(".onnx") and not f.startswith("_")) if names == "all" else names.split(",")
    import onnx, layout as LAYOUT
    lay = LAYOUT.describe(onnx.load(os.path.join(vdir, "base.onnx")))
    data = load_refs(real)
    results = json.load(open(jout)) if jout and os.path.exists(jout) else {}
    for nm in names:
        path = nm if nm.endswith(".onnx") else os.path.join(vdir, nm + ".onnx")
        print(nm, flush=True)
        results[nm] = {}
        for label, ref, stacks in data:
            n = len(ref["outputs"]) if steps_lim is None else min(int(steps_lim), len(ref["outputs"]))
            results[nm][label] = run_variant(path, ref, stacks, n, label, lay)
        if fp16w:
            tmp = os.path.join(vdir, "_fp16w_tmp.onnx"); fp16_weights(path, tmp)
            for label, ref, stacks in data:
                n = len(ref["outputs"]) if steps_lim is None else min(int(steps_lim), len(ref["outputs"]))
                results[nm][label + "_fp16w"] = run_variant(tmp, ref, stacks, n, label + "_fp16w", lay)
            os.remove(tmp)
        if jout:
            json.dump(results, open(jout, "w"), indent=1)

if __name__ == "__main__":
    main()
