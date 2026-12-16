"""Shared helpers for the real-footage experiments: paths, reference loading, driving-relevant metrics."""
import os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
# Working directory for the video, decoded frames and reference (about 2 GB). Git-ignored by default.
SCRATCH = os.environ.get("RF_SCRATCH", os.path.join(ROOT, "models", "real_footage"))
sys.path.insert(0, os.path.join(ROOT, "core", "tests", "oracle"))
import oracle                                   # noqa: E402
from upstream_constants import ModelConstants   # noqa: E402

IDX_2S = int(np.argmin(np.abs(np.array(ModelConstants.T_IDXS) - 2.0)))    # T_IDXS[14] = 1.91 s
IDX_10S = 32                                                              # T_IDXS[32] = 10 s
LAT_T, LONG_T = 0.2, 0.5

# ---- which model: all scripts take the float32 / float16 ONNX path from the environment (defaults = the model in models/).
#   RF_MODEL       float32 ONNX (default models/driving_supercombo_fp32.onnx, made by scripts/make_fp32.py)
#   RF_MODEL_FP16  the float16 ONNX the float16 experiment runs (default models/driving_supercombo.onnx)
#   RF_TAG         suffix for the files that depend on the model (reference outputs, sens_*.json): "" (default) or e.g. "old".
#                  Frames (model inputs) do not depend on the model; a tagged reference may store only the outputs and take the
#                  frames from real_reference_fp32.npz (build_reference.py with RF_FRAMES_FROM).
MODEL_FP32 = os.environ.get("RF_MODEL", os.path.join(ROOT, "models", "driving_supercombo_fp32.onnx"))
MODEL_FP16 = os.environ.get("RF_MODEL_FP16", os.path.join(ROOT, "models", "driving_supercombo.onnx"))
TAG = os.environ.get("RF_TAG", "")
def tagged(stem, ext):
    """file name in SCRATCH for something that depends on the model: stem + ('_' + TAG) + ext"""
    return os.path.join(SCRATCH, stem + ("_" + TAG if TAG else "") + ext)

# ---- layout of a model, read from the model itself
# Output slices of the openpilot models (name -> (start, end)). Fallback only for outputs given without a model (old callers):
# keyed by the output length; the real source is the ONNX metadata `output_slices` (load_layout).
_SLICES_OLD = dict(meta=(0, 55), desire_pred=(55, 87), pose=(87, 99), wide_from_device_euler=(99, 105), road_transform=(105, 117),
                   lane_lines=(117, 645), lane_lines_prob=(645, 653), road_edges=(653, 917), lead=(917, 1061), lead_prob=(1061, 1064),
                   hidden_state=(1064, 1576), plan=(1576, 2566), desire_state=(2566, 2574))   # v0.11.2 small model, 2576 outputs
_ONNX_T = {1: np.float32, 2: np.uint8, 10: np.float16}

def read_output_slices(onnx_path):
    """ONNX metadata `output_slices` -> {name: (start, stop)}. The value is a base64 pickle of {name: slice}: it is decoded with a
    restricted unpickler that can only build builtins.slice (same as core/tests/test_opcore.py), never a plain pickle.load."""
    import base64, io, pickle, onnx
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("builtins", "slice"): return slice
            raise pickle.UnpicklingError("blocked %s.%s" % (mod, name))
    m = onnx.load(onnx_path, load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    sl = U(io.BytesIO(base64.b64decode(meta["output_slices"]))).load()
    return {k: (v.start, v.stop) for k, v in sl.items()}

def load_layout(onnx_path):
    """dict(slices, out_len, inputs {name: (shape, dtype)}, state {input name: shape} (inputs that have a next_<name> output),
    has_action) of a model, from the model file."""
    import onnx
    m = onnx.load(onnx_path, load_external_data=False); g = m.graph
    shp = lambda t: [d.dim_value for d in t.type.tensor_type.shape.dim]
    inputs = {i.name: (shp(i), _ONNX_T[i.type.tensor_type.elem_type]) for i in g.input}
    outs = {o.name: shp(o) for o in g.output}
    sl = read_output_slices(onnx_path)
    return dict(slices=sl, out_len=outs["outputs"][1], inputs=inputs, state={k: inputs[k][0] for k in inputs if "next_" + k in outs},
                has_action="action" in sl)

def layout_for_width(width):
    if width == oracle.OUT_LEN: return dict(slices=dict(oracle.SLICES), out_len=width, has_action=True)
    if width == 2576: return dict(slices=dict(_SLICES_OLD), out_len=width, has_action=False)
    raise ValueError("unknown output length %d: pass layout=load_layout(model)" % width)

def parse_row(row, layout):
    """upstream Parser on the model's slices (as modeld does: every slice goes in; `action`, if present, stays the raw [1,4] slice)."""
    row = np.asarray(row, np.float32); assert row.shape == (layout["out_len"],), row.shape
    return oracle.Parser().parse_outputs({k: row[np.newaxis, a:b].copy() for k, (a, b) in layout["slices"].items()})

def driving_quantities(outputs, v_ego, layout=None):
    """outputs [N, out_len], v_ego [N] -> dict of per-step arrays, using the upstream parse + get_action_from_model (state carried like modeld).
    curv / acc: what modeld does with this model: the `action` branch (curvature = action[0] / max(2.5, v)^2, acceleration = action[1])
    if the model has an `action` output (openpilot 1.0), else the plan branch (v0.11.2 small model).
    curv_plan / acc_plan (only for models that have `action`): the plan branch applied to the same outputs (old formulas), as a
    like-for-like column with the old model. For a model without `action` they are not produced."""
    layout = layout or layout_for_width(outputs.shape[1])
    n = len(outputs); prev = (0.0, 0.0); prevp = (0.0, 0.0)
    keys = ["curv", "acc", "x2", "y2", "x10", "y10", "lane", "lead", "v0"] + (["curv_plan", "acc_plan"] if layout["has_action"] else [])
    q = {k: [] for k in keys}
    for i in range(n):
        o = parse_row(outputs[i], layout)
        c, a, _ = oracle.get_action(o, prev, LAT_T, LONG_T, float(v_ego[i])); prev = (c, a)
        if layout["has_action"]:
            cp, ap, _ = oracle.get_action({k: v for k, v in o.items() if k != "action"}, prevp, LAT_T, LONG_T, float(v_ego[i])); prevp = (cp, ap)
            q["curv_plan"].append(cp); q["acc_plan"].append(ap)
        plan = o["plan"][0]
        pos = plan[:, 0:3]
        q["curv"].append(c); q["acc"].append(a)
        q["x2"].append(pos[IDX_2S, 0]); q["y2"].append(pos[IDX_2S, 1])
        q["x10"].append(pos[IDX_10S, 0]); q["y10"].append(pos[IDX_10S, 1])
        q["lane"].append(o["lane_lines_prob"][0, 1::2]); q["lead"].append(o["lead_prob"][0, 0])
        q["v0"].append(plan[0, 3])    # Plan.VELOCITY x at t=0
    return {k: np.array(v) for k, v in q.items()}

def run_model(model, frames, desire, tc, at, threads=2, layout=None, session_options=None):
    """Run a model (path or serialized bytes) over the steps, state from zeros, state carried. Input shapes and dtypes come from the
    model. Returns float32 [N, out_len]."""
    import onnxruntime as ort
    so = session_options or ort.SessionOptions(); so.intra_op_num_threads = threads
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"]); outs = [o.name for o in sess.get_outputs()]
    T = {"tensor(uint8)": np.uint8, "tensor(float16)": np.float16, "tensor(float)": np.float32}
    st = {i.name: np.zeros(i.shape, T[i.type]) for i in sess.get_inputs() if "next_" + i.name in outs}
    res = []
    for t in range(len(frames)):
        o = dict(zip(outs, sess.run(outs, {"new_img": frames[t], "desire": desire[t], "traffic_convention": tc[t], "action_t": at[t], **st})))
        res.append(o["outputs"][0].astype(np.float32)); st = {k: o["next_" + k] for k in st}
    return np.stack(res)

METRICS = [("curvature (1/m)", "curv"), ("accel (m/s^2)", "acc"), ("plan x @1.9s (m)", "x2"), ("plan y @1.9s (m)", "y2"),
           ("plan x @10s (m)", "x10"), ("plan y @10s (m)", "y10"), ("lane-line prob", "lane"), ("lead prob", "lead")]
# only for models with an `action` output: the old (plan) formulas applied to the same outputs
METRICS_PLAN = [("curvature, plan formula (1/m)", "curv_plan"), ("accel, plan formula (m/s^2)", "acc_plan")]

def driving_diff(qa, qb, sl):
    """mean and worst |a-b| over steps in slice sl for each driving metric present in both."""
    r = {}
    for name, k in METRICS + METRICS_PLAN:
        if k in qa and k in qb:
            d = np.abs(qa[k][sl] - qb[k][sl]); r[k] = (float(d.mean()), float(d.max()))
    return r

def raw_diff(a, b, sl):
    d = np.abs(a[sl] - b[sl]); return float(d.max()), float(d.mean(1).max()), float(d.mean())

def load_ref(path):
    """reference npz -> dict(frames, desire, traffic_convention, action_t, outputs). A tagged reference may hold only the outputs
    (and desire etc.); the frames then come from real_reference_fp32.npz next to it."""
    d = np.load(path); r = {k: d[k] for k in ("desire", "traffic_convention", "action_t", "outputs")}
    r["frames"] = d["frames"] if "frames" in d.files else np.load(os.path.join(os.path.dirname(path), "real_reference_fp32.npz"))["frames"]
    return r

# ---- camera configuration (copy of openpilot common/transformations/camera.py DEVICE_CAMERAS, narrow/wide road cameras only)
# (width, height, narrow focal length, wide focal length); principal point is the frame centre.
_AR_OX = (1928, 1208, 2648.0, 567.0)
_OS = (2688 // 2, 1520 // 2, 1522.0 * 3 / 4, 567.0 / 4 * 3)
def camera_config(device, sensor, init_device="unknown"):
    """(width, height, f_narrow, f_wide, key) for the device type and sensor from the log, as openpilot's DEVICE_CAMERAS."""
    if sensor == "os04c10": return _OS + (("mici/tici/tizi", sensor),)
    if sensor in ("ar0231", "ox03c10"): return _AR_OX + (((device if device != "unknown" else init_device), sensor),)
    if sensor == "unknown" and (device in ("tici", "unknown") and init_device in ("tici", "unknown")): return _AR_OX + (("tici", "unknown"),)  # AR0231, field added later
    raise ValueError(f"no camera config for device {device!r} sensor {sensor!r}")

def intrinsics(w, h, f):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
