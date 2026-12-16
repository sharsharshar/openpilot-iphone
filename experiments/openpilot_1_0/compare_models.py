"""Run two openpilot driving ONNX models (old = ours, new = 1.0) with onnxruntime on the committed real-frame fixture
and compare the driving quantities.  Each model's own `output_slices` metadata is used (restricted unpickler).
python -I compare_models.py OLD.onnx NEW.onnx REPO_ROOT

Inputs per step (as fixtures/README.md and experiments/real_footage/build_reference.py): frames fixtures/real_frames_u8.bin
[40,2,6,128,256] uint8, desire zeros, traffic_convention [1,0], action_t [0.2,0.5], state from zeros, state carried.
v_ego is not in the fixture: fixed 15 m/s (what the app uses).  Oracle functions (get_action etc.) are the repo's copies of upstream.
"""
import sys, os, io, base64, pickle, json
import numpy as np, onnx, onnxruntime as ort
old_p, new_p, root = sys.argv[1:4]
sys.path.insert(0, os.path.join(root, "core", "tests", "oracle"))
import oracle                                           # repo copy of upstream drive_helpers / parser
from oracle_parser import Parser
from upstream_constants import ModelConstants, Plan

class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) == ("builtins", "slice"): return slice
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")
def slices(path):
    m = onnx.load(path, load_external_data=False)
    meta = {k.key: k.value for k in m.metadata_props}
    return U(io.BytesIO(base64.b64decode(meta["output_slices"]))).load()

frames = np.fromfile(os.path.join(root, "fixtures", "real_frames_u8.bin"), np.uint8).reshape(40, 2, 6, 128, 256)
ref32 = np.fromfile(os.path.join(root, "fixtures", "real_outputs_f32.bin"), np.float32).reshape(40, 2576)
V_EGO, LAT_T, LONG_T = 15.0, 0.2, 0.5
NP = {"tensor(uint8)": np.uint8, "tensor(float)": np.float32, "tensor(float16)": np.float16}

def run(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    ins = {i.name: (tuple(i.shape), NP[i.type]) for i in s.get_inputs()}
    outs = [o.name for o in s.get_outputs()]
    st_names = [n for n in ins if f"next_{n}" in outs]
    state = {n: np.zeros(ins[n][0], ins[n][1]) for n in st_names}
    raw = []
    for t in range(40):
        feed = dict(new_img=frames[t], desire=np.zeros(8, np.float32), traffic_convention=np.array([[1, 0]], np.float32),
                    action_t=np.array([[LAT_T, LONG_T]], np.float32), **state)
        res = dict(zip(outs, s.run(outs, feed)))
        raw.append(res["outputs"][0].astype(np.float32))
        state = {n: res[f"next_{n}"] for n in st_names}
    return np.stack(raw), ins

def quantities(raw, sl, use_action):
    q = {k: [] for k in ("curv", "acc", "x10", "y10", "v10", "lane", "lead")}
    prev = (0.0, 0.0)
    for r in raw:
        outs = {k: r[np.newaxis, s] .copy() for k, s in sl.items()}
        o = Parser().parse_outputs(outs)
        if use_action:   # modeld.get_action_from_model, 'action' branch (HEAD)
            acc = float(r[sl["action"]][1]); curv = float(r[sl["action"]][0]) / (max(2.5, V_EGO)) ** 2
            acc = oracle.smooth_value(acc, prev[1], oracle.LONG_SMOOTH_SECONDS)
            curv = oracle.smooth_value(curv, prev[0], oracle.LAT_SMOOTH_SECONDS)
        else:            # plan branch
            curv, acc, _ = oracle.get_action(o, prev, LAT_T, LONG_T, V_EGO)
        prev = (curv, acc)
        plan = o["plan"][0]
        q["curv"].append(curv); q["acc"].append(acc)
        q["x10"].append(plan[32, 0]); q["y10"].append(plan[32, 1]); q["v10"].append(plan[32, 3])
        q["lane"].append(o["lane_lines_prob"][0, 1::2]); q["lead"].append(o["lead_prob"][0, 0])
    return {k: np.array(v) for k, v in q.items()}

old_raw, old_in = run(old_p); new_raw, new_in = run(new_p)
old_sl, new_sl = slices(old_p), slices(new_p)
print("old inputs", old_in); print("new inputs", new_in)
print(f"old output shape {old_raw.shape}, new {new_raw.shape}; finite old {np.isfinite(old_raw).all()} new {np.isfinite(new_raw).all()}")
d = np.abs(old_raw - ref32)
print(f"sanity: old fp16 model in ORT vs committed fp32 reference outputs: worst {d.max():.4f}, mean {d.mean():.5f}")
qo = quantities(old_raw, old_sl, False)
qn_plan = quantities(new_raw, new_sl, False)
qn_act = quantities(new_raw, new_sl, True)
names = [("desired curvature (1/m)", "curv"), ("desired accel (m/s^2)", "acc"), ("plan x @10s (m)", "x10"), ("plan y @10s (m)", "y10"),
         ("plan v @10s (m/s)", "v10"), ("lane-line prob (4 lines, mean)", "lane"), ("lead prob", "lead")]
def table(qa, qb, sl, title):
    print(f"\n{title}  [steps {sl.start}..{sl.stop-1}]")
    print(f"{'quantity':34s} {'mean|d|':>10s} {'worst|d|':>10s}   {'old mean':>10s} {'new mean':>10s}")
    for n, k in names:
        a, b = qa[k][sl], qb[k][sl]; dd = np.abs(a - b)
        print(f"{n:34s} {dd.mean():10.5f} {dd.max():10.5f}   {a.mean():10.5f} {b.mean():10.5f}")
for sl in (slice(0, 40), slice(20, 40)):
    table(qo, qn_plan, sl, "old(plan branch) vs new(plan branch)")
    table(qo, qn_act, sl, "old(plan branch) vs new(action branch, what modeld 1.0 uses)")
# new model: how far its own action output is from its own plan-derived values
print("\nnew model, action branch vs plan branch (same model):")
for n, k in names[:2]:
    dd = np.abs(qn_act[k] - qn_plan[k]); print(f"  {n:30s} mean {dd.mean():.5f} worst {dd.max():.5f}")
print("new model raw action output [curv*v^2-ish, accel] first/last steps:", new_raw[0][new_sl['action']], new_raw[-1][new_sl['action']])
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_models_summary.npz"),
                    **{f"old_{k}": v for k, v in qo.items()}, **{f"newplan_{k}": v for k, v in qn_plan.items()}, **{f"newact_{k}": v for k, v in qn_act.items()})
