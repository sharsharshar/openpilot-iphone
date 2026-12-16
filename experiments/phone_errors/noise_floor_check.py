"""Independent check of the noise floor: how far do the driving outputs move for input changes nobody could see?
Uses only the stored model inputs (no warp): +-1 grey level of random noise on every sample, and a 1-sample horizontal
shift of every channel (2 pixels at full resolution, about 0.13 degrees of yaw for the narrow view).
Usage: RF_SCRATCH=<dir with real_reference_fp32[_<tag>].npz, real_meta.npz> python noise_floor_check.py [threads]
Model: RF_MODEL (float32 ONNX, default models/driving_supercombo_fp32.onnx) and RF_TAG, as in experiments/real_footage/rf_common.py.
The state shapes, the output slices and the driving quantities (`action` branch for openpilot 1.0, plan branch for v0.11.2, and for a
model with `action` also the plan-formula curvature / acceleration) come from the model file. The noise draw is the same for every model
(seed 0 unless RF_NOISE_SEED is set; shape of the frames). Writes $RF_SCRATCH/floor[_<tag>].json: mean / worst |perturbed - unperturbed| per driving quantity over
warm steps (100..599), and over the turn steps (|unperturbed desired curvature| > 0.01 1/m) and the other warm steps separately.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "real_footage"))
import rf_common as rf

threads = int(sys.argv[1]) if len(sys.argv) > 1 else 2
layout = rf.load_layout(rf.MODEL_FP32)
d = rf.load_ref(rf.tagged("real_reference_fp32", ".npz"))
v_ego = np.load(os.path.join(rf.SCRATCH, "real_meta.npz"))["v_ego"]
run = lambda frames: rf.run_model(rf.MODEL_FP32, frames, d["desire"], d["traffic_convention"], d["action_t"], threads)

fr = d["frames"]; base = run(fr)
print("model", rf.MODEL_FP32, "| action output:", layout["has_action"])
print("baseline vs stored reference, max diff:", np.abs(base - d["outputs"]).max())
qb = rf.driving_quantities(base, v_ego, layout)
n = len(base); warm = np.arange(n) >= 100; turn = warm & (np.abs(qb["curv"]) > 0.01)
sls = {"warm": slice(100, None)}
if turn.any(): sls["turn"] = turn
if (warm & ~turn).any(): sls["other"] = warm & ~turn
SEED = int(os.environ.get("RF_NOISE_SEED", 0))      # 0 = the draw of the original study; other seeds only to see how much the floor itself varies
rng = np.random.default_rng(SEED)
cases = {"noise1": ("+-1 grey level random noise", np.clip(fr.astype(np.int16) + rng.integers(-1, 2, fr.shape, dtype=np.int8), 0, 255).astype(np.uint8)),
         "shift1": ("1-sample horizontal shift", np.roll(fr, 1, axis=-1))}
out = {}
for key, (name, f) in cases.items():
    y = run(f); q = rf.driving_quantities(y, v_ego, layout); print(name)
    for k in qb:
        a = np.abs(np.asarray(q[k], float) - np.asarray(qb[k], float))[100:]
        print("   %-6s mean %.6f worst %.6f" % (k, a.mean(), a.max()))
    out[key] = {s: dict(raw=rf.raw_diff(y, base, sl), drv=rf.driving_diff(q, qb, sl), n=int(np.arange(n)[sl].size)) for s, sl in sls.items()}
json.dump(out, open(rf.tagged("floor" + ("_seed%d" % SEED if SEED else ""), ".json"), "w"), indent=1)
