"""Sensitivity experiments (float16, GELU variants, weight compression) on the real-footage reference (and, when one exists for this
model, the synthetic reference), with raw output differences (same three numbers as the existing scripts) plus driving-relevant
differences. The variant builders are taken verbatim from experiments/gelu_sensitivity/gelu_variants.py and
experiments/weight_compression/quantize_study.py (their source text is exec'd up to the point where they start running).

Model: RF_MODEL (float32 ONNX), RF_MODEL_FP16 (float16 ONNX), RF_TAG (suffix of the reference and result files); see rf_common.py.
The state input shapes, the output slices and the driving quantities (`action` branch for openpilot 1.0, plan branch for v0.11.2; for a
model with `action` also the plan-formula curvature / acceleration) come from the model file.
Synthetic reference: $RF_SYNTH_REF (default reference/driving_reference_fp32.npz), used only if its outputs have this model's length.

Usage: python -I sensitivity.py {f16|gelu|quant} [threads]     -> writes $RF_SCRATCH/sens_<group>[_<tag>].json
       python -I sensitivity.py report                          -> prints markdown tables from the json files
Optional environment variable RF_SKIP: regular expression of variant labels not to run.
Slices of steps in the json: warm = steps 100..599, all = every step, turn = warm steps with |reference desired curvature| > 0.01 1/m,
other = the remaining warm steps (turn / other only when the clip has such steps).
"""
import os, sys, json, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
from rf_common import *      # noqa

FP32 = MODEL_FP32; FP16 = MODEL_FP16
LAYOUT = load_layout(FP32)
SYNTH = os.environ.get("RF_SYNTH_REF", f"{ROOT}/reference/driving_reference_fp32.npz")
WARM = 100; TURN_CURV = 0.01

def synth_ok():
    return os.path.exists(SYNTH) and np.load(SYNTH)["outputs"].shape[1] == LAYOUT["out_len"]

def refs():
    r = {"real": tagged("real_reference_fp32", ".npz")}
    if synth_ok(): r["synthetic"] = SYNTH
    return r

def run_bytes(model, ref, threads):
    return run_model(model, ref["frames"], ref["desire"], ref["traffic_convention"], ref["action_t"], threads)

def load_refs():
    R = {}
    for k, p in refs().items():
        r = load_ref(p); n = len(r["frames"])
        v = np.load(f"{SCRATCH}/real_meta.npz")["v_ego"] if k == "real" else np.full(n, 15.0)   # synthetic has no speed: 15 m/s
        R[k] = dict(ref=r, v=v, q=driving_quantities(r["outputs"], v, LAYOUT))
    return R

def step_slices(k, q, n):
    """named step selections; boolean masks for turn / other"""
    if k == "synthetic": return {"all": slice(None)}
    sl = {"all": slice(None), "warm": slice(WARM, None)}
    warm = np.arange(n) >= WARM; turn = warm & (np.abs(q["curv"]) > TURN_CURV)
    if turn.any(): sl["turn"] = turn
    if (warm & ~turn).any(): sl["other"] = warm & ~turn
    return sl

def evaluate(model, R, threads, label):
    out = {}
    for k, d in R.items():
        t0 = time.time(); y = run_bytes(model, d["ref"], threads); q = driving_quantities(y, d["v"], LAYOUT)
        n = len(y); sls = step_slices(k, d["q"], n)
        out[k] = {s: dict(raw=raw_diff(y, d["ref"]["outputs"], sl), drv=driving_diff(q, d["q"], sl), n=int(np.arange(n)[sl].size)) for s, sl in sls.items()}
        print(f"{label:48} {k:9} raw(all) worst {out[k]['all']['raw'][0]:.3f} mean {out[k]['all']['raw'][2]:.5f}  [{time.time() - t0:.0f}s]", flush=True)
    return out

def gelu_cases():
    src = open(f"{ROOT}/experiments/gelu_sensitivity/gelu_variants.py").read().split("xs = np.linspace")[0]
    sys.argv = [sys.argv[0], FP32, tagged("real_reference_fp32", ".npz")]; g = {}; exec(compile(src, "gelu_variants.py", "exec"), g)
    forms = g["FORMS"]; one = len(forms) == 1
    cases = [("tanh form (as shipped)" if one and "tanh" in forms else "exact erf form (as shipped)" if one else
              "as shipped (mixed forms: %s)" % ", ".join("%d %s" % (v, "erf" if k == "none" else k) for k, v in forms.items()), "asis", {})]
    if not (one and "tanh" in forms): cases.append(("tanh form, all nodes", "tanh", {}))
    cases += [("exact erf form", "exact", {}), ("x * sigmoid(1.702 x)", "sigmoid", {})]
    cases += [(f"piecewise linear, {K} segments", "pwl", {"segments": K}) for K in (8, 16, 32, 64)]
    return [(l, (lambda kind=kind, kw=kw: g["variant_model"](kind, **kw))) for l, kind, kw in cases]

def quant_cases():
    src = open(f"{ROOT}/experiments/weight_compression/quantize_study.py").read().split("def run(fn):")[0]
    sys.argv = [sys.argv[0], FP32, tagged("real_reference_fp32", ".npz")]; g = {}; exec(compile(src, "quantize_study.py", "exec"), g)
    base, used = g["base"], g["used_as_weight"]
    def build(fn):
        m = onnx.ModelProto(); m.CopyFrom(base)
        for i, init in enumerate(m.graph.initializer):
            if init.name in used and init.data_type == onnx.TensorProto.FLOAT:
                w = numpy_helper.to_array(init)
                if w.size < 1024: continue
                wq = fn(w, init.name) if getattr(fn, "needs_name", False) else fn(w)
                m.graph.initializer[i].CopyFrom(numpy_helper.from_array(wq.astype(np.float32), init.name))
        return m.SerializeToString()
    cs = [("float16 weights (what ships today)", g["fp16"]), ("8-bit linear, per output channel", g["int8_per_channel"]),
          ("8-bit linear, per output channel (by node type)", g["int8_per_channel_by_node"]), ("8-bit linear, per tensor", g["int8_per_tensor"]),
          ("8-bit lookup table (256 values per tensor)", g["palettize"](8)), ("6-bit lookup table (64 values)", g["palettize"](6)), ("4-bit lookup table (16 values)", g["palettize"](4))]
    return [(l, (lambda fn=fn: build(fn))) for l, fn in cs]

def report():
    C = {}
    for grp in ("f16", "gelu", "quant"):
        p = tagged(f"sens_{grp}", ".json")
        if os.path.exists(p): C[grp] = json.load(open(p))
    titles = {"f16": "Float16 model vs float32 reference", "gelu": "GELU variants (float32 model)", "quant": "Weight compression (float32 model, weights replaced)"}
    mets = METRICS + (METRICS_PLAN if LAYOUT["has_action"] else [])
    for grp, res in C.items():
        print(f"\n### {titles[grp]}: raw output differences (all {LAYOUT['out_len']} outputs)\n")
        print("| variant | real warm: worst / worst-step-mean / mean | real all steps | synthetic |\n|---|---|---|---|")
        f = lambda r: "%.3f / %.4f / %.5f" % tuple(r)
        for lab, d in res.items(): print(f"| {lab} | {f(d['real']['warm']['raw'])} | {f(d['real']['all']['raw'])} | {f(d['synthetic']['all']['raw']) if 'synthetic' in d else '-'} |")
        print(f"\n### {titles[grp]}: driving-relevant differences, mean / worst over steps (real = warm steps 100-599; synthetic = all, speed assumed 15 m/s)\n")
        hdr = "| variant | data | " + " | ".join(n for n, _ in mets) + " |"; print(hdr); print("|---|---|" + "---|" * len(mets))
        for lab, d in res.items():
            for k, s in (("real", "warm"), ("synthetic", "all")):
                if k in d: print(f"| {lab} | {k} | " + " | ".join("%.2g / %.2g" % tuple(d[k][s]["drv"][m]) for _, m in mets) + " |")

if __name__ == "__main__":
    grp = sys.argv[1]
    if grp == "report": report(); sys.exit()
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    cases = {"f16": lambda: [("float16 model (original ONNX)", lambda: FP16)], "gelu": gelu_cases, "quant": quant_cases}[grp]()
    out_path = tagged(f"sens_{grp}", ".json")
    R = load_refs(); res = {}
    skip = os.environ.get("RF_SKIP")        # regular expression: variants whose label matches are not run (to save time)
    for label, mk in cases:
        if skip and re.search(skip, label): print("skipped:", label); continue
        res[label] = evaluate(mk(), R, threads, label)
        json.dump(res, open(out_path, "w"), indent=1)
