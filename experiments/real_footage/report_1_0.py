"""Markdown tables for the old-versus-new model study ("openpilot 1.0 model" section of RESULTS.md), from the files the other scripts
write in each clip directory: yardstick[_old].json (build_reference.py), floor[_old].json (noise_floor_check.py),
sens_{f16,gelu,quant}[_old].json (sensitivity.py). "new" = no tag (models/driving_supercombo_fp32.onnx, openpilot 1.0), "old" = tag old.
Usage: python -I report_1_0.py <scratch_root> clip [clip ...]      (clip directories <scratch_root>/clips/<clip>)
Every number is the mean (or worst) over the warm steps 100..599 of |perturbed - unperturbed| for the same model and the same clip.
"x floor" = that mean divided by the mean over the same steps for the +-1 grey level noise of the same model and clip.
"""
import sys, os, json
import numpy as np
root, clips = sys.argv[1], sys.argv[2:]
J = lambda c, stem, tag: (lambda p: json.load(open(p)) if os.path.exists(p) else None)(f"{root}/clips/{c}/{stem}{'_' + tag if tag else ''}.json")
TAGS = {"new": "", "old": "old"}
NAMES = dict(curv="curvature (1/m)", acc="accel (m/s^2)", curv_plan="curvature, plan formula (1/m)", acc_plan="accel, plan formula (m/s^2)", x2="plan x @1.9s (m)", y2="plan y @1.9s (m)",
             x10="plan x @10s (m)", y10="plan y @10s (m)", lane="lane-line prob", lead="lead prob", raw="raw output (all outputs)")
g2 = lambda v: "%.2g" % v
def val(r, m, which):       # r = {"raw": [worst, worst step mean, mean], "drv": {m: [mean, worst]}}
    return r["raw"][2] if (m == "raw" and which == 0) else r["raw"][0] if m == "raw" else r["drv"][m][which] if m in r["drv"] else None

def mkey(model, m):
    """metric key for a model: the old model has no `action`; its desired curvature / acceleration ARE the plan formula, so they are the old
    model's like-for-like column for curv_plan / acc_plan"""
    return m[:-5] if model == "old" and m in ("curv_plan", "acc_plan") else m

def band(x):
    return "at" if x <= 1.5 else "near" if x <= 3 else "above" if x <= 10 else "far above"

def floor_tables():
    print("\n#### Noise floor: mean / worst over the warm steps (100..599) of the change, new model vs old model, same clip\n")
    for key, title in (("noise1", "+-1 grey level of random noise on every input sample"), ("shift1", "every input shifted by 1 sample")):
        for m in ("curv", "acc", "x10", "y10", "lane", "lead", "raw", "curv_plan", "acc_plan"):
            rows = []
            for c in clips:
                f = {k: J(c, "floor", t) for k, t in TAGS.items()}
                if not f["new"] or not f["old"]: continue
                n, o = f["new"][key]["warm"], f["old"][key]["warm"]
                nv, ov = val(n, m, 0), val(o, mkey("old", m), 0)
                if nv is None: continue
                rows.append((c, nv, val(n, m, 1), ov, val(o, mkey("old", m), 1) if ov is not None else None))
            if not rows: continue
            print(f"\n**{NAMES[m]}, {title}**\n\n| clip | new mean | new worst | old mean | old worst | new / old (mean) |\n|---|---|---|---|---|---|")
            for c, nv, nw, ov, ow in rows:
                print(f"| {c} | {g2(nv)} | {g2(nw)} | {g2(ov) if ov is not None else '-'} | {g2(ow) if ow is not None else '-'} | {'%.2f' % (nv / ov) if ov else '-'} |")

def floor_compact(step="warm"):
    """one table per perturbation and per mean / worst: rows = clips, cells = new / old"""
    cols = [("curvature (1/m)", "curv"), ("accel (m/s^2)", "acc"), ("plan x @10s (m)", "x10"), ("plan y @10s (m)", "y10"), ("lane-line prob", "lane"), ("lead prob", "lead"), ("raw outputs", "raw")]
    for key, title in (("noise1", "+-1 grey level of random noise"), ("shift1", "1-sample horizontal shift")):
        for which, wn in ((0, "mean"), (1, "worst")):
            print(f"\n**{title}, {wn} over {step} steps; cells: new / old**\n")
            print("| clip (steps) | " + " | ".join(h for h, _ in cols) + " | new: curvature, plan formula | new: accel, plan formula |\n|---|" + "---|" * (len(cols) + 2))
            for c in clips:
                f = {k: J(c, "floor", t) for k, t in TAGS.items()}
                if not f["new"] or not f["old"] or step not in f["new"][key]: continue
                n, o = f["new"][key][step], f["old"][key][step]
                print(f"| {c} ({n['n']}) | " + " | ".join(f"{g2(val(n, m, which))} / {g2(val(o, m, which))}" for _, m in cols) + f" | {g2(val(n, 'curv_plan', which))} | {g2(val(n, 'acc_plan', which))} |")

def sens_tables(model, metrics, step="warm", which=0):
    tag = TAGS[model]; allv = {}
    for c in clips:
        fl = J(c, "floor", tag)
        for grp in ("f16", "gelu", "quant"):
            s = J(c, f"sens_{grp}", tag)
            if s:
                for v, r in s.items():
                    if "real" in r and step in r["real"] and fl and step in fl["noise1"]: allv.setdefault(v, {})[c] = (r["real"][step], fl["noise1"][step])
    for m in metrics:
        print(f"\n**{NAMES[m]}: {model} model, {'mean' if which == 0 else 'worst'} over {step} steps; cell = value (multiple of the +-1 grey level noise {'mean' if which == 0 else 'worst'} of the same clip and model, same steps)**\n")
        print("| variant | " + " | ".join(clips) + " |\n|---|" + "---|" * len(clips))
        for v, d in allv.items():
            if v.startswith("as shipped") or v.startswith("float16 weights") or v.endswith("(as shipped)"): continue    # 0 by construction (unchanged model / exact upcast)
            cells = []
            for c in clips:
                if c not in d: cells.append("-"); continue
                r, fl = d[c]; x = val(r, mkey(model, m), which); fm = val(fl, mkey(model, m), which)
                cells.append("-" if x is None or fm is None else "%s (%sx)" % (g2(x), g2(x / fm) if fm else "nan"))
            print(f"| {v} | " + " | ".join(cells) + " |")

def summary_table(step="warm", part=None):
    """one row per variant: multiple of the floor (mean over the warm steps / mean floor of the same clip and model) as median (min..max) over the clips.
    Columns: curvature and acceleration for the new model by the `action` branch, for the new model by the plan formula, and for the old model
    (plan formula); plan x @10s, lane-line probability, lead probability and the raw outputs for new and old."""
    data = {m_: {} for m_ in ("new", "old")}
    for model, tag in TAGS.items():
        for c in clips:
            fl = J(c, "floor", tag)
            for grp in ("f16", "gelu", "quant"):
                sj = J(c, f"sens_{grp}", tag)
                if sj and fl:
                    for v, r in sj.items():
                        if "real" in r and step in r["real"] and step in fl["noise1"]: data[model].setdefault(v, {})[c] = (r["real"][step], fl["noise1"][step])
    variants = [v for v in dict.fromkeys(list(data["new"]) + list(data["old"])) if not (v.startswith("as shipped") or v.startswith("float16 weights") or v.endswith("(as shipped)"))
                and max(len(data["new"].get(v, {})), len(data["old"].get(v, {}))) >= 3]      # variants run on fewer than 3 clips (8 and 16 segments: original clip only) are left out
    cols = [("curvature, new (action)", "new", "curv"), ("curvature, new (plan formula)", "new", "curv_plan"), ("curvature, old (plan formula)", "old", "curv"),
            ("accel, new (action)", "new", "acc"), ("accel, new (plan formula)", "new", "acc_plan"), ("accel, old (plan formula)", "old", "acc"),
            ("plan x @10s, new", "new", "x10"), ("plan x @10s, old", "old", "x10"), ("lane-line prob, new", "new", "lane"), ("lane-line prob, old", "old", "lane"),
            ("lead prob, new", "new", "lead"), ("lead prob, old", "old", "lead"), ("raw outputs, new", "new", "raw"), ("raw outputs, old", "old", "raw")]
    if part is not None: cols = cols[:6] if part == 0 else cols[6:]
    print("| variant | " + " | ".join(h for h, _, _ in cols) + " |\n|---|" + "---|" * len(cols))
    for v in variants:
        cells = []
        for h, model, m in cols:
            xs = [val(r, m, 0) / val(fl, m, 0) for c, (r, fl) in data[model].get(v, {}).items() if val(r, m, 0) is not None and val(fl, m, 0)]
            cells.append("-" if not xs else "%s (%s..%s)" % (g2(float(np.median(xs))), g2(min(xs)), g2(max(xs))))
        print(f"| {v} | " + " | ".join(cells) + " |")

def yardstick_tables():
    print("\n#### Yardstick: our model against the device's own logged modelV2 (warm steps, frames matched by frameId)\n")
    print("| clip | model | speed at t=0: mean abs diff (m/s) / corr | plan y @10s: mean abs diff (m) / corr | curvature: mean abs diff (1/m) / corr | accel: mean abs diff (m/s^2) / corr | inner lane probs (device vs ours) | lead prob corr |\n|---|---|---|---|---|---|---|---|")
    for c in clips:
        for model, tag in TAGS.items():
            y = J(c, "yardstick", tag)
            if not y: continue
            d = y["device"]; br = d.get("branches", {})
            def cc(kc, a, b):
                return "-" if kc not in br else "%.2g / %.3f" % (br[kc][a], br[kc][b]) if br[kc][b] == br[kc][b] else "%.2g / n.d." % br[kc][a]
            lab = lambda k: "" if not y["has_action"] else (" (action)" if k == "curv" else " (plan formula)")
            rows = [("curv", "acc")] + ([("curv_plan", "acc_plan")] if y["has_action"] else [])
            for kc, ka in rows:
                print(f"| {c} | {model}{lab(kc)} | {d['speed_mad']:.2f} / {d['speed_corr']:.3f} | {d['y10_mad']:.2f} / {d['y10_corr']:.3f} | {cc(kc, 'curv_mad', 'curv_corr')} | {cc(kc, 'acc_mad', 'acc_corr')} | {d['lane_inner_device'][0]:.2f}, {d['lane_inner_device'][1]:.2f} vs {d['lane_inner_ours'][0]:.2f}, {d['lane_inner_ours'][1]:.2f} | {d['lead_corr']:.2f} |")

def action_vs_plan():
    print("\n#### New model: action-derived against plan-derived desired curvature and acceleration (same outputs)\n")
    print("| clip | steps | n | curvature: mean abs diff / worst (1/m) | corr | mean abs value action / plan (1/m) | accel: mean abs diff / worst (m/s^2) | corr | mean signed action - plan (m/s^2) | mean abs value action / plan |\n|---|---|---|---|---|---|---|---|---|---|")
    for c in clips:
        y = J(c, "yardstick", "")
        if not y or "action_vs_plan" not in y: continue
        for s, r in y["action_vs_plan"].items():
            a, b = r["curv"], r["acc"]
            f = lambda x: "n.d." if x is None else "%.3f" % x
            print(f"| {c} | {s} | {a['n']} | {a['mean_abs']:.2g} / {a['worst']:.2g} | {f(a['corr'])} | {a['mean_abs_action']:.2g} / {a['mean_abs_plan']:.2g} | {b['mean_abs']:.3f} / {b['worst']:.3f} | {f(b['corr'])} | {b['mean_signed']:.3f} | {b['mean_abs_action']:.2f} / {b['mean_abs_plan']:.2f} |")

if __name__ == "__main__":
    what = os.environ.get("REPORT", "all").split(",")
    if "yard" in what or "all" in what: yardstick_tables(); action_vs_plan()
    if "floor" in what or "all" in what: floor_tables()
    if "floorc" in what:
        floor_compact(); [floor_compact(st) for st in ("turn", "other")]
    if "sens" in what or "all" in what:
        for model in ("new", "old"):
            sens_tables(model, ["raw", "curv", "acc", "curv_plan", "acc_plan", "x10", "y10", "lane", "lead"])
    if "summary" in what:
        print("\nSummary, all clips: median (min..max) over the clips of the multiple of the floor\n"); summary_table(part=0); print(); summary_table(part=1)
    if "worst" in what:
        for model in ("new", "old"): sens_tables(model, ["curv", "acc", "curv_plan", "acc_plan", "x10", "lane"], which=1)
    if "turn" in what:
        for model in ("new", "old"):
            for step in ("turn", "other"):
                sens_tables(model, ["curv", "acc", "curv_plan", "acc_plan", "x10", "lane"], step=step)
