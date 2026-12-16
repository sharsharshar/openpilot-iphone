"""Collect verify.json, coreml.json, aneforge.json, variants.json (all in the variants dir) into markdown tables: summary.md.
Usage: python -I make_report.py <variants_dir>"""
import json, os, sys
vd = sys.argv[1]
L = lambda n: json.load(open(os.path.join(vd, n))) if os.path.exists(os.path.join(vd, n)) else {}
ver, cml, af, meta = L("verify.json"), L("coreml.json"), L("aneforge.json"), L("variants.json")
ORDER = ["base", "A", "A_old", "A_neg", "A_nopad", "B", "C", "C_W", "C_qk", "D", "E", "E_new", "E_fold", "ALL_DROPIN_noB", "ALL_DROPIN", "ALL_DROPIN_noB_W", "ALL_DROPIN_noB_qk", "ALL_noB", "ALL", "ALL_noB_W"]
order = [k for k in ORDER if k in cml or k in ver]
b = cml.get("base", {})

def iface(r):
    return (sorted((n, t, tuple(s)) for n, t, s in r["inputs"]), sorted((n, t, tuple(s)) for n, t, s in r["outputs"]))

f = lambda d, k="max_abs": f"{d[k]:.2e}" if d else "-"

# ---- table 1: numbers against the float32 reference
rows = ["| variant | ONNX nodes | max diff synthetic (fp32) | max diff real (fp32) | max diff synthetic (fp16 weights) | max diff real (fp16 weights) | mean diff real (fp16 weights) |", "|---|---|---|---|---|---|---|"]
for k in order:
    v = ver.get(k, {})
    rows.append(f"| {k} | {meta.get(k, {}).get('nodes', '-')} | {f(v.get('synthetic'))} | {f(v.get('real'))} | {f(v.get('synthetic_fp16w'))} | {f(v.get('real_fp16w'))} | {f(v.get('real_fp16w'), 'mean_abs')} |")
t1 = "\n".join(rows)

# ---- table 2: the converted Core ML program and the ANEForge import
rows = ["| variant | MIL ops total / without const | vs base (without const) | conv | linear | layer_norm | gelu | cast | gather | reshape+transpose+squeeze+expand_dims | ANEForge imports all outputs | ANEForge native / rejected (A13=A14=A15=A16) | drop-in for the app |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k in order:
    c, a = cml.get(k, {}), af.get(k, {})
    if "ops" in c:
        o = c["ops"]
        lay = sum(o.get(x, 0) for x in ("reshape", "transpose", "squeeze", "expand_dims"))
        tot = f"{c['total_ops']} / {c['non_const_ops']}"; vs = f"{c['non_const_ops'] - b['non_const_ops']:+d}" if b else "-"
        drop = "yes" if iface(c) == iface(b) else "no"
        cells = [o.get(x, 0) for x in ("conv", "linear", "layer_norm", "gelu", "cast", "gather")] + [lay]
    else:
        tot = vs = "-"; drop = "?"; cells = ["-"] * 7
    if a:
        out = a["outputs"].get("outputs", {})
        allok = all(e["import"] == "ok" for e in a["outputs"].values())
        if out.get("import") == "ok":
            ane = "yes" if allok else "outputs yes, other outputs no"
            nat = f"{out['A16']['native']} / {out['A16']['reject']}" if all(out[x]["native"] == out["A16"]["native"] for x in ("A13", "A14", "A15")) else " / ".join(f"{out[x]['native']}, {out[x]['reject']}" for x in ("A13", "A14", "A15", "A16"))
        else:
            ane = "no: " + out.get("import", "?")[:70]; nat = "-"
    else:
        ane = nat = "-"
    rows.append(f"| {k} | {tot} | {vs} | " + " | ".join(str(x) for x in cells) + f" | {ane} | {nat} | {drop} |")
t2 = "\n".join(rows)

# ---- table 3: node count after each rewrite step
lines = []
for k in order:
    steps = [l.strip() for l in meta.get(k, {}).get("log", []) if l.strip().startswith("after ")]
    if steps:
        lines.append(f"- {k}: " + "; ".join(steps))
t3 = "\n".join(lines)
txt = "Numbers against the float32 reference\n\n" + t1 + "\n\nConverted program and ANEForge\n\n" + t2 + "\n\nLive ONNX node count after each step\n\n" + t3 + "\n"
open(os.path.join(vd, "summary.md"), "w").write(txt)
print(txt)
