"""Old model next to new model, as multiples of each clip's own noise floor (mean |change| / mean |change| of ctl_noise1, same clip, same steps).
Usage: python -I compare_old_new.py NEW.json [RESULTS.md]
NEW.json: written by `more_report.py clip=dir ... --json NEW.json` for the openpilot 1.0 model (six clips).
The old model's multiples are read from the cross-clip tables of the "More clips" section of RESULTS.md (v0.11.2 model, printed there with 3 significant digits);
only the text before the heading "# openpilot 1.0 model" is read. Prints markdown: one table per metric (all warm steps, six clips; then turn steps for gm and ram),
cells "old -> new (action)", and for curvature / acceleration also the new model's plan-formula multiple."""
import sys, re, json, os
newp = sys.argv[1]; md = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULTS.md")
txt = open(md).read(); txt = txt.split("\n# openpilot 1.0 model")[0]
def parse(section_start, section_end):
    a = txt.index(section_start); b = txt.index(section_end, a + 10) if section_end else len(txt)
    sec = txt[a:b]; out = {}
    for blk in re.split(r"\n\*\*", sec)[1:]:
        head, _, rest = blk.partition("\n"); name = head.split("**")[0].strip()
        rows = [l for l in rest.split("\n") if l.startswith("|")]
        cols = [c.strip() for c in rows[0].strip("|").split("|")][1:]
        d = {}
        m = re.search(r"floor, absolute: (.*)\)", head)
        if m: d["_floor"] = {p.split()[0]: float(p.split()[1]) for p in m.group(1).split(", ")}      # floor as printed in the block header
        for l in rows[2:]:
            c = [x.strip() for x in l.strip("|").split("|")]
            if c[0].startswith("floor"): continue
            d[c[0]] = {cols[i]: float(c[i + 1]) for i in range(len(cols)) if c[i + 1] not in ("-", "")}
        out[name] = d
    return out
OLD_ALL = parse("### Cross-clip summary as multiples of each clip's noise floor, all warm steps", "### Signed change in curvature")
OLD_TURN = parse("### Cross-clip summary as multiples of the noise floor, turn steps only", "## Per-clip tables")
NEW = json.load(open(newp))
KEY = {"curv": "curvature 1/m", "acc": "desired accel m/s^2", "x10": "plan x @10s m", "y10": "plan y @10s m", "lane": "lane prob", "lead": "lead prob"}
CLIPS = ["original", "tesla", "gm", "toyota3", "ram", "hyundai2"]
CASES = [c for c in OLD_ALL["curvature 1/m"] if c != "_floor"]
g = lambda x: "%.3g" % x
def cell(k, case, clip, sub, old):
    o = old.get(case, {}).get(clip)
    n = NEW.get(clip, {}).get(case, {}).get(sub, {}).get(k)
    if n is None: return "-"
    s = "%s -> %s" % (g(o) if o is not None else "?", g(n[2]))
    if k in ("curv", "acc") and "%s_plan" % k in NEW[clip][case][sub]: s += " (plan %s)" % g(NEW[clip][case][sub]["%s_plan" % k][2])
    return s
print("Cells: old model -> new model (action branch)%s. Multiples of the clip's own ctl_noise1 mean change; same case, same steps." % ", with the new model's plan-formula multiple in brackets for curvature and acceleration")
for k, nm in KEY.items():
    print("\n**%s, all warm steps**\n\n| case | %s |\n|---|%s" % (nm, " | ".join(CLIPS), "---|" * len(CLIPS)))
    for case in CASES:
        if case == "ctl_noise1": continue
        print("| %s | %s |" % (case, " | ".join(cell(k, case, c, "all", OLD_ALL[nm]) for c in CLIPS)))
    print("\nnew-model floor (ctl_noise1 mean change, absolute): " + ", ".join("%s %s" % (c, g(NEW[c]["_floor"]["all"][k])) for c in CLIPS))
for k, nm in KEY.items():
    T = ["original", "gm", "ram"]
    print("\n**%s, turn steps (|reference curvature| > 0.01 1/m; each model's own reference)**\n\n| case | %s |\n|---|%s" % (nm, " | ".join(T), "---|" * len(T)))
    for case in CASES:
        if case == "ctl_noise1": continue
        print("| %s | %s |" % (case, " | ".join(cell(k, case, c, "turn", OLD_TURN[nm]) for c in T)))

# absolute mean change (all warm steps). Old: multiple x old floor, with the floor as printed in RESULTS.md (2 significant digits, so the old value is good to about 2 percent).
ABS = ["ctl_noise1", "cal_zero", "cal_yaw_+1", "cal_yaw_-1", "cal_pitch_+1", "cal_pitch_-1", "wide_lag2", "wide_frozen", "wide_grey", "narrow_frozen", "one_narrow", "one_wide", "ios_narrowsrc", "ios_narrowsrc_truef", "drop5_repeat", "drop2_skip", "img_down2"]
for k in ("curv", "acc"):
    nm = KEY[k]; print("\n**%s, mean |change| over warm steps, absolute: old (derived) -> new (action)**\n\n| case | %s |\n|---|%s" % (nm, " | ".join(CLIPS), "---|" * len(CLIPS)))
    for case in ABS:
        cells = []
        for c in CLIPS:
            nv = NEW[c][case]["all"][k][0]
            ov = OLD_ALL[nm]["_floor"][c] * (1 if case == "ctl_noise1" else OLD_ALL[nm][case][c])
            cells.append("%s -> %s" % (g(ov), g(nv)))
        print("| %s | %s |" % (case, " | ".join(cells)))
