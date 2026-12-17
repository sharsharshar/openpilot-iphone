"""Markdown tables of the "openpilot 1.0 model" section of RESULTS.md, from the per-clip summaries of the new model (results/) and the old model (results_old/).
Usage: python -I report_1_0.py name=<clip dir> name=<clip dir> ...        (no cal_common import; reads <clip>/calibration/results[_old]/{summary,obs_check}.json
and <clip>/floor.json, floor_old.json of experiments/real_footage/noise_floor_check.py)
Old-model numbers that were NOT re-run in the 1.0 repeat (loop variant, block size 20, wrong starts, driving residuals) are quoted from the old sections of
RESULTS.md and come from the QUOTED dict below, labelled "quoted" in the output.
"""
import sys, os, json
import numpy as np
clips = [a.split("=", 1) for a in sys.argv[1:]]
names = [n for n, _ in clips]; D_ = dict(clips)
def J(n, stem, tag):
    p = f"{D_[n]}/calibration/results{'_' + tag if tag else ''}/{stem}.json"
    return json.load(open(p)) if os.path.exists(p) else None
def FL(n, tag):
    p = f"{D_[n]}/floor{'_' + tag if tag else ''}.json"
    return json.load(open(p)) if os.path.exists(p) else None
SUM = {t: {n: J(n, "summary", t) for n in names} for t in ("", "old")}
OBS = {t: {n: J(n, "obs_check", t) for n in names} for t in ("", "old")}
def f(x, p=2): return "-" if x is None else ("%." + str(p) + "f") % x
def g(x): return "-" if x is None else ("%.2g" % x)
def row(*c): print("| " + " | ".join(str(x) for x in c) + " |")
def hdr(*c): row(*c); row(*["---"] * len(c))
STATUS = {0: "uncalibrated", 1: "calibrated", 2: "invalid", 3: "recalibrating"}
OFFS = ["yaw+2", "yaw-2", "yaw+5", "yaw-5", "pitch+2", "pitch-2", "pitch+5", "pitch-5"]
STARTS = ["zero"] + OFFS
# quoted from the old sections of RESULTS.md (old model, same clips): loop variant settled error, worst wrong start (loop variant), driving diff / noise floor after settling
# (curvature / accel / plan x 10 s / plan y 10 s / lane prob), same for fixed zero calibration, first 'calibrated' in the loop variant, block size 20 within 0.5 deg.
QUOTED = {
    "original": dict(settled="0.04 / 0.12", worst="0.06 / 0.26", settled_ratio="2.8 / 2.1 / 2.3 / 1.9 / 1.3", zero_ratio="7.1 / 34.1 / 19.3 / 6.2 / 5.0", loop_cal="50 s (30 s)", s20="3.8 s (1.2 s valid)"),
    "tesla":    dict(settled="0.11 / 0.06", worst="0.14 / 0.19", settled_ratio="5.1 / 4.2 / 2.8 / 3.9 / 3.2", zero_ratio="116.9 / 24.4 / 15.5 / 6.7 / 11.1", loop_cal="41 s (30 s)", s20="1.3 s (1.1 s valid)"),
    "gm":       dict(settled="0.08 / 0.12", worst="0.19 / 0.67", settled_ratio="2.8 / 2.9 / 2.9 / 2.3 / 3.1", zero_ratio="13.2 / 13.8 / 14.5 / 8.9 / 12.5", loop_cal="100 s (30 s)", s20="6.3 s (1.2 s valid)"),
    "toyota3":  dict(settled="0.05 / 0.06", worst="0.06 / 0.10", settled_ratio="5.4 / 3.6 / 4.4 / 3.9 / 2.0", zero_ratio="25.4 / 27.0 / 23.5 / 10.5 / 5.0", loop_cal="39 s (30 s)", s20="1.1 s (1.1 s valid)"),
    "ram":      dict(settled="0.21 / 0.15", worst="0.20 / 0.22", settled_ratio="5.9 / 4.1 / 4.8 / 3.8 / 4.7", zero_ratio="18.9 / 17.2 / 17.1 / 21.7 / 14.9", loop_cal="41 s (30 s)", s20="1.3 s (1.1 s valid)"),
    "hyundai2": dict(settled="0.20 / 0.08", worst="0.34 / 3.50", settled_ratio="5.9 / 4.0 / 4.3 / 6.2 / 5.0", zero_ratio="16.9 / 19.3 / 8.0 / 8.3 / 11.6", loop_cal="34 s (30 s)", s20="1.3 s (1.1 s valid)"),
}
def tw(m, thr):
    v = m["stays_within"][str(thr)]
    return "never" if v is None else "%s s (%s s valid)" % (f(v["t_s"], 1), f(v["gated_s"], 1))
def errs(m): return "%s / %s" % tuple(f(x, 2) for x in m["final_used_err_deg_roll_pitch_yaw"][1:])
def pm(a): return "%s / %s" % (f(a[0], 2), f(a[1], 2))

print("### R0. The stored reference is reproduced exactly (max abs difference over all outputs x 600 steps, fixed logged angles, 1 onnxruntime thread, harness vs real_reference_fp32[_old].npz)")
hdr("clip", "new model (2580 outputs)", "old model (2576 outputs)", "closed loop with logged angles, last pass of a loop, vs reference (new model)")
for n in names:
    chk = SUM[""][n].get("reference_check_max_abs_diff_all_outputs_600_steps"); cho = SUM["old"][n].get("reference_check_max_abs_diff_all_outputs_600_steps") if SUM["old"][n] else None
    lc = SUM[""][n]["driving"].get("openL_logged last pass 100-599 vs reference"); rr = "-" if lc is None else "curv %s, acc %s, plan x10 %s, lane %s" % (g(lc["curv"][0]), g(lc["acc"][0]), g(lc["x10"][0]), g(lc["lane"][0]))
    row(n, g(chk) if chk is not None else "-", g(cho) if cho is not None else "-", rr)

print("\n### R1. Gating (logged-calibration reference run, one 600-step pass; new / old model)")
hdr("clip", "device / sensor", "logged calibration at frame 0: roll / pitch / yaw (deg)", "speed + yaw-rate gate met (of 600), new / old", "of those in steps 100-599, new / old", "...and trans-angle std < 0.25 deg (steps 100-599), new / old",
    "...and height std < exp(-3.5) (steps 100-599), new / old", "both std gates, whole clip, new / old", "median trans-angle std on gated steps 100-599 (deg), new / old", "median over all 600 frames (deg), new / old")
for n in names:
    a, b = OBS[""][n]["ours"], OBS["old"][n]["ours"] if OBS["old"][n] else None
    o = lambda k: "-" if b is None else b[k]
    row(n, f"{SUM[''][n]['device']}/{OBS[''][n]['init_device']} / {SUM[''][n]['sensor']}", " / ".join(f(v, 3) for v in SUM[""][n]["logged_rpy_deg"]),
        f"{a['gated_speed_and_yawrate']} / {o('gated_speed_and_yawrate')}", f"{a['gated_warm']} / {o('gated_warm')}", f"{a['gated_warm_angle_std_ok']} / {o('gated_warm_angle_std_ok')}",
        f"{a['gated_warm_height_std_ok']} / {o('gated_warm_height_std_ok')}", f"{a['also_std_certain']} / {o('also_std_certain')}",
        "%s / %s" % (f(a["angle_std_deg_median_gated_warm"], 3), "-" if b is None else f(b["angle_std_deg_median_gated_warm"], 3)), "%s / %s" % (f(a["trans_angle_std_deg_median"], 3), "-" if b is None else f(b["trans_angle_std_deg_median"], 3)))

print("\n### R2. Experiment 1: one observation versus the logged calibration (reference run, steps 100-599, gated frames; degrees; observation minus logged; new / old model)")
hdr("clip", "n gated", "pitch bias", "pitch std", "yaw bias", "yaw std", "block-of-100 means (pitch, yaw), new", "block-of-100 means, old", "all 500 frames (no gating): yaw std new / old", "model speed minus vEgo (m/s) new / old")
for n in names:
    a = OBS[""][n]["ours"]; b = OBS["old"][n]["ours"] if OBS["old"][n] else None
    def c2(k, p=3): return "%s / %s" % (f(a["gated"][k], p), "-" if b is None else f(b["gated"][k], p))
    bm = lambda x: "; ".join("(%s, %s)" % (f(v[0], 2), f(v[1], 2)) for v in x["block100_means_pitch_yaw_deg"]) or "none"
    row(n, "%d / %s" % (a["gated"]["n"], "-" if b is None else b["gated"]["n"]), c2("pitch_bias_deg"), c2("pitch_std_deg"), c2("yaw_bias_deg"), c2("yaw_std_deg"), bm(a), "-" if b is None else bm(b),
        "%s / %s" % (f(a["all_warm"]["yaw_std_deg"], 2), "-" if b is None else f(b["all_warm"]["yaw_std_deg"], 2)),
        "%s / %s" % (f(OBS[""][n]["model_speed_minus_vego_warm_mean"], 2), "-" if b is None else f(OBS["old"][n]["model_speed_minus_vego_warm_mean"], 2)))
print("\nHeight and wide-camera outputs (steps 100-599 means, new model / old model):")
hdr("clip", "model road_transform z (m), new / old", "logged height (m)", "model wide_from_device_euler pitch / yaw (deg), new / old", "logged wideFromDeviceEuler pitch / yaw (deg)")
for n in names:
    h = OBS[""][n]["height"]; w = OBS[""][n]["wide_from_device_euler_deg"]; ho = OBS["old"][n]["height"] if OBS["old"][n] else None; wo = OBS["old"][n]["wide_from_device_euler_deg"] if OBS["old"][n] else None
    row(n, "%s / %s" % (f(h["model_road_transform_z_warm_mean"], 3), "-" if ho is None else f(ho["model_road_transform_z_warm_mean"], 3)), f(h["logged_height_mean"], 3),
        "%s / %s ; %s / %s" % (f(w["model_warm_mean"][1], 2), f(w["model_warm_mean"][2], 2), "-" if wo is None else f(wo["model_warm_mean"][1], 2), "-" if wo is None else f(wo["model_warm_mean"][2], 2)),
        "-" if w["logged_mean"] is None else "%s / %s" % (f(w["logged_mean"][1], 2), f(w["logged_mean"][2], 2)))

print("\n### R3. Frame / sign check: fixed warp angles = logged + offset, no feedback (steps 100-599, gated frames, medians; degrees). new model, with the old model's fraction next to it")
hdr("clip", "offset in warp", "n gated (new)", "observed pitch / yaw of travel (new)", "corrected minus logged pitch / yaw (new)", "fraction of the offset removed, NEW", "fraction removed, OLD (re-run)", "observed (old)", "corrected minus logged (old)")
for n in names:
    for k in OFFS:
        v = SUM[""][n]["sign"].get(k); vo = SUM["old"][n]["sign"].get(k) if SUM["old"][n] else None
        if not v: continue
        row(n, k, v["n"], pm(v["obs_pitch_yaw_deg_median"]), pm(v["new_minus_logged_pitch_yaw_deg_median"]), f(v["fraction_of_offset_removed"], 3),
            "-" if not vo else f(vo["fraction_of_offset_removed"], 3), "-" if not vo else pm(vo["obs_pitch_yaw_deg_median"]), "-" if not vo else pm(vo["new_minus_logged_pitch_yaw_deg_median"]))
print("\nFixed zero warp, same quantities (new model / old model):")
hdr("clip", "start error pitch / yaw (zero minus logged)", "observed pitch / yaw (new)", "corrected minus logged (new)", "observed (old)", "corrected minus logged (old)")
for n in names:
    v = SUM[""][n]["sign"].get("zero"); vo = SUM["old"][n]["sign"].get("zero") if SUM["old"][n] else None
    if v: row(n, pm(v["start_err_deg_pitch_yaw"]), pm(v["obs_pitch_yaw_deg_median"]), pm(v["new_minus_logged_pitch_yaw_deg_median"]), "-" if not vo else pm(vo["obs_pitch_yaw_deg_median"]), "-" if not vo else pm(vo["new_minus_logged_pitch_yaw_deg_median"]))
print("\nNegative yaw offsets, new and old side by side (fraction of the offset removed by one observation / yaw error left after one observation, deg):")
hdr("clip", "yaw-2 new", "yaw-2 old", "yaw-5 new", "yaw-5 old", "yaw+2 new", "yaw+2 old", "yaw+5 new", "yaw+5 old")
for n in names:
    cells = []
    for k in ("yaw-2", "yaw-5", "yaw+2", "yaw+5"):
        for t in ("", "old"):
            v = SUM[t][n]["sign"].get(k) if SUM[t][n] else None
            cells.append("-" if not v else "%s / %s" % (f(v["fraction_of_offset_removed"], 2), f(v["new_minus_logged_pitch_yaw_deg_median"][1], 2)))
    row(n, *cells)

print("\n### R4. Experiment 2a: calibrationd's unmodified rules, one 30 s pass, start from zero (angle in use minus logged, pitch / yaw deg), NEW model; old model re-run next to it")
hdr("clip", "start error", "at 5 s", "10 s", "15 s", "20 s", "30 s", "gated samples", "valid blocks", "status at end (calPerc)", "seeded at step", "first applied estimate: step (s of clip)", "OLD: 30 s error", "OLD: valid blocks / seeded at / first applied")
for n in names:
    m = SUM[""][n]["runs"].get("cl1_zero"); mo = SUM["old"][n]["runs"].get("cl1_zero") if SUM["old"][n] else None
    if not m: continue
    ck = m["used_err_at_t_s_pitch_yaw"]
    row(n, pm(m["start_err_deg_pitch_yaw"]), *[pm(ck[t]) for t in ("5", "10", "15", "20", "30")], m["gated_total"], m["final_valid_blocks"], "%s (%d %%)" % (STATUS[m["final_status"]], m["final_cal_perc"]), m["seeded_at_step"],
        "never" if m["first_applied_step"] is None else "%d (%s)" % (m["first_applied_step"], f(m["first_applied_t_s"], 2)),
        "-" if not mo else pm(mo["used_err_at_t_s_pitch_yaw"]["30"]), "-" if not mo else "%d / %s / %s" % (mo["final_valid_blocks"], mo["seeded_at_step"], "never" if mo["first_applied_step"] is None else mo["first_applied_step"]))

print("\n### R5. Experiment 2b: VARIANT block size 20, one 30 s pass, start from zero (new model; old quoted)")
hdr("clip", "gated samples", "valid blocks at end", "status at end", "stays within 1.0 deg", "stays within 0.5 deg", "stays within 0.25 deg", "error at end, pitch / yaw (deg)", "first 'calibrated'", "old (quoted): within 0.5 deg")
for n in names:
    m = SUM[""][n]["runs"].get("cls_zero")
    if not m: continue
    fc = m["first_calibrated"]
    row(n, m["gated_total"], m["final_valid_blocks"], STATUS[m["final_status"]], tw(m, 1.0), tw(m, 0.5), tw(m, 0.25), errs(m), "never" if fc is None else "%s s (%s s valid)" % (f(fc["t_s"], 1), f(fc["gated_s"], 1)), QUOTED[n]["s20"])

print("\n### R6. Experiment 2c: VARIANT clip replayed in a loop (unmodified constants), start from zero (new model)")
hdr("clip", "passes", "gated samples per pass", "first 'calibrated' (replayed time, valid driving), new", "old (quoted)", "stays within 1.0 deg", "stays within 0.5 deg", "stays within 0.25 deg", "error at end, pitch / yaw (deg)", "last pass: mean |error| pitch / yaw (deg)", "last pass: max |error|")
for n in names:
    m = SUM[""][n]["runs"].get("clL_zero")
    if not m: continue
    fc = m["first_calibrated"]
    row(n, m["loops"], "/".join(str(x) for x in m["gated_per_pass"][:3]) + "..", "never" if fc is None else "%s s (%s s)" % (f(fc["t_s"], 0), f(fc["gated_s"], 0)), QUOTED[n]["loop_cal"], tw(m, 1.0), tw(m, 0.5), tw(m, 0.25), errs(m),
        pm(m["last_pass_100_599_used_err_abs_mean_pitch_yaw"]), pm(m["last_pass_100_599_used_err_max_abs_pitch_yaw"]))
print("\nAngle in use minus logged (pitch / yaw, deg) at checkpoints, loop variant from zero, new model:")
hdr("clip", "30 s", "60 s", "90 s", "120 s", "150 s", "180 s", "240 s")
for n in names:
    m = SUM[""][n]["runs"].get("clL_zero")
    if not m: continue
    ck = m["used_err_at_t_s_pitch_yaw"]; row(n, *[pm(ck[t]) if t in ck else "-" for t in ("30", "60", "90", "120", "150", "180", "240")])

print("\n### R7. Experiment 3: starts off by 2 and 5 degrees (VARIANT loop, unmodified constants), NEW model: start error -> error at end of run (pitch / yaw, deg); time the error stays below 0.5 deg")
hdr("clip", *STARTS)
for n in names:
    cells = []
    for s in STARTS:
        m = SUM[""][n]["runs"].get(f"clL_{s}")
        if not m: cells.append("-"); continue
        t5 = m["stays_within"]["0.5"]
        cells.append("%s/%s -> %s ; %s" % (f(m["start_err_deg_pitch_yaw"][0], 1), f(m["start_err_deg_pitch_yaw"][1], 1), errs(m), "never" if t5 is None else "%d s" % round(t5["t_s"])))
    row(n, *cells)
print("\nSame, last pass: mean |error| (pitch / yaw deg) over steps 100-599 of the last pass:")
hdr("clip", *STARTS)
for n in names:
    row(n, *[pm(SUM[""][n]["runs"][f"clL_{s}"]["last_pass_100_599_used_err_abs_mean_pitch_yaw"]) if f"clL_{s}" in SUM[""][n]["runs"] else "-" for s in STARTS])

print("\n### R8. Driving-output difference after settling versus the logged-calibration run, in multiples of the clip's own noise floor (NEW model; mean abs difference over steps 100-599)")
print("Floor = harness run `noise1` (+-1 grey level random noise on the reference frames, seed 1000+step); in brackets the same ratio with the floor of `real_footage` (floor.json, warm, seed 0). 'settled' = last pass of the clL run.\n")
K = [("curv", "curvature"), ("acc", "accel"), ("x10", "plan x 10 s"), ("y10", "plan y 10 s"), ("lane", "lane prob")]
def drv(n, key, k): d = SUM[""][n]["driving"].get(key); return None if d is None else d[k][0]
def floors(n):
    fl = FL(n, ""); return {k: (fl["noise1"]["warm"]["drv"][k][0] if fl else None) for k, _ in K}
hdr("clip", "case", *[h for _, h in K])
for n in names:
    fh = {k: drv(n, "noise1 vs reference, steps 100-599", k) for k, _ in K}; ff = floors(n)
    row(n, "floor, mean abs (harness / real_footage)", *["%s / %s" % (g(fh[k]), g(ff[k])) for k, _ in K])
    for lab, key in (("fixed zero calibration", "open_zero vs reference, steps 100-599"), ("loop from zero, settled", "clL_zero last pass 100-599 vs reference")):
        row("", lab + ": mean abs / x floor", *["%s / %s (%s)" % (g(drv(n, key, k)), f(drv(n, key, k) / fh[k], 1) if drv(n, key, k) is not None and fh[k] else "-", f(drv(n, key, k) / ff[k], 1) if drv(n, key, k) is not None and ff[k] else "-") for k, _ in K])
    row("", "old model, quoted: settled / fixed zero (x floor)", *["%s / %s" % (a, b) for a, b in zip(QUOTED[n]["settled_ratio"].split(" / "), QUOTED[n]["zero_ratio"].split(" / "))])
print("\nSettled residual (last pass of clL_<start>, x floor, curvature / accel) for every start, new model:")
hdr("clip", *STARTS)
for n in names:
    fh = {k: drv(n, "noise1 vs reference, steps 100-599", k) for k, _ in K}
    row(n, *[("%s / %s" % (f(drv(n, f"clL_{s} last pass 100-599 vs reference", "curv") / fh["curv"], 1), f(drv(n, f"clL_{s} last pass 100-599 vs reference", "acc") / fh["acc"], 1))) if drv(n, f"clL_{s} last pass 100-599 vs reference", "curv") is not None else "-" for s in STARTS])

print("\n### R9. Old versus new, per clip (start from zero; old numbers re-run where the old model was re-run in this repeat, else quoted from the old sections)")
hdr("clip", "obs. bias pitch / yaw (deg) new vs old", "obs. std pitch / yaw (deg) new vs old", "first applied estimate, one pass (s of clip) new vs old", "error at 30 s, one pass (pitch / yaw deg) new vs old",
    "settled error, loop (pitch / yaw deg) new vs old(q)", "worst final error over the 8 wrong starts, loop (pitch / yaw deg) new vs old(q)", "settled residual x floor (curv / acc / x10 / y10 / lane) new vs old(q)")
for n in names:
    a = OBS[""][n]["ours"]["gated"]; b = OBS["old"][n]["ours"]["gated"] if OBS["old"][n] else None
    m = SUM[""][n]["runs"].get("cl1_zero"); mo = SUM["old"][n]["runs"].get("cl1_zero") if SUM["old"][n] else None
    ml = SUM[""][n]["runs"].get("clL_zero")
    wr = np.array([[abs(SUM[""][n]["runs"][f"clL_{s}"]["final_used_err_deg_roll_pitch_yaw"][1]), abs(SUM[""][n]["runs"][f"clL_{s}"]["final_used_err_deg_roll_pitch_yaw"][2])] for s in OFFS if f"clL_{s}" in SUM[""][n]["runs"]])
    fh = {k: drv(n, "noise1 vs reference, steps 100-599", k) for k, _ in K}
    rat = " / ".join(f(drv(n, "clL_zero last pass 100-599 vs reference", k) / fh[k], 1) if drv(n, "clL_zero last pass 100-599 vs reference", k) is not None and fh[k] else "-" for k, _ in K)
    fa = lambda mm: "-" if not mm else ("never" if mm["first_applied_step"] is None else f(mm["first_applied_t_s"], 2))
    row(n, "%s / %s vs %s" % (f(a["pitch_bias_deg"], 3), f(a["yaw_bias_deg"], 3), "-" if not b else "%s / %s" % (f(b["pitch_bias_deg"], 3), f(b["yaw_bias_deg"], 3))),
        "%s / %s vs %s" % (f(a["pitch_std_deg"], 3), f(a["yaw_std_deg"], 3), "-" if not b else "%s / %s" % (f(b["pitch_std_deg"], 3), f(b["yaw_std_deg"], 3))),
        "%s vs %s" % (fa(m), fa(mo)), "%s vs %s" % (pm(m["used_err_at_t_s_pitch_yaw"]["30"]) if m else "-", pm(mo["used_err_at_t_s_pitch_yaw"]["30"]) if mo else "-"),
        "%s vs %s" % (pm(ml["last_pass_100_599_used_err_abs_mean_pitch_yaw"]) if ml else "-", QUOTED[n]["settled"]),
        "%s vs %s" % (pm(wr.max(0)) if len(wr) else "-", QUOTED[n]["worst"]), "%s vs %s" % (rat, QUOTED[n]["settled_ratio"]))

print("\n### R10. How much of a fixed yaw / pitch offset one observation removes, by size of the offset (fixed warp = logged + offset, no feedback, steps 100-599, gated frames, medians). Cell: fraction removed (corrected angle minus logged, deg). Both models, the same runs")
YAWS = ["yaw-5", "yaw-3", "yaw-2", "yaw-1", "yaw-0.5", "yaw+0.5", "yaw+1", "yaw+2", "yaw+3", "yaw+5"]; PITS = ["pitch-5", "pitch-2", "pitch-1", "pitch+1", "pitch+2", "pitch+5"]
for t, tl in (("", "NEW model"), ("old", "OLD model (re-run in this repeat)")):
    for lab, lst in (("yaw", YAWS), ("pitch", PITS)):
        print(f"\n{tl}, {lab} offsets:")
        hdr("clip", *lst)
        for n in names:
            cells = []
            for k in lst:
                v = SUM[t][n]["sign"].get(k) if SUM[t][n] else None
                cells.append("-" if not v else "%s (%s)" % (f(v["fraction_of_offset_removed"], 2), f(v["new_minus_logged_pitch_yaw_deg_median"][1 if lab == "yaw" else 0], 2)))
            row(n, *cells)

print("\n### R11. What the samples of the last pass vote for (loop variant, NEW model): mean over gated steps 100-599 of the last pass of (observation composed with the angles in use) minus logged, next to the mean error of the angles in use over the same steps (pitch / yaw, deg)")
hdr("clip", *STARTS)
for n in names:
    cells = []
    for s_ in STARTS:
        m = SUM[""][n]["runs"].get(f"clL_{s_}")
        cells.append("-" if not m or "last_pass_gated_vote_minus_logged_mean_pitch_yaw" not in m else "%s vs %s" % (pm(m["last_pass_gated_vote_minus_logged_mean_pitch_yaw"]), pm(m["last_pass_gated_used_err_mean_pitch_yaw"])))
    row(n, *cells)

if os.environ.get("CAL_PLOT"):
    from PIL import Image, ImageDraw
    Wd, Hd = 1100, 150 * len(names) + 50; im = Image.new("RGB", (Wd, Hd), "white"); dr = ImageDraw.Draw(im)
    dr.text((10, 5), "openpilot 1.0 model: angle in use minus logged calibration (deg), start from zero; blue = pitch, red = yaw; thick = loop variant (unmodified rules), thin = block size 20, 1 pass", fill="black")
    dr.text((10, 20), "grey band = +-0.5 deg; clipped at +-3.2 deg; x axis: replayed time, scale differs per clip (total in the right corner)", fill="black")
    for r, n in enumerate(names):
        y0 = 50 + 150 * r; x0 = 70; x1 = Wd - 20; ymid = y0 + 65; sc = 18.0
        dr.rectangle([x0, ymid - 0.5 * sc, x1, ymid + 0.5 * sc], fill=(232, 232, 232)); dr.line([x0, ymid, x1, ymid], fill=(140, 140, 140)); dr.text((5, y0 + 55), n, fill="black")
        runs = SUM[""][n]["runs"]; tl = runs["clL_zero"]["steps"] / 20 if "clL_zero" in runs else 30.0
        dr.text((x1 - 60, y0 + 2), "%d s" % tl, fill="black")
        for tag, w in (("cls_zero", 1), ("clL_zero", 2)):
            if tag not in runs: continue
            ser = np.array(runs[tag]["_series"])
            for c, col in ((0, (30, 90, 200)), (1, (200, 40, 40))):
                pts = [(x0 + (x1 - x0) * (i * 5 / 20) / tl, ymid - float(np.clip(ser[i, c], -3.2, 3.2)) * sc) for i in range(len(ser))]
                dr.line(pts, fill=col, width=w)
    im.save(os.environ["CAL_PLOT"], optimize=True)
    print("\nplot:", os.environ["CAL_PLOT"], os.path.getsize(os.environ["CAL_PLOT"]), "bytes")
