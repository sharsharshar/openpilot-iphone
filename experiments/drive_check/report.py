"""The text of report.md."""


def f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def completeness(c, rec):
    st = c["stats"]
    L = ["## 1. Is the recording complete", ""]
    L += ["**No problems found.**" if not c["problems"] else "**Problems:**", ""] + [f"- {p}" for p in c["problems"]] + ([""] if c["problems"] else [])
    L += [f"- note: {n}" for n in c["notes"]] + [""]
    rows = []
    for k in ("frames", "model", "imu", "gps", "calib"):
        s = st.get(k)
        if s and "hz" in s:
            rows.append([k, s["n"], f(s["seconds"], 1), f(s["hz"]), f(s["jitter_ms_rms"]), f(s["max_dt_s"], 3), s["gaps"], s["backwards"]])
    L += table(["stream", "lines", "seconds", "Hz", "jitter ms rms", "longest step s", "gaps", "backwards"], rows)
    n = st["frame_numbers"]
    L += [f"Frame numbers skipped: {n['missing']}; dropped_before total: {n['dropped_before_total']}."]
    if "model_run" in st:
        m = st["model_run"]
        L += [f"Model: {m['steps']} steps, {m['frames_not_run']} recorded frames not run; capture to result median {f(m['latency_ms_median'], 1)} ms, "
              f"99th percentile {f(m['latency_ms_p99'], 1)} ms; model call median {f(m['run_ms_median'], 1)} ms."]
    L += ["", "Gaps in frames (s since first frame: length s): " + (", ".join(f"{a:.1f}: {b:.3f}" for a, b in st.get("frames", {}).get("gap_list", [])) or "none"),
          "", "![timing](timing.png)", ""]
    return L


def calibration(est, sen, agree, consistency):
    L = ["## 2. Calibration", ""]
    if est is None:
        L += ["No calib.csv: the phone's calibration cannot be judged.", ""]
    else:
        L += [f"- Final status **{est['final_status']}**, {est['valid_blocks']} valid blocks. Converged: **{'yes' if est['converged'] else 'no'}**.",
              f"- Final roll / pitch / yaw: {' / '.join(f(x) for x in est['rpy_deg'])} deg (positive pitch: camera points down). Height {f(est['height_m'])} m.",
              f"- First calibrated after {f(est['first_calibrated_s'], 0)} s; resets: {est['resets']}; spread pitch / yaw {f(est['spread_deg'][0])} / {f(est['spread_deg'][1])} deg; "
              f"range over the last minute {' / '.join(f(x) for x in est['last_minute_range_deg'])} deg.",
              f"- Inside openpilot's accepted limits: {'yes' if est['within_limits'] else 'NO'}.", ""]
    if sen is None:
        L += ["No imu.csv: no independent check of the angles.", ""]
    else:
        L += [f"- **WARNING: {w}**" for w in sen["warnings"]]
        L += [f"- Gyro bias removed from: {sen['gyro_bias_from']}. GPS lag against the gyro: {f(sen['gps_lag']['lag_s'], 1)} s "
              f"(course rate correlation {f(sen['gps_lag']['corr'])})."]
        g, k, y = sen["gravity"], sen["gyro_turn"], sen["accel_yaw"]
        L += ["- Gravity: " + (f"roll {f(g['roll_deg'])}, pitch {f(g['pitch_deg'])} deg from {g['seconds']} s of steady driving or standing "
                               f"(road grade {f(g['road_grade_deg'])} deg from GPS altitude added back)." if g else "not enough steady time.")]
        L += ["- Gyro turn axis: " + (f"roll {f(k['roll_deg'])}, pitch {f(k['pitch_deg'])} deg from {k['seconds']} s of turning." if k else "not enough turning.")]
        L += ["- Yaw from accelerometer against GPS speed and gyro: " + (f"{f(y['yaw_deg'])} deg (std {f(y['std_deg'])}, gain {f(y['gain'])}, should be near 1) "
              f"from {y['seconds']} s of braking, accelerating or turning." if y else "not possible on this drive."), ""]
        if agree:
            L += table(["source", "axis", "calibration deg", "source deg", "difference deg"],
                       [[a["source"], a["axis"], f(a["calib"]), f(a["other"]) + (f" +/- {f(a['std'])}" if "std" in a else ""), f(a["diff"])] for a in agree])
        L += ["These angles come from the car's level and travel direction, not from the road in the picture. Expect about 1 deg of difference from road camber, "
              "suspension and, for yaw, accelerometer noise. A larger pitch or yaw difference is worth looking at. Roll is never corrected by the software.", ""]
    if consistency:
        L += [f"model.csv against the raw outputs parsed again by the C core: curvature max difference {consistency['curv_max']:.2e} 1/m, "
              f"acceleration {consistency['acc_max']:.2e} m/s^2 over {consistency['n']} steps.", ""]
    if est:
        L += ["![calibration](calibration.png)", ""]
    return L


def _rows(d, lat):
    rows = []
    for name, s in d.items():
        if s is None:
            rows.append([name, "-", "-", "-", "-", "-"] + (["-"] if lat else []))
            continue
        nd = 5 if lat else 3
        rows.append([name, f(s["seconds"], 0), f(s["mean_abs_diff"], nd), f(s["bias"], nd), f(s["corr"]), f(s["gain"])] + ([f(s["mean_abs_lat_accel_diff"])] if lat else []))
    return rows


def driving(r):
    L = ["## 3. What the model wanted against what the driver did", "",
         "**Open loop.** The model only watched. It never steered or braked, so the car was never where the model would have put it, and a difference is not "
         "by itself an error: the driver may have changed lane, turned at a junction or reacted to something late or early.", ""]
    if r is None:
        return L + ["No model.csv: nothing to compare.", ""]
    if not r["speed_seconds"]:
        return L + ["**No usable GPS speed: curvature and acceleration are not compared.** The speed in model.csv is not measured.", ""]
    if r["used_angles_off_fraction"] is not None and r["used_angles_off_fraction"] > 0.05:
        L += [f"**{r['used_angles_off_fraction']:.0%} of the model steps used warp angles more than 0.5 deg from the final calibration.** Those parts say less.", ""]
    if r["v_ego_minus_gps_speed"] is not None and r["v_ego_minus_gps_speed"] > 1.0:
        L += [f"**The speed given to the model in the app differs from GPS speed by {f(r['v_ego_minus_gps_speed'], 1)} m/s on average.** The curvature it showed "
              "and recorded was off; the comparison here uses GPS speed.", ""]
    for key, name in (("lag_lat", "Curvature"), ("lag_lon", "Acceleration")):
        x = r[key]
        L += [f"- {name}: " + (f"driver {f(x['lag_s'])} s behind the model (spread between quarters of the drive {f(x['spread_s'])} s), peak correlation {f(x['corr'])}."
                              if x["lag_s"] is not None else f"delay not estimable (best correlation {f(x['corr'])}): too little variation, or the two do not match.")]
    L += ["", "A negative delay means the driver acted first. It includes sensor delays; desired acceleration is already smoothed by 0.3 s in the app.", "",
          f"Compared only where there is a usable GPS speed ({f(r['speed_seconds'], 0)} s). The model's curvature is computed again with it, from {r['curvature_from']}.", "",
          "Delay removed below where it could be estimated. bias = model minus driver; gain = model / driver (least squares through zero).", "",
          "### Curvature (1/m, right positive), speed above 5 m/s", ""]
    head = ["", "seconds", "mean abs diff", "bias", "corr", "gain", "lat accel diff m/s^2"]
    L += table(head, _rows({"all": r["curvature_all"], "all, no delay removed": r["curvature_all_no_lag"], **r["curvature_by_speed"], **r["curvature_by_curve"]}, True))
    L += ["### Acceleration (m/s^2, from GPS speed)", ""]
    L += table(head[:6], _rows({"all": r["accel_all"], "all, no delay removed": r["accel_all_no_lag"], **r["accel_by_speed"], **r["accel_by_curve"]}, False))
    L += ["![curvature](curvature.png)", "![acceleration](acceleration.png)", "![scatter](scatter.png)", "![delay](delay.png)", "", "## 4. Moments that differ most", ""]
    for key, name, unit in (("worst_lateral", "Steering", "curvature"), ("worst_longitudinal", "Speed", "acceleration")):
        nd = 4 if key == "worst_lateral" else 2
        dk = "diff_lat_accel" if key == "worst_lateral" else "diff_accel"
        L += [f"### {name}", ""]
        if not r[key]:
            L += ["None above 0.3 m/s^2.", ""]
            continue
        L += table(["s since start", "video, at s", "frame", "speed m/s", f"model {unit}", f"driver {unit}", "difference m/s^2"],
                   [[f(x["t_s"], 1), f"{x['video']}, {x['at_s']:.1f}", x["frame"], f(x["speed"], 1), f(x["model"], nd), f(x["driver"], nd), f(x[dk])] for x in r[key]])
    return L
