"""One report about one drive recording. See README.md. Nothing is uploaded anywhere.
Usage: python drive_check.py <recording folder> [--out DIR] [--calib ROLL PITCH YAW] [--model-check] [--raw]"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recording, checks, calib, compare, plots, report
from signals import GPS, IMU, rot_from_euler

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def out_dir(folder, out):
    out = os.path.realpath(out or os.path.join(folder, "report"))
    rel = os.path.relpath(out, os.path.realpath(ROOT))
    if not rel.startswith("..") and "drives" not in rel.split(os.sep):
        raise recording.Bad(f"{out} is inside the repository and not under drives/: reports show where and how you drove, choose another --out")
    os.makedirs(out, exist_ok=True)
    return out


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in ("lags", "curve")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def analyse(folder, out=None, video=True, given_calib=None):
    """Sections 1 to 4. Returns (recording, output folder, summary dict, report lines)."""
    rec = recording.load(folder)
    out = out_dir(folder, out)
    t0 = float(rec["frames"]["t"][0])
    comp = checks.check(rec, video=video)
    plots.timing(rec, os.path.join(out, "timing.png"))
    gps = GPS(rec["gps"]) if rec["gps"] is not None else None
    gps = gps if gps and gps.good_fixes > 3 else None
    imu = IMU(rec["imu"], gps) if rec["imu"] is not None and rec["imu"].n > 300 else None
    est = calib.estimator(rec["calib"], t0) if rec["calib"] is not None else None
    sensors = calib.from_sensors(imu, gps) if imu else None
    agree = calib.agreement(est, sensors)
    if rec["calib"] is not None:
        plots.calibration(rec["calib"], sensors, t0, os.path.join(out, "calibration.png"))

    # angles that turn the gyro into the calibrated frame: given, else calibrated estimator, else gravity, else zero
    if given_calib is not None:
        rpy, rpy_from = np.radians(given_calib), "given on the command line"
    elif est and est["final_status"] == "calibrated":
        rpy, rpy_from = np.radians(est["rpy_deg"]), "the phone's final calibration"
    elif sensors and sensors["gravity"]:
        g = sensors["gravity"]
        rpy, rpy_from = np.radians([g["roll_deg"], g["pitch_deg"], 0]), "gravity (the phone did not end calibrated)"
    else:
        rpy, rpy_from = np.zeros(3), "zero (nothing better)"

    drive = series = None
    if rec["model"] is not None:
        glag = (sensors["gps_lag"]["lag_s"] or 0.0) if sensors else 0.0
        drive, series = compare.compare(rec, imu, gps, rpy, glag)
        if drive["speed_seconds"]:
            plots.timeseries(series, t0, "curvature", os.path.join(out, "curvature.png"))
            plots.timeseries(series, t0, "acceleration", os.path.join(out, "acceleration.png"))
            plots.scatter(series, os.path.join(out, "scatter.png"))
            plots.lags(drive["lag_lat"], drive["lag_lon"], os.path.join(out, "delay.png"))

    consistency = None
    if rec["model"] is not None and rec["outputs"] is not None:
        try:
            import core
            consistency = core.consistency(rec)
        except (OSError, ImportError, RuntimeError) as e:
            comp["notes"].append(f"C core not available, model.csv not rechecked against outputs.f32 ({e})")
        if consistency and (consistency["curv_max"] > 1e-4 or consistency["acc_max"] > 0.05):
            comp["problems"].append("model.csv does not follow from outputs.f32 and v_ego through the C core: records out of step, or a different parser")

    meta = rec["meta"]
    L = [f"# Drive check: {os.path.basename(os.path.abspath(folder))}", "",
         f"{meta.get('phone model', meta.get('phone_model', 'phone ?'))}, backend {meta.get('model_backend', meta.get('model backend', '?'))}. "
         f"Gyro turned into the calibrated frame with {rpy_from}.", ""]
    L += report.completeness(comp, rec) + report.calibration(est, sensors, agree, consistency) + report.driving(drive)
    summary = dict(completeness=comp, calibration=est, sensors=sensors, agreement=agree, consistency=consistency, driving=drive, rpy_used_deg=np.degrees(rpy).tolist())
    return rec, out, summary, L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("--out", help="where the report goes (default <folder>/report)")
    ap.add_argument("--calib", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"), help="degrees; replaces the recorded calibration")
    ap.add_argument("--no-video", action="store_true", help="do not count video frames with ffprobe")
    ap.add_argument("--model-check", action="store_true", help="run the model again on the video (slow)")
    ap.add_argument("--raw", action="store_true", help="develop raw bursts and compare model outputs")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "driving_supercombo.onnx"))
    ap.add_argument("--max-steps", type=int, help="--model-check: only the first N model steps")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if a.calib and not all(np.isfinite(a.calib) & (np.abs(a.calib) < 30)):
        print("drive_check: --calib is in degrees and below 30", file=sys.stderr)
        return 2
    try:
        rec, out, summary, L = analyse(a.folder, a.out, not a.no_video, a.calib)
        for flag, name in ((a.model_check, "offline"), (a.raw, "raw_dev")):
            if not flag:
                continue
            try:
                mod = __import__(name)
                summary[name], lines = mod.run(rec, out, a)
            except ImportError as e:
                summary[name], lines = None, [f"## {name}", "", f"Not run: {e}. Install what README.md lists.", ""]
            except (recording.Bad, RuntimeError, OSError, ValueError) as e:
                summary[name], lines = None, [f"## {name}", "", f"Not run: {e}", ""]
            L += lines
    except recording.Bad as e:
        print(f"drive_check: {e}", file=sys.stderr)
        return 2
    with open(os.path.join(out, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(clean(summary), fh, indent=1)
    c, est = summary["completeness"], summary["calibration"]
    print(f"{len(c['problems'])} problem(s)" + "".join(f"\n  - {p}" for p in c["problems"]))
    print("calibration: " + ("no calib.csv" if not est else f"{est['final_status']}, converged {est['converged']}, rpy deg {np.round(est['rpy_deg'], 2).tolist()}"))
    print(f"report: {os.path.join(out, 'report.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
