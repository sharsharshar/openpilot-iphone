"""Make synthetic recordings with known values and check that drive_check finds them. Run: python test_drive_check.py [--clip fcamera.hevc]
Without --clip the parts that need the model or a video decoder are limited to what ffmpeg and a generated picture allow."""
import argparse, json, os, shutil, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive_check, make_synthetic, offline, raw_dev, recording
from signals import smooth

ap = argparse.ArgumentParser()
ap.add_argument("--clip")
args = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="drive_check_test_")


def near(got, want, tol, what):
    assert got is not None and abs(got - want) <= tol, f"{what}: got {got}, want {want} +- {tol}"
    print(f"  ok {what}: {got:.3f} (injected {want})")


def run(folder, *extra):
    assert drive_check.main([folder, *extra]) == 0
    with open(os.path.join(folder, "report", "summary.json")) as f:
        return json.load(f)


print("motion, delays, gap, cut lines")
a = os.path.join(tmp, "a")
rpy = (0.4, -1.8, 1.2)
make_synthetic.make(a, seconds=300, rpy_deg=rpy, lat_delay=0.4, lon_delay=0.7, gap=(100.0, 1.5))
s = run(a, "--no-video")
st = s["completeness"]["stats"]
assert st["frame_numbers"]["missing"] == 30 and st["frame_numbers"]["dropped_before_total"] == 30 and st["frames"]["gaps"] == 1
near(st["frames"]["max_dt_s"], 1.55, 0.02, "gap length s")
assert sum("cut line" in n for n in s["completeness"]["notes"]) == 5 and any("cut record" in n for n in s["completeness"]["notes"])
assert not any("unreadable" in p or "clock" in p for p in s["completeness"]["problems"])
assert s["calibration"]["converged"] and s["calibration"]["final_status"] == "calibrated"
sen = s["sensors"]
assert not sen["warnings"], sen["warnings"]
for key in ("gravity", "gyro_turn"):
    near(sen[key]["pitch_deg"], rpy[1], 0.25, key + " pitch deg")
    near(sen[key]["roll_deg"], rpy[0], 0.3, key + " roll deg")
near(sen["accel_yaw"]["yaw_deg"], rpy[2], 0.4, "accelerometer yaw deg")
near(sen["gps_lag"]["lag_s"], 0.5, 0.15, "GPS lag s")
near(s["driving"]["lag_lat"]["lag_s"], 0.4, 0.1, "curvature delay s")
near(s["driving"]["lag_lon"]["lag_s"], 0.7, 0.15, "acceleration delay s")
near(s["driving"]["curvature_all"]["gain"], 1.0, 0.05, "curvature gain")
near(s["driving"]["accel_all"]["gain"], 1.0, 0.08, "acceleration gain")
assert s["consistency"] is None or s["consistency"]["curv_max"] < 1e-5

print("clock and mounting faults")
b = os.path.join(tmp, "b")
make_synthetic.make(b, seconds=150, gap=None, cut=False)


def rewrite(folder, name, column, fn):
    p = os.path.join(folder, name)
    lines = open(p).read().split("\n")[:-1]
    i = lines[0].split(",").index(column)
    rows = [l.split(",") for l in lines[1:]]
    for r in rows:
        r[i] = f"{fn(float(r[i])):.6f}"
    open(p, "w").write("\n".join([lines[0]] + [",".join(r) for r in rows]) + "\n")


rewrite(b, "gps.csv", "t", lambda t: t + 1.7e9)
s = run(b, "--no-video")
assert any("gps.csv does not overlap" in p for p in s["completeness"]["problems"])
print("  ok a stream on another clock is reported")
for c in ("ax", "ay", "gx", "gy"):                           # USB port to the left: the phone turned 180 deg about its screen normal
    rewrite(b, "imu.csv", c, lambda x: -x)
s = run(b, "--no-video")
assert any("gravity points to" in w for w in s["sensors"]["warnings"])
print("  ok a turned phone is reported")

print("no usable GPS")
e = os.path.join(tmp, "e")
make_synthetic.make(e, seconds=120, gap=None, cut=False, outage=(0, 1e9))       # v_ego 15 throughout, gps.csv header only


def no_speed(folder, why):
    s = run(folder, "--no-video")
    c, d = s["completeness"], s["driving"]
    assert any(why in p for p in c["problems"]), c["problems"]
    assert any("no usable GPS speed anywhere" in p for p in c["problems"])
    assert not any("clock" in p for p in c["problems"]), c["problems"]
    assert d["speed_seconds"] == 0 and d["v_ego_minus_gps_speed"] is None
    assert d["curvature_all"] is None and d["accel_all"] is None and d["lag_lat"]["lag_s"] is None and d["lag_lon"]["lag_s"] is None
    assert not d["worst_lateral"] and not d["worst_longitudinal"]
    with open(os.path.join(folder, "report", "report.md")) as f:
        assert "No usable GPS speed: curvature and acceleration are not compared" in f.read()
    return s


def keep_lines(folder, name, n):
    p = os.path.join(folder, name)
    lines = open(p).read().split("\n")[:n]
    open(p, "w").write("\n".join(lines) + "\n")


keep_lines(e, "calib.csv", 2)
s = no_speed(e, "gps.csv (header only)")
assert any("never used a step" in n for n in s["completeness"]["notes"])
os.remove(os.path.join(e, "gps.csv"))
no_speed(e, "missing: gps.csv")
print("  ok no comparison and said so: header only and no gps.csv")
for name in ("imu.csv", "calib.csv", "model.csv"):
    keep_lines(e, name, 1)
    s = run(e, "--no-video")
    assert any(f"{name} (header only)" in p for p in s["completeness"]["problems"]), s["completeness"]["problems"]
assert s["driving"] is None
print("  ok header only files count as missing")

print("GPS lost for a stretch")
for kind in ("no fixes", "poor speed_acc"):
    f = os.path.join(tmp, "f " + kind)
    make_synthetic.make(f, seconds=300, gap=None, cut=False, outage=(100, 140) if kind == "no fixes" else None)
    if kind != "no fixes":
        rewrite(f, "gps.csv", "speed_acc", lambda x, n=iter(range(10 ** 6)): 2.0 if 100 <= next(n) < 140 else x)
    s = run(f, "--no-video")
    d = s["driving"]
    assert any("no usable GPS speed for" in p for p in s["completeness"]["problems"])
    near(s["completeness"]["stats"]["no_speed_fraction"], 41 / 300, 0.01, kind + ": share without speed")
    near(d["lag_lat"]["lag_s"], 0.4, 0.1, "curvature delay s")
    near(d["curvature_all"]["gain"], 1.0, 0.05, "curvature gain")
    near(d["accel_all"]["gain"], 1.0, 0.08, "acceleration gain")
    assert not any(101 < x["t_s"] < 139 for x in d["worst_lateral"] + d["worst_longitudinal"])


def braking(seconds):
    """stands 15 s, then every 25 s brakes at 2 m/s^2 from 20 to 9 into a curve and accelerates out at 1.2"""
    t = np.arange(0, seconds + 6, 0.01)
    q = (t - 60 + 12.5) % 25 - 12.5
    v = np.minimum(20.0, 9 + np.where(q < 0, -2.0, 1.2) * q)
    v = np.where(t < 47.5, np.clip((t - 15) * 1.5, 0, 20), v)
    v = smooth(t, v, 1.0)
    k = sum((-1) ** i * 0.015 * np.exp(-((t - c) / 2.0) ** 2) for i, c in enumerate(np.arange(60, seconds, 25.0)))
    return t, v, k, np.gradient(v, t)


print("braking into curves, speed from the last 1 Hz fix")
for lag in (0.0, 0.5):
    g = os.path.join(tmp, f"g{lag}")
    make_synthetic.make(g, seconds=300, lat_delay=0.3, gap=None, cut=False, profile=braking, gps_lag=lag)
    for source in ("outputs.f32", "model.csv, rescaled"):
        if source != "outputs.f32":
            os.remove(os.path.join(g, "outputs.f32"))
        s = run(g, "--no-video")
        d = s["driving"]
        assert d["curvature_from"] == source, d["curvature_from"]
        assert source != "outputs.f32" or s["consistency"]["curv_max"] < 1e-5
        near(d["lag_lat"]["lag_s"], 0.3, 0.06, f"GPS lag {lag}, {source}: curvature delay s")
        near(d["curvature_all"]["gain"], 1.0, 0.02, "curvature gain")
        near(d["curvature_by_curve"]["tight (> 0.01)"]["gain"], 1.0, 0.03, "gain in tight curves")
        assert not d["worst_lateral"], d["worst_lateral"][:2]

print("nonsense input")
bad = os.path.join(tmp, "bad")
os.makedirs(bad)
for content, frames in ((None, None), ("not json", None), ('{"version": 7}', None), ('{"version": 1}', None), ('{"version": 1}', "a,b\n1,2\n"),
                        ('{"version": 1}', "\x00\x01\x02"), ('{"version": 1}', ",".join(recording.COLUMNS["frames.csv"]) + "\n" + "x," * 11 + "\n")):
    for name, text in (("meta.json", content), ("frames.csv", frames)):
        p = os.path.join(bad, name)
        if os.path.exists(p):
            os.remove(p)
        if text is not None:
            open(p, "w").write(text)
    assert drive_check.main([bad]) == 2
assert drive_check.main([os.path.join(tmp, "nothing")]) == 2
assert drive_check.main([a, "--out", os.path.join(drive_check.ROOT, "experiments", "x")]) == 2
print("  ok refused politely")

if shutil.which("ffmpeg"):
    print("raw development")
    c = os.path.join(tmp, "c")
    make_synthetic.make(c, seconds=20, gap=None, cut=False, video="pattern", raw=True)
    s = run(c)
    assert not any("video" in p for p in s["completeness"]["problems"]), s["completeness"]["problems"]
    assert s["completeness"]["stats"]["segments"]["0"]["video_frames"] == s["completeness"]["stats"]["frames"]["n"]
    rec = recording.load(c)
    v = offline.Video(rec)
    frame = int(np.flatnonzero(rec["frames"]["frame"] == int(open(os.path.join(c, "raw", "burst_000", "raw.csv")).read().split("\n")[1].split(",")[1]))[0])
    y = v.read(0, frame)[:v.w * v.h].reshape(v.h, v.w).astype(np.float32)
    v.close()
    assert np.array_equal(y, make_synthetic.pattern(frame)[:v.w * v.h].reshape(v.h, v.w)), "video values changed on the way"
    print("  ok video luma read back unchanged")
    rgb, info = raw_dev.read_dng(os.path.join(c, "raw", "burst_000", "0.dng"))
    scale, tx, ty, score = raw_dev.align(rgb.mean(-1), y)
    near(scale, make_synthetic.RAW_SCALE, 0.005, "raw scale")
    near(tx + scale * v.w / 2, make_synthetic.RAW_TX + make_synthetic.RAW_SCALE * v.w / 2, 2, "raw position of the picture centre, x")
    near(ty + scale * v.h / 2, make_synthetic.RAW_TY + make_synthetic.RAW_SCALE * v.h / 2, 2, "raw position of the picture centre, y")
    img = raw_dev.develop(raw_dev.sample(rgb, scale, tx, ty, v.w, v.h), info, "plain")
    near(float(np.abs(raw_dev.to_nv12(img, "plain")[:v.w * v.h].reshape(v.h, v.w) - y).mean()), 0.0, 4.0, "plain development against the video, grey levels")

if args.clip:
    print("model run again on a recording made from a clip")
    d = os.path.join(tmp, "d")
    make_synthetic.make(d, seconds=15, gap=None, cut=False, video="clip", clip=args.clip, raw=True)
    s = run(d, "--model-check", "--raw")
    near(s["offline"]["curvature"]["max"], 0.0, 1e-5, "offline curvature difference, lossless video")
    near(s["offline"]["acceleration"]["max"], 0.0, 1e-3, "offline acceleration difference")
    assert len(s["raw_dev"]["bursts"]) == 2
shutil.rmtree(tmp)
print("all passed")
