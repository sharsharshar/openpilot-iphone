"""Check the Calibrator port (cal_common.py) against upstream calibrationd.py by RUNNING the upstream class.

Usage: CAL_CLIP_DIR=<clip dir with calibration/cal_log.pkl> python -I check_port_vs_upstream.py <upstream_dir> [results_dir ...]
  <upstream_dir> holds the files of one openpilot tag (the 1.0 study used v1.0: `git show v1.0:openpilot/<path>`):
      calibrationd.py, orientation.py, transformations.py, constants.py   (selfdrive/locationd/, common/transformations/, common/)
  results_dir ... (optional) directories with closed-loop replays (<clip>/calibration/results[_tag]), each with CAL_CLIP_DIR of its clip given as
      "<clip dir>::<results dir>"; the recorded model outputs (pose30) and vEgo of every clL_*.npz in them are fed to BOTH calibrators.
What it does (nothing is imported from openpilot; the stubs are at the top and only cover what the file needs to import):
  1. constants of the upstream file against the port (DEFAULTS, limits, init values),
  2. upstream's `main` publication rate (`sm.frame % 5`) read from the source text,
  3. synthetic sequences (the cases of upstream test_calibrationd.py, incl. the two spread resets) fed to both calibrators step by step,
  4. recorded sequences (real model outputs of the replays) fed to both calibrators step by step.
After every step the two are compared exactly: return value, rpy, smooth rpy, rpys of the current block, valid_blocks, idx, block_idx, status,
calib_spread, height, wide_from_device_euler, old_rpy_weight, calPerc. Prints the maximum differences (0 = identical).
"""
import os, sys, types, re, importlib.util, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

UP = sys.argv[1]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

# ---- stubs for what calibrationd.py imports (it needs a device and messaging to run main(); the Calibrator class does not)
def mod(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m
class Status: uncalibrated, calibrated, invalid, recalibrating = 0, 1, 2, 3          # cereal log.capnp ExtrinsicsCalibration.Status @0..@3
class _ExtrinsicsCalibration: pass
_ExtrinsicsCalibration.Status = Status
class _Log: ExtrinsicsCalibration = _ExtrinsicsCalibration
class _Msg:
    def __init__(self): self.extrinsicsCalibration = types.SimpleNamespace()
for n in ("openpilot", "openpilot.cereal", "openpilot.common", "openpilot.common.transformations", "opendbc", "opendbc.car"): mod(n)
sys.modules["openpilot.cereal"].log = _Log
mod("openpilot.cereal.messaging", new_message=lambda name: _Msg(), PubMaster=object, SubMaster=object, log_from_bytes=None)
sys.modules["openpilot.cereal"].messaging = sys.modules["openpilot.cereal.messaging"]
mod("opendbc.car.structs", car=types.SimpleNamespace(CarParams=object)); sys.modules["opendbc.car"].structs = sys.modules["opendbc.car.structs"]
class _Hw:
    dev = "tici"
    @classmethod
    def get_device_type(cls): return cls.dev
mod("openpilot.common.hardware", HARDWARE=_Hw)
class _Params:
    def get(self, *a, **k): return None
    def put(self, *a, **k): pass
mod("openpilot.common.params", Params=_Params)
mod("openpilot.common.realtime", config_realtime_process=lambda *a, **k: None)
mod("openpilot.common.swaglog", cloudlog=types.SimpleNamespace(exception=print))
const = load("openpilot.common.constants", f"{UP}/constants.py")
tr = load("openpilot.common.transformations.transformations", f"{UP}/transformations.py")
ori = load("openpilot.common.transformations.orientation", f"{UP}/orientation.py")
src = open(f"{UP}/calibrationd.py").read()

def load_upstream(device):
    _Hw.dev = device
    return load("upstream_calibrationd_" + device, f"{UP}/calibrationd.py")

import cal_common as cc
import capnp  # noqa  (calibrationd.py annotates with capnp.lib.capnp; installed in the project venv)

# ---- 1. constants
u = load_upstream("tici"); um = load_upstream("mici")
print("== 1. constants (upstream %s vs port cal_common.py)" % os.path.basename(UP.rstrip("/")))
rows = [("MIN_SPEED_FILTER", u.MIN_SPEED_FILTER, cc.DEFAULTS["MIN_SPEED_FILTER"]), ("MAX_VEL_ANGLE_STD", u.MAX_VEL_ANGLE_STD, cc.DEFAULTS["MAX_VEL_ANGLE_STD"]),
        ("MAX_YAW_RATE_FILTER", u.MAX_YAW_RATE_FILTER, cc.DEFAULTS["MAX_YAW_RATE_FILTER"]), ("MAX_HEIGHT_STD", u.MAX_HEIGHT_STD, cc.DEFAULTS["MAX_HEIGHT_STD"]),
        ("SMOOTH_CYCLES", u.SMOOTH_CYCLES, cc.DEFAULTS["SMOOTH_CYCLES"]), ("BLOCK_SIZE", u.BLOCK_SIZE, cc.DEFAULTS["BLOCK_SIZE"]), ("INPUTS_NEEDED", u.INPUTS_NEEDED, cc.DEFAULTS["INPUTS_NEEDED"]),
        ("INPUTS_WANTED", u.INPUTS_WANTED, cc.DEFAULTS["INPUTS_WANTED"]), ("MAX_ALLOWED_YAW_SPREAD", u.MAX_ALLOWED_YAW_SPREAD, cc.DEFAULTS["MAX_ALLOWED_YAW_SPREAD"]),
        ("MAX_ALLOWED_PITCH_SPREAD", u.MAX_ALLOWED_PITCH_SPREAD, cc.DEFAULTS["MAX_ALLOWED_PITCH_SPREAD"]), ("RPY_INIT", u.RPY_INIT, cc.RPY_INIT),
        ("WIDE_FROM_DEVICE_EULER_INIT", u.WIDE_FROM_DEVICE_EULER_INIT, cc.WIDE_FROM_DEVICE_EULER_INIT), ("HEIGHT_INIT", u.HEIGHT_INIT, cc.HEIGHT_INIT), ("YAW_LIMITS", u.YAW_LIMITS, cc.YAW_LIMITS),
        ("PITCH_LIMITS (not mici)", u.PITCH_LIMITS, cc.pitch_limits(False)), ("PITCH_LIMITS (mici)", um.PITCH_LIMITS, cc.pitch_limits(True)), ("MPH_TO_MS", const.CV.MPH_TO_MS, cc.MPH_TO_MS)]
for n, a, b in rows:
    d = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
    print("  %-30s upstream %-28s port %-28s |diff| %s" % (n, np.array2string(np.asarray(a), precision=17), np.array2string(np.asarray(b), precision=17), "0" if d == 0 else "%.3g" % d))

# ---- 2. publication rate
print("== 2. publication (source text of main())")
for ln in src.splitlines():
    if "sm.frame" in ln or "poll=" in ln or "send_data" in ln or "timeout" in ln: print("  upstream:", ln.strip())
print("  port (cal_common.replay): published angles = get_smooth_rpy() after the step, taken every publish_every =", 5, "steps (k % 5 == 0, k from 0)")

# ---- comparison machinery
def state(c, ret, v_ego):
    msg = c.get_msg(True).extrinsicsCalibration if hasattr(c, "get_msg") and not isinstance(c, cc.Calibrator) else None
    return dict(ret=np.full(3, np.nan) if ret is None else np.asarray(ret, float), rpy=np.asarray(c.rpy, float), smooth=np.asarray(c.get_smooth_rpy(), float),
                cur_block=np.asarray(c.rpys[c.block_idx], float), valid_blocks=float(c.valid_blocks), idx=float(c.idx), block_idx=float(c.block_idx), status=float(c.cal_status),
                spread=np.asarray(c.calib_spread, float), height=np.asarray(c.height, float), wide=np.asarray(c.wide_from_device_euler, float), oldw=float(c.old_rpy_weight),
                perc=float(msg.calPerc) if msg is not None else float(c.cal_perc()))
def compare(a, b, worst):
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        both_nan = np.isnan(x) & np.isnan(y)
        d = 0.0 if both_nan.all() else float(np.abs(np.where(both_nan, 0, x - y)).max())
        worst[k] = max(worst.get(k, 0.0), d)
def run_both(seq, device, rpy_init=None):
    """seq: iterable of (v_ego, trans, rot, wide, trans_std, rt, rt_std)"""
    U = load_upstream(device).Calibrator(param_put=False); P = cc.Calibrator(mici=(device == "mici"))
    worst = {}; n = 0; recal = 0
    for v, trans, rot, wide, tstd, rt, rtstd in seq:
        U.handle_v_ego(v); P.handle_v_ego(v)
        ru = U.handle_cam_odom(list(trans), list(rot), list(wide), list(tstd), list(rt), list(rtstd))
        rp = P.handle_cam_odom(list(trans), list(rot), list(wide), list(tstd), list(rt), list(rtstd))
        assert (ru is None) == (rp is None), "gating differs at step %d" % n
        compare(state(U, ru, v), state(P, rp, v), worst); n += 1; recal += int(U.cal_status == Status.recalibrating)
    return n, worst, recal
def fmt(worst): return "max |diff| per field: " + ", ".join("%s %.3g" % (k, v) for k, v in worst.items() if v > 0) if any(v > 0 for v in worst.values()) else "all compared fields identical (max |diff| 0)"

# ---- 3. synthetic sequences (cases of upstream test_calibrationd.py)
print("== 3. synthetic sequences (upstream test_calibrationd.py cases), compared after every step")
BS, NEED, WANT = u.BLOCK_SIZE, u.INPUTS_NEEDED, u.INPUTS_WANTED; V = u.MIN_SPEED_FILTER + 1
def seq_for(calib, cycles, speed=V, vego=V, yr=0.0, sstd=1e-3, hstd=1e-3):
    return [(vego, [speed, np.sin(calib[2]) * speed, -np.sin(calib[1]) * speed], [0.0, 0.0, yr], [0.0, 0.0, 0.0], [sstd] * 3, [0.0, 0.0, u.HEIGHT_INIT.item()], [hstd] * 3) for _ in range(cycles)]
cases = {
    "basics": seq_for([0, 0, 0], BS * (WANT + 1)),
    "low speed (model) then low speed (carState)": seq_for([0, 0, 0], BS * WANT, speed=V - 2) + seq_for([0, 0, 0], BS * WANT, vego=V - 2),
    "yaw rate at limit": seq_for([0, 0, 0], BS * WANT, yr=u.MAX_YAW_RATE_FILTER),
    "speed std reject": seq_for([0, 0, 0], BS * WANT, sstd=1e3),
    "height std reject": seq_for([0, 0, 0], BS * WANT, hstd=1e3),
    "no reset (0.9 x spread limits)": seq_for([0, 0, 0], BS * (NEED + 1)) + seq_for([0, u.MAX_ALLOWED_PITCH_SPREAD * 0.9, u.MAX_ALLOWED_YAW_SPREAD * 0.9], BS + 10),
    "reset on pitch spread (1.1 x)": seq_for([0, 0, 0], BS * (NEED + 1)) + seq_for([0, u.MAX_ALLOWED_PITCH_SPREAD * 1.1, 0.0], BS + 10),
    "reset on yaw spread (1.1 x)": seq_for([0, 0, 0], BS * (NEED + 1)) + seq_for([0, 0.0, u.MAX_ALLOWED_YAW_SPREAD * 1.1], BS + 10),
    "slow drift through 3 resets": sum([seq_for([0, 0.0, a], BS * 8) for a in (0.0, 0.03, 0.0, -0.03)], []),
}
for name, sq in cases.items():
    for dev in ("tici", "mici"):
        n, w, rc_ = run_both(sq, dev); print("  %-46s %-5s %5d steps (upstream status 'recalibrating' on %d of them): %s" % (name, dev, n, rc_, fmt(w)))

# ---- 4. recorded sequences
print("== 4. recorded sequences: the model outputs (pose, wide_from_device_euler, road_transform) and vEgo of the closed-loop replays")
for spec in sys.argv[2:]:
    clipdir, resdir = spec.split("::")
    import pickle
    V_EGO = np.load(f"{clipdir}/real_meta.npz")["v_ego"].astype(np.float64); lg = pickle.load(open(f"{clipdir}/log.pkl", "rb"))
    dev = "mici" if (lg["dev"] == "mici" or (lg["dev"] in ("unknown", None) and lg.get("init") == "mici")) else "tici"       # same rule as cal_common.MICI
    tot = 0; worst_all = {}; recal_tot = 0
    for p in sorted(glob.glob(f"{resdir}/clL_*.npz")):
        r = np.load(p); pose = r["pose30"].astype(np.float64)       # [steps, 30] = pose(12) wide(6) road_transform(12), the row slice P0:P1
        sq = []
        for k, row in enumerate(pose):
            pz, wd, rt = row[:12], row[12:18], row[18:30]
            sq.append((V_EGO[k % cc.NF], pz[:3], pz[3:6], wd[:3], np.exp(np.clip(pz[6:9], -np.inf, 11)), rt[:3], np.exp(np.clip(rt[6:9], -np.inf, 11))))
        n, w, rc_ = run_both(sq, dev); tot += n; recal_tot = locals().get('recal_tot', 0) + rc_
        for k, v in w.items(): worst_all[k] = max(worst_all.get(k, 0.0), v)
    print("  %-10s device %-5s %6d steps over %d runs (upstream 'recalibrating' on %d steps): %s" % (os.path.basename(clipdir.rstrip("/")), dev, tot, len(glob.glob(f"{resdir}/clL_*.npz")), recal_tot, fmt(worst_all)))
