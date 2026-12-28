"""Checks of core/opcalib.c. Needs numpy (onnx for the slice check). run_tests.sh builds what it loads.

References, both run step by step beside the C code with every field compared:
  - the Python port in experiments/calibration/cal_common.py (always),
  - openpilot's own calibrationd.py class, when OPCALIB_UPSTREAM names a directory with v1.0's calibrationd.py,
    orientation.py, transformations.py and constants.py (the same files check_port_vs_upstream.py takes).
OPCALIB_CLIPS (optional): a directory of <clip>/calibration/results/clL_*.npz from experiments/calibration; the recorded
model outputs are replayed through the C parse and estimator and compared with the recorded trajectory."""
import contextlib, ctypes as C, glob, importlib.util, io, os, pickle, subprocess, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CORE = os.path.dirname(HERE); ROOT = os.path.dirname(CORE)
BUILD = os.path.join(HERE, "build")
FAILS = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""), flush=True)
    if not ok: FAILS.append(name)

D3 = C.c_double * 3
class Pose(C.Structure):
    _fields_ = [(n, D3) for n in ("trans", "trans_std", "rot", "wide", "road_trans", "road_std")]
class Calib(C.Structure):
    _fields_ = [("rpy", D3), ("spread", D3), ("height", C.c_double), ("wide", D3), ("status", C.c_int), ("valid_blocks", C.c_int),
                ("rpys", D3 * 50), ("wides", D3 * 50), ("heights", C.c_double * 50), ("old_rpy", D3), ("old_rpy_weight", C.c_double),
                ("idx", C.c_int), ("block_idx", C.c_int), ("seeded", C.c_int)]

lib = C.CDLL(os.path.join(BUILD, "libopcalib.so"))
P = C.POINTER
lib.opcalib_update.argtypes = [P(Calib), C.c_double, P(C.c_float), P(C.c_double)]
lib.opcalib_update_pose.argtypes = [P(Calib), C.c_double, P(Pose), P(C.c_double)]
lib.opcalib_parse.argtypes = [P(C.c_float), P(Pose)]
lib.opcalib_get_rpy.argtypes = [P(Calib), P(C.c_double)]
lib.opcalib_save.argtypes = [P(Calib), C.c_char_p, C.c_size_t]; lib.opcalib_save.restype = C.c_size_t
lib.opcalib_load.argtypes = [P(Calib), C.c_char_p]

def fresh():
    c = Calib(); lib.opcalib_reset(C.byref(c)); return c
def smooth(c):
    r = D3(); lib.opcalib_get_rpy(C.byref(c), r); return np.array(r)
def save(c):
    b = C.create_string_buffer(512); n = lib.opcalib_save(C.byref(c), b, 512); assert n; return b.value
def load(c, text): return lib.opcalib_load(C.byref(c), text)
def pose_of(s):
    return Pose(*(D3(*map(float, a)) for a in (s[1], s[4], s[2], s[3], s[5], s[6])))
def update(c, s, warp=None):            # s = (v_ego, trans, rot, wide, trans_std, road_trans, road_std)
    return lib.opcalib_update_pose(C.byref(c), float(s[0]), C.byref(pose_of(s)), None if warp is None else D3(*warp))
def update_raw(c, v_ego, row):
    return lib.opcalib_update(C.byref(c), float(v_ego), row.ctypes.data_as(P(C.c_float)), None)
def snapshot(c): return bytes(C.string_at(C.addressof(c), C.sizeof(c)))

# ------------------------------------------------------------------ references
def port_namespace():
    """The orientation helpers and the Calibrator of cal_common.py, without its clip loading."""
    src = open(os.path.join(ROOT, "experiments", "calibration", "cal_common.py")).read()
    part = src[src.index("# orientation helpers"):src.index("def observe(")]
    ns = {"np": np, "DEG": np.pi / 180}
    exec(compile(part, "cal_common.py", "exec"), ns)
    return ns
PORT = port_namespace()

def upstream_module(path):
    def mod(name, **kw):
        m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m
    def load_file(name, file):
        spec = importlib.util.spec_from_file_location(name, file); m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m; spec.loader.exec_module(m); return m
    class Status: uncalibrated, calibrated, invalid, recalibrating = 0, 1, 2, 3
    class Msg:
        def __init__(self): self.extrinsicsCalibration = types.SimpleNamespace()
        def to_bytes(self): return b"saved"
    class Event:
        saved = None
        @classmethod
        def from_bytes(cls, _): return contextlib.nullcontext(types.SimpleNamespace(extrinsicsCalibration=cls.saved))
    class Params:
        stored = None
        def get(self, *a, **k): return Params.stored
        def put(self, *a, **k): pass
    log = types.SimpleNamespace(ExtrinsicsCalibration=types.SimpleNamespace(Status=Status), Event=Event)
    for n in ("openpilot", "openpilot.common", "openpilot.common.transformations", "opendbc", "opendbc.car"): mod(n)
    messaging = mod("openpilot.cereal.messaging", new_message=lambda name: Msg(), PubMaster=object, SubMaster=object, log_from_bytes=None)
    mod("openpilot.cereal", log=log, messaging=messaging)
    mod("opendbc.car.structs", car=types.SimpleNamespace(CarParams=object))
    mod("openpilot.common.hardware", HARDWARE=types.SimpleNamespace(get_device_type=lambda: "pc"))
    mod("openpilot.common.params", Params=Params)
    mod("openpilot.common.realtime", config_realtime_process=lambda *a, **k: None)
    mod("openpilot.common.swaglog", cloudlog=types.SimpleNamespace(exception=print))
    if importlib.util.find_spec("capnp") is None:          # only used in a type annotation
        mod("capnp", lib=types.SimpleNamespace(capnp=types.SimpleNamespace(_DynamicStructBuilder=object)))
    load_file("openpilot.common.constants", f"{path}/constants.py")
    load_file("openpilot.common.transformations.transformations", f"{path}/transformations.py")
    load_file("openpilot.common.transformations.orientation", f"{path}/orientation.py")
    u = load_file("upstream_calibrationd", f"{path}/calibrationd.py")
    u._Params, u._Event = Params, Event
    return u
UP = upstream_module(os.environ["OPCALIB_UPSTREAM"]) if os.environ.get("OPCALIB_UPSTREAM") else None

def make_port(saved):
    c = PORT["Calibrator"]()
    if saved:
        rpy, blocks, wide, height = saved
        c.cal_status = 0; c.reset(np.array(rpy), blocks, np.array(wide), np.array([height])); c.seeded = c.valid_blocks > 0; c.update_status()
    return c
def make_upstream(saved):
    UP._Params.stored = None
    if saved:
        rpy, blocks, wide, height = saved
        UP._Params.stored = b"saved"
        UP._Event.saved = types.SimpleNamespace(rpyCalib=[float(x) for x in rpy], validBlocks=blocks,
                                                wideFromDeviceEuler=[float(x) for x in wide], height=[float(height)])
    return UP.Calibrator(param_put=bool(saved))
def state_text(saved):
    rpy, blocks, wide, height = saved
    return ("opcalib 1\nrpy %r %r %r\nvalid_blocks %d\nwide %r %r %r\nheight %r\nend\n" % (*rpy, blocks, *wide, height)).encode()

def compare(c, r, worst):
    perc = r.get_msg(True).extrinsicsCalibration.calPerc if hasattr(r, "get_msg") else r.cal_perc()
    for name, a, b in (("rpy", c.rpy, r.rpy), ("smooth", smooth(c), r.get_smooth_rpy()), ("rpys", c.rpys, r.rpys),
                       ("wides", c.wides, r.wide_from_device_eulers), ("heights", c.heights, r.heights[:, 0]), ("spread", c.spread, r.calib_spread),
                       ("height", [c.height], r.height), ("wide", c.wide, r.wide_from_device_euler), ("old_w", c.old_rpy_weight, r.old_rpy_weight),
                       ("status", c.status, r.cal_status), ("valid_blocks", c.valid_blocks, r.valid_blocks), ("idx", c.idx, r.idx),
                       ("block_idx", c.block_idx, r.block_idx), ("seeded", c.seeded, r.seeded), ("perc", lib.opcalib_percent(C.byref(c)), perc)):
        d = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
        worst[name] = max(worst.get(name, 0.0), d if np.isfinite(d) else np.inf)

# ------------------------------------------------------------------ sequences: lists of (v_ego, trans, rot, wide, trans_std, road_trans, road_std)
def structured():
    V = 15 * 0.44704 + 1
    def seq(calib, cycles, speed=V, vego=V, yr=0.0, sstd=1e-3, hstd=1e-3):
        return [(vego, [speed, np.sin(calib[2]) * speed, -np.sin(calib[1]) * speed], [0, 0, yr], [0, 0, 0], [sstd] * 3, [0, 0, 1.22], [hstd] * 3)] * cycles
    pl, yl = np.radians(4), np.radians(2)
    return {
        "basics": seq([0, 0, 0], 5100),
        "low speed": seq([0, 0, 0], 700, speed=V - 2) + seq([0, 0, 0], 700, vego=V - 2),
        "yaw rate at limit": seq([0, 0, 0], 700, yr=np.radians(2)),
        "speed std reject": seq([0, 0, 0], 1500, sstd=1e3),
        "height std reject": seq([0, 0, 0], 1500, hstd=1e3),
        "0.9 x spread limits": seq([0, 0, 0], 600) + seq([0, pl * .9, yl * .9], 110),
        "pitch spread reset": seq([0, 0, 0], 600) + seq([0, pl * 1.1, 0], 900),
        "yaw spread reset": seq([0, 0, 0], 600) + seq([0, 0, yl * 1.1], 900),
        "drift through resets": sum([seq([0, 0, a], 800) for a in (0.0, 0.05, 0.0, -0.05)], []),
        "outside limits": seq([0, 0.3, -0.2], 1500),
    }

def random_sequence(rng, n):
    """Segments of one mounting angle each, seen from a warp at `seen`, with speeds, yaw rates and stds around the gates."""
    out, angle = [], np.zeros(3)
    while len(out) < n:
        angle = np.array([0, rng.uniform(-.12, .2), rng.uniform(-.1, .1)]) if rng.random() < .4 else angle + [0, rng.normal(0, .03), rng.normal(0, .015)]
        seen = angle * rng.choice([0.0, 0.0, 1.0, 0.5])
        fast, noise = rng.random() < .85, rng.choice([1e-4, 3e-3, 2e-2])
        for _ in range(int(rng.integers(50, 900))):
            a = angle - seen + rng.normal(0, noise, 3)
            v = float(rng.uniform(8, 35)) if fast else float(rng.uniform(0, 9))
            trans = [v, v * np.tan(a[2]), -v * np.tan(a[1])]
            yaw_rate = rng.normal(0, .012) if rng.random() < .95 else rng.uniform(-.1, .1)
            tstd = [rng.uniform(.01, .09 if rng.random() < .9 else .5)] * 3
            out.append((v + rng.normal(0, .3), trans, [rng.normal(0, .01), rng.normal(0, .01), yaw_rate], rng.normal(0, .02, 3),
                        tstd, [0, 0, rng.normal(1.25, .08)], [rng.uniform(.005, .032)] * 3))
    return out[:n]

def run_against(label, make, cases):
    worst, steps, gate_bad, seen = {}, 0, 0, {"reset": 0, "invalid": 0, "full": 0}
    for seq, saved in cases:
        c, r = fresh(), make(saved)
        if saved: assert load(c, state_text(saved))
        compare(c, r, worst)
        for s in seq:
            r.handle_v_ego(float(s[0]))
            ref = r.handle_cam_odom(*([float(x) for x in a] for a in (s[1], s[2], s[3], s[4], s[5], s[6])))
            before = c.status
            gate_bad += update(c, s) != (ref is not None)
            compare(c, r, worst); steps += 1
            seen["reset"] += c.status == 3 and before != 3
            seen["invalid"] += c.status == 2
            seen["full"] += c.valid_blocks == 50
    top = max(worst, key=worst.get)
    ints = sum(worst[k] for k in ("status", "valid_blocks", "idx", "block_idx", "seeded", "perc"))
    check(f"{label}: {len(cases)} sequences, {steps} steps", gate_bad == 0 and ints == 0 and max(worst.values()) < 1e-12,
          "gate mismatches %d, max |diff| %.3g (%s); resets %d, invalid steps %d, 50-block steps %d\n      "
          % (gate_bad, worst[top], top, seen["reset"], seen["invalid"], seen["full"])
          + ", ".join("%s %.2g" % kv for kv in worst.items()))
    return seen

def test_references():
    rng = np.random.default_rng(1)
    cases = [(s, None) for s in structured().values()]
    cases += [(random_sequence(rng, int(rng.integers(300, 2500))), None) for _ in range(24)]
    for blocks in (0, 1, 2, 4, 5, 6, 23, 49, 50, 50):
        saved = ((0.0, float(rng.uniform(-.09, .17)), float(rng.uniform(-.069, .069))), blocks, (0.01, -0.02, 0.0), 1.31)
        cases.append((random_sequence(rng, 1200), saved))
    cases.append((random_sequence(rng, 7000), ((0.0, 0.02, 0.0), 47, (0, 0, 0), 1.22)))
    refs = [("Python port", make_port)] + ([("upstream calibrationd.py", make_upstream)] if UP else [])
    for label, make in refs:
        seen = run_against(label, make, cases)
        check(f"{label}: sequences cover recalibration, invalid and a full window", all(seen.values()), str(seen))
    if not UP: print("SKIP upstream calibrationd.py (set OPCALIB_UPSTREAM)")

# ------------------------------------------------------------------ parse and layout
def raw_row(rng, s=None):
    row = rng.normal(0, 1, 2580).astype(np.float32)
    if s:
        row[887:899] = [*s[1], *s[2], *np.log(s[4]), -5, -5, -5]
        row[899:905] = [*s[3], -5, -5, -5]
        row[905:917] = [*s[5], 0, 0, 0, *np.log(s[6]), -5, -5, -5]
    return row
def numpy_parse(row):
    exp = lambda x: np.exp(np.clip(x, -np.inf, 11))        # parse_model_outputs.safe_exp, on float32 as modeld
    return (row[887:890], row[890:893], row[899:902], exp(row[893:896]), row[905:908], exp(row[911:914]))

def test_parse():
    rng = np.random.default_rng(2); worst = 0.0
    for _ in range(2000):
        row = raw_row(rng); row[887:917] *= rng.choice([1, 8]); p = Pose()
        lib.opcalib_parse(row.ctypes.data_as(P(C.c_float)), C.byref(p))
        for c, ref in zip((p.trans, p.rot, p.wide, p.trans_std, p.road_trans, p.road_std), numpy_parse(row)):
            ref = ref.astype(float); worst = max(worst, float(np.max(np.abs(np.array(c) - ref) / (1e-30 + np.abs(ref)))))
    check("parse vs modeld's numpy parse, 2000 rows", worst < 5e-7, "max relative diff %.2g" % worst)
    a, b = fresh(), fresh()
    seq = random_sequence(rng, 1500)
    for s in seq:
        row = raw_row(rng, s); t = numpy_parse(row)
        update_raw(a, s[0], row); update(b, (s[0], *t))
    check("raw 2580 path equals parsed path, 1500 steps", np.abs(smooth(a) - smooth(b)).max() < 1e-12 and a.status == b.status and a.idx == b.idx)

def test_layout():
    try: import onnx
    except ImportError: print("SKIP ONNX slice check (no onnx)"); return
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("builtins", "slice"): return slice
            raise pickle.UnpicklingError(mod + "." + name)
    m = onnx.load(os.path.join(ROOT, "models", "driving_supercombo.onnx"), load_external_data=False)
    md = {p.key: p.value for p in m.metadata_props}
    import base64
    sl = U(io.BytesIO(base64.b64decode(md["output_slices"]))).load()
    got = [(sl[k].start, sl[k].stop) for k in ("pose", "wide_from_device_euler", "road_transform")]
    check("output slices match the ONNX metadata", got == [(887, 899), (899, 905), (905, 917)], str(got))

# ------------------------------------------------------------------ behaviour, garbage, saved state
def drive(c, rpy, steps, warp=None, v=20.0):
    """A car driving straight, seen by a camera mounted at rpy. warp None = the image is warped with the current estimate."""
    R = PORT["rot_from_euler"]
    for _ in range(steps):
        d = R(smooth(c) if warp is None else warp).T @ R(rpy)[:, 0] * v
        update(c, (v, d, [0, 0, 0], [0, 0, 0], [.02] * 3, [0, 0, 1.25], [.01] * 3), warp)

def test_behaviour():
    mount = np.array([0.0, np.radians(3), np.radians(-2)])
    c = fresh(); drive(c, mount, 599); first = c.status; drive(c, mount, 1)
    check("calibrated after 600 accepted steps", first == 0 and c.status == 1 and c.valid_blocks == 5 and lib.opcalib_percent(C.byref(c)) == 100
          and np.abs(smooth(c) - mount).max() < 1e-3, "rpy %s" % np.degrees(smooth(c)).round(3))
    a = fresh(); drive(a, mount, 900, warp=[0, 0, 0])
    check("warp_rpy: unwarped images (warp 0) give the mount angle", np.abs(smooth(a) - mount).max() < 1e-3)
    d, e = fresh(), fresh()
    for _ in range(800):
        drive(d, mount, 1); drive(e, mount, 1, warp=smooth(e))
    check("warp_rpy equal to the estimate is the same as NULL", snapshot(d) == snapshot(e))
    moved = mount + [0, np.radians(5), 0]; seen = []
    for _ in range(1500):
        drive(c, moved, 1); seen.append(c.status)
    check("mount moved 5 deg: recalibrating, then calibrated at the new angle", 3 in seen and c.status == 1 and np.abs(smooth(c) - moved).max() < 2e-3,
          "recalibrating after %d steps" % (seen.index(3) + 1 if 3 in seen else -1))
    f = fresh(); drive(f, mount, 5100); drive(f, mount + [0, np.radians(1), 0], 500)
    check("mount moved 1 deg: no reset, averaged in slowly", f.status == 1 and f.valid_blocks == 50 and smooth(f)[1] - mount[1] < np.radians(.2),
          "moved %.3f of 1 deg after 500 steps" % np.degrees(smooth(f)[1] - mount[1]))
    g = fresh()
    for v in (0.0, -1.0, 6.7):
        drive(g, mount, 700, v=v)
    check("standing, unknown speed and below 15 mph are not used", g.idx == 0 and not g.seeded and g.status == 0)

def test_garbage():
    rng = np.random.default_rng(3); c = fresh(); drive(c, [0, .03, .01], 1234)
    good = (20.0, [20, .1, -.1], [0, 0, 0], [0, 0, 0], [.02] * 3, [0, 0, 1.2], [.01] * 3)
    used_fields = [(0, None), (1, 0), (1, 1), (1, 2), (2, 2), (3, 0), (3, 1), (3, 2), (4, 1), (5, 2), (6, 2)]
    bad, n = 0, 0
    for field, i in used_fields:
        for value in (np.nan, np.inf, -np.inf) + ((1e30,) if field in (3, 5) else ()):
            s = [np.array(x, float) if k else x for k, x in enumerate(good)]
            if i is None: s[0] = value
            else: s[field][i] = value
            before = fresh(); C.memmove(C.addressof(before), C.addressof(c), C.sizeof(c))
            r = update(c, s); n += 1
            before.old_rpy_weight = c.old_rpy_weight
            bad += r != 0 or snapshot(c) != snapshot(before)
    for w in ([np.nan, 0, 0], [0, np.inf, 0], [0, 0, 1e300]):
        before = snapshot(c); bad += update(c, good, warp=w) != 0 or snapshot(c) != before; n += 1
    check(f"{n} steps with one non-finite or absurd input are rejected without touching the state", bad == 0, "%d bad" % bad)
    finite = True
    for k in range(30000):
        row = rng.integers(0, 2**32, 2580, dtype=np.uint32).view(np.float32) if k % 3 == 0 else raw_row(rng, good)
        if k % 3 == 1: row[rng.integers(887, 917, 3)] = rng.choice([np.nan, np.inf, -np.inf, 3e38, -3e38], 3)
        update_raw(c, rng.choice([20.0, np.nan, np.inf, -5.0]), row)
        if k % 100 == 99:
            finite &= all(np.isfinite(np.asarray(x)).all() for x in (c.rpy, c.rpys, c.wides, c.heights, c.wide, c.height, smooth(c)))
    check("30000 garbage rows leave the state finite", finite and load(fresh(), save(c)) == 1)

def test_saved_state():
    c = fresh(); drive(c, [0, .05, -.02], 2345); text = save(c)
    d = fresh(); ok = load(d, text)
    near = lambda a, b: np.abs(np.asarray(a) - np.asarray(b)).max() < 1e-12          # a mean of identical blocks
    check("save then load", ok == 1 and near(smooth(d), smooth(c)) and near(d.height, c.height) and near(d.wide, c.wide)
          and d.valid_blocks == c.valid_blocks and d.status == 1 and d.seeded == 1 and d.idx == 0 and d.block_idx == 0, "%d bytes" % len(text))
    numbers = lambda t: np.array([float(x) for x in t.split() if x[:1] in b"-0123456789"])
    check("saving what was loaded gives the same values", near(numbers(save(d)), numbers(text)))
    base = dict(rpy="0 0.05 -0.02", blocks="7", wide="0 0 0", height="1.2", head="opcalib 1", tail="end\n")
    make = lambda **kw: "{head}\nrpy {rpy}\nvalid_blocks {blocks}\nwide {wide}\nheight {height}\n{tail}".format(**{**base, **kw}).encode()
    bad = [b"", b"junk", make(head="opcalib 2"), make(rpy="0 nan 0"), make(rpy="0 0.5 0"), make(rpy="0 -0.2 0"), make(rpy="0 0 0.2"), make(rpy="3 0 0"),
           make(blocks="51"), make(blocks="-1"), make(blocks="1e1"), make(blocks="99999999999"), make(wide="0 inf 0"), make(height="1e9"),
           make(height="nan"), make(tail=""), make(tail="en"), make(tail="end\nmore"), text[:len(text) // 2]]
    before, wrong = snapshot(d), 0
    for t in bad: wrong += load(d, t) != 0 or snapshot(d) != before
    check(f"{len(bad)} damaged or implausible files are refused, state untouched", wrong == 0 and load(d, make()) == 1, "%d accepted" % wrong)
    for blocks, status in ((0, 0), (4, 0), (5, 1)):
        e = fresh(); load(e, make(blocks=str(blocks)))
        check(f"resume with {blocks} valid blocks", e.status == status and e.seeded == (blocks > 0) and np.allclose(smooth(e), [0, .05, -.02]))
    moved = np.array([0, .14, -.02]); e = fresh(); load(e, make(blocks="50")); n = 0
    while e.status != 3 and n < 500: drive(e, moved, 1); n += 1
    check("resume, then the mount is found moved after one block", n == 100, "%d steps" % n)

def test_clips():
    root = os.environ.get("OPCALIB_CLIPS")
    if not root: print("SKIP recorded clips (set OPCALIB_CLIPS)"); return
    worst, steps, runs, ints = 0.0, 0, 0, 0
    for path in sorted(glob.glob(os.path.join(root, "*", "calibration", "results", "clL_*.npz"))):
        clip = path.split(os.sep)[-4]
        with np.load(path) as r, np.load(os.path.join(root, clip, "real_meta.npz")) as meta:
            pose, v_ego = r["pose30"].astype(np.float32), meta["v_ego"].astype(np.float64)
            rec = {k: r[k] for k in ("cal_rpy", "status", "valid_blocks", "idx", "gated", "init_rpy")}
        c = fresh()
        for dst in (c.rpy, *c.rpys): dst[:] = rec["init_rpy"]
        row = np.zeros(2580, np.float32)
        for k in range(len(pose)):
            row[887:917] = pose[k]
            used = update_raw(c, v_ego[k % len(v_ego)], row)
            ints += used != bool(rec["gated"][k])        # "gated" records that the step was used
            ints += (c.status != rec["status"][k]) + (c.valid_blocks != rec["valid_blocks"][k]) + (c.idx != rec["idx"][k])
            worst = max(worst, float(np.abs(smooth(c) - rec["cal_rpy"][k]).max())); steps += 1
        runs += 1
    check(f"recorded closed-loop runs: {runs} runs, {steps} steps", runs > 0 and ints == 0 and worst < 1e-5,
          "max rpy diff %.3g rad, %d count mismatches" % (worst, ints))

if __name__ == "__main__":
    out = subprocess.run([os.path.join(BUILD, "fuzz_opcalib")], capture_output=True, text=True)
    words = out.stdout.split()
    check("sanitizer fuzz (C)", out.returncode == 0, (out.stdout + out.stderr).strip()[-600:])
    check("ctypes mirror has the size of opcalib_t", len(words) > 1 and int(words[1]) == C.sizeof(Calib))
    for t in (test_layout, test_parse, test_behaviour, test_garbage, test_saved_state, test_clips, test_references): t()
    print("opcalib: %s" % ("FAILED: " + ", ".join(FAILS) if FAILS else "all checks passed"))
    sys.exit(1 if FAILS else 0)
