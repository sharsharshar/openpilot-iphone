"""core/opcore.c through ctypes: warp and output parsing, the same code the app runs."""
import ctypes, os, shutil, subprocess, tempfile
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
IMG_LEN = 6 * 128 * 256
F = ctypes.c_float
P = ctypes.POINTER(F)


class Result(ctypes.Structure):
    _fields_ = [("desired_curvature", F), ("desired_accel", F), ("should_stop", ctypes.c_int), ("plan_pos", F * 99), ("plan_vel", F * 99),
                ("lane_lines", F * 264), ("lane_line_probs", F * 4), ("road_edges", F * 132), ("lead_prob", F), ("lead_x", F), ("lead_y", F), ("lead_v", F)]


_lib = None


def lib():
    global _lib
    if _lib is None:
        cc = shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("no C compiler")
        tmp = tempfile.mkdtemp(prefix="drive_check_")
        so = os.path.join(tmp, "libopcore.so")
        r = subprocess.run([cc, "-std=c99", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(ROOT, "core", "opcore.c"), "-lm"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("compiling core/opcore.c failed: " + r.stderr[:500])
        _lib = ctypes.CDLL(so)
        shutil.rmtree(tmp, ignore_errors=True)
        _lib.op_warp_matrix.argtypes = [P, P, ctypes.c_int, P]
        _lib.op_frame_to_model_input.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, P]
        _lib.op_parse_outputs.argtypes = [P, F, F, F, ctypes.POINTER(Result), ctypes.POINTER(Result)]
    return _lib


def warp(nv12, w, h, intrinsics, rpy):
    """[2,6,128,256] uint8 (narrow, wide) from one NV12 frame; intrinsics = (fx, fy, cx, cy) of that frame."""
    fx, fy, cx, cy = intrinsics
    k = np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], np.float32)
    r = np.ascontiguousarray(rpy, np.float32)
    res = np.zeros((2, IMG_LEN), np.float32)
    nv12 = np.ascontiguousarray(nv12, np.uint8)
    assert nv12.size == w * h * 3 // 2
    L = lib()
    for big in (0, 1):
        m = np.zeros(9, np.float32)
        L.op_warp_matrix(k.ctypes.data_as(P), r.ctypes.data_as(P), big, m.ctypes.data_as(P))
        L.op_frame_to_model_input(nv12.ctypes.data, w, nv12.ctypes.data + w * h, w, w, h, m.ctypes.data_as(P), res[big].ctypes.data_as(P))
    return res.reshape(2, 6, 128, 256).astype(np.uint8)


class Parser:
    def __init__(self):
        self.lib, self.prev = lib(), None

    def __call__(self, outputs, v_ego):
        o = np.ascontiguousarray(outputs, np.float32)
        res = Result()
        self.lib.op_parse_outputs(o.ctypes.data_as(P), float(v_ego), 0.2, 0.5, ctypes.byref(self.prev) if self.prev else None, ctypes.byref(res))
        self.prev = res
        return res.desired_curvature, res.desired_accel


def consistency(rec):
    m, o = rec["model"], rec["outputs"]
    n = min(m.n, len(o))
    parse = Parser()
    d = np.array([parse(o[i], m["v_ego"][i]) for i in range(n)]).reshape(-1, 2)
    skip = 1 if n > 1 else 0                  # the app may have parsed steps before the recording started
    k = np.abs(d[skip:, 0] - m["desired_curvature"][skip:n])
    a = np.abs(d[min(n - 1, 40):, 1] - m["desired_accel"][min(n - 1, 40):n])
    return dict(n=n, curv_max=float(np.nanmax(k)), acc_max=float(np.nanmax(a)))
