"""Run the model again on the recorded video and compare with the phone's outputs."""
import os, shutil, subprocess
import numpy as np
import core
from recording import Bad, frame_rows

WARMUP = 100        # steps before the two recurrent states are comparable


class Video:
    """Sequential reader of the frames of one recording as NV12, values untouched (no range or colour conversion)."""
    def __init__(self, rec):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise Bad("ffmpeg and ffprobe are needed to decode the video")
        self.rec, self.proc, self.seg, self.pos, self.last = rec, None, None, -1, None

    def open(self, seg):
        self.close()
        path = self.rec["videos"].get(seg)
        if path is None:
            raise Bad(f"video_{seg:03d}.mov is missing")
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,pix_fmt", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=60)
        try:
            w, h, fmt = r.stdout.strip().split(",")[:3]
            self.w, self.h = int(w), int(h)
        except ValueError:
            raise Bad(f"cannot read {os.path.basename(path)}: {r.stderr.strip()[:200]}")
        if fmt not in ("yuv420p", "yuvj420p", "nv12") or not (16 <= self.w <= 8192 and 16 <= self.h <= 8192) or self.w % 2 or self.h % 2:
            raise Bad(f"{os.path.basename(path)}: {self.w}x{self.h} {fmt} is not 8 bit 4:2:0")
        self.fmt = fmt
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-noautorotate", "-threads", "1", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                                      "-f", "rawvideo", "-pix_fmt", fmt, "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.seg, self.pos = seg, -1

    def read(self, seg, index):
        if seg != self.seg or index < self.pos:
            self.open(seg)
        size = self.w * self.h * 3 // 2
        while self.pos < index:
            buf = self.proc.stdout.read(size)
            if len(buf) != size:
                raise Bad(f"video_{seg:03d}.mov ends at frame {self.pos + 1}, frames.csv needs {index}")
            self.pos, self.last = self.pos + 1, buf
        a = np.frombuffer(self.last, np.uint8)
        if self.fmt == "nv12":
            return a
        n = self.w * self.h
        uv = np.stack([a[n:n + n // 4], a[n + n // 4:]], 1).reshape(-1)
        return np.concatenate([a[:n], uv])

    def close(self):
        if self.proc:
            self.proc.stdout.close()
            self.proc.kill()
            self.proc.wait()
            self.proc = None


class Model:
    def __init__(self, path, threads=2):
        import onnxruntime as ort
        if not os.path.isfile(path):
            raise Bad(f"model {path} not found (see the repository README)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        types = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(uint8)": np.uint8}
        self.inputs = {i.name: (i.shape, types[i.type]) for i in self.s.get_inputs()}
        self.names = [o.name for o in self.s.get_outputs()]
        self.reset()

    def reset(self):
        self.state = {k: np.zeros(s, t) for k, (s, t) in self.inputs.items() if "next_" + k in self.names}

    def step(self, img):
        fixed = dict(new_img=img, desire=np.zeros(8), traffic_convention=np.array([[1, 0]]), action_t=np.array([[0.2, 0.5]]))     # as ModelRunner.swift
        feed = {k: np.asarray(v, self.inputs[k][1]) for k, v in fixed.items()}
        o = dict(zip(self.names, self.s.run(self.names, {**feed, **self.state})))
        self.state = {k: o["next_" + k] for k in self.state}
        return o["outputs"][0].astype(np.float32)


def step_rows(rec):
    if rec["model"] is None:
        raise Bad("no model.csv")
    rows = frame_rows(rec, rec["model"]["frame"])
    if not (rows >= 0).any():
        raise Bad("model.csv names no recorded frame")
    return rows


def intrinsics_of(rec, row):
    k = tuple(float(rec["frames"][c][row]) for c in ("fx", "fy", "cx", "cy"))
    if not (all(np.isfinite(k)) and k[0] > 10 and k[1] > 10):
        raise Bad(f"frames.csv has no usable intrinsics: fx, fy, cx, cy = {k}")
    return k


def model_input(rec, video, row, rpy):
    fr = rec["frames"]
    nv12 = video.read(int(fr["segment"][row]), int(fr["index_in_segment"][row]))
    return core.warp(nv12, video.w, video.h, intrinsics_of(rec, row), rpy)


GROUPS = ("plan", "lane_lines", "road_edges", "lead", "pose", "action")


def run(rec, out, a):
    rows, m = step_rows(rec), rec["model"]
    n = min(m.n, a.max_steps or m.n)
    video, model = Video(rec), Model(a.model, a.threads)
    mine = np.zeros((n, 2580), np.float32)
    parse = core.Parser()
    mine_ka = np.zeros((n, 2))
    missing, last = 0, None
    try:
        for i in range(n):
            if rows[i] >= 0:
                rpy = np.radians(a.calib) if a.calib else np.array([m["roll"][i], m["pitch"][i], m["yaw"][i]])
                last = model_input(rec, video, rows[i], rpy)
            else:
                missing += 1
            if last is not None:
                mine[i] = model.step(last)
            mine_ka[i] = parse(mine[i], m["v_ego"][i])
    finally:
        video.close()
    w = np.arange(n) >= min(WARMUP, n // 2)
    calib_text = "given " + str(a.calib) + " deg" if a.calib else "as recorded per step"
    res = dict(steps=n, compared=int(w.sum()), frames_missing=missing, calibration=calib_text, model=os.path.basename(a.model))
    k, acc = m["desired_curvature"][:n], m["desired_accel"][:n]
    v = m["v_ego"][:n]
    for name, got, want in (("curvature", mine_ka[:, 0], k), ("acceleration", mine_ka[:, 1], acc), ("lateral_accel", mine_ka[:, 0] * v ** 2, k * v ** 2)):
        d = np.abs(got - want)[w]
        res[name] = dict(mean_abs=float(d.mean()), p99=float(np.percentile(d, 99)), max=float(d.max()),
                         corr=float(np.corrcoef(got[w], want[w])[0, 1]) if np.std(got[w]) > 0 and np.std(want[w]) > 0 else None)
    lines = ["## 5. The model run again offline", "",
             f"{os.path.basename(a.model)} on onnxruntime (CPU), video warped by the C core, calibration {calib_text}; {n} steps, the first {n - int(w.sum())} not compared "
             f"(state warm up), {missing} without a frame. Differences come from video compression, the phone's arithmetic and, if the phone skipped "
             "or ran frames that were not recorded, its history.", "", "| quantity | mean abs diff | p99 | max | corr |", "| --- | --- | --- | --- | --- |"]
    for name, unit in (("curvature", "1/m"), ("lateral_accel", "m/s^2"), ("acceleration", "m/s^2")):
        s = res[name]
        lines.append(f"| {name}, {unit} | {s['mean_abs']:.3g} | {s['p99']:.3g} | {s['max']:.3g} | {'n/a' if s['corr'] is None else format(s['corr'], '.4f')} |")
    lines.append("")
    if rec["outputs"] is not None:
        from_meta = output_slices(a.model)
        j = min(n, len(rec["outputs"]))
        lines += ["Raw outputs, mean abs difference over the compared steps (and the phone's own mean abs value):", ""]
        res["raw"] = {}
        for g in GROUPS:
            if g in from_meta:
                lo, hi = from_meta[g]
                ref = np.asarray(rec["outputs"][:j, lo:hi])[w[:j]]
                d = float(np.abs(mine[:j, lo:hi][w[:j]] - ref).mean())
                res["raw"][g] = dict(mean_abs=d, phone_mean_abs=float(np.abs(ref).mean()))
                lines.append(f"- {g}: {d:.4g} ({np.abs(ref).mean():.4g})")
        lines.append("")
    import plots
    fig, ax = plots.plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
    for x, got, want, name in ((ax[0], mine_ka[:, 0], k, "curvature, 1/m"), (ax[1], mine_ka[:, 1], acc, "acceleration, m/s^2")):
        x.plot(want, color=plots.BLUE, label="phone")
        x.plot(got, color=plots.ORANGE, label="offline", linestyle="--")
        x.set_ylabel(name)
    ax[0].legend(ncols=2)
    ax[1].set_xlabel("model step")
    plots._save(fig, os.path.join(out, "offline.png"))
    return res, lines + ["![offline](offline.png)", ""]


def output_slices(path):
    """ONNX metadata output_slices, decoded with an unpickler that can only build builtins.slice."""
    import base64, io, pickle
    import onnxruntime as ort

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("builtins", "slice"):
                return slice
            raise pickle.UnpicklingError("blocked %s.%s" % (mod, name))
    quiet = ort.SessionOptions()
    quiet.log_severity_level = 3
    meta = ort.InferenceSession(path, sess_options=quiet, providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    if "output_slices" not in meta:
        return {}
    return {k: (v.start, v.stop) for k, v in U(io.BytesIO(base64.b64decode(meta["output_slices"]))).load().items()}
