"""Write a made up recording with known mounting angles, delays, gaps and cut last lines, to test drive_check.

Motion, IMU and GPS are computed, not recorded. --video pattern writes a generated picture, --video clip cuts a comma road clip (--clip
fcamera.hevc, kept outside the repository) to 1280x720; with a clip the model is really run on the frames before they are compressed, so
--model-check has something to reproduce (model.csv then does not follow the made up motion, so ignore section 3)."""
import argparse, json, os, struct, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, offline, recording
from drive_check import ROOT, out_dir
from signals import rot_from_euler, smooth

G, T0, HZ, W, H = 9.80665, 5000.0, 20, 1280, 720
GYRO_BIAS = np.array([0.004, -0.006, 0.003])
GPS_LAG = 0.5


def motion(seconds):
    """100 Hz: time, speed, curvature (right positive), acceleration. Stands for 15 s, then drives."""
    t = np.arange(0, seconds + 6, 0.01)
    v = np.interp(t, [0, 15, 30, 60, 70, 76, 95, 130, 140, 150, 175], [0, 0, 18, 22, 22, 9, 24, 27, 14, 14, 25])
    later = t > 175
    v[later] = 20 + 7 * np.sin((t[later] - 175) / 17) + 2 * np.sin((t[later] - 175) / 5.3) + 5 * np.exp(-((t[later] - 175) / 4) ** 2)
    v = smooth(t, v, 2.0)
    k = np.zeros(len(t))
    for i, c in enumerate(np.arange(38, seconds, 17.0)):
        k += (1, -1, 0.5, -0.7)[i % 4] * (0.006 if i % 5 else 0.014) * np.exp(-((t - c) / 3.0) ** 2)
    k = np.clip(k, -3.0 / np.maximum(v, 3) ** 2, 3.0 / np.maximum(v, 3) ** 2)
    return t, v, k, np.gradient(v, t)


def write_csv(path, header, rows, cut):
    lines = [header] + [",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) for r in rows]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
        if cut:
            f.write(lines[-1][:len(lines[-1]) // 2])


def pattern(i):
    """a textured 1280x720 frame as NV12: a few fixed shapes and a moving bar"""
    rng = np.random.default_rng(1)
    y = np.full((H, W), 110, np.uint8)
    for _ in range(300):
        a, b = rng.integers(0, H - 20), rng.integers(0, W - 20)
        y[a:a + rng.integers(8, 80), b:b + rng.integers(8, 80)] = rng.integers(30, 220)
    y[600:640, (7 * i) % (W - 100):(7 * i) % (W - 100) + 100] = 235
    return np.concatenate([y.reshape(-1), np.full(W * H // 2, 128, np.uint8)])


def clip_frames(path, n):
    """the first n frames of a comma clip, scaled to 1280 wide and cropped to 720, as NV12"""
    p = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-frames:v", str(n), "-vf", "scale=1280:724,crop=1280:720",
                        "-pix_fmt", "nv12", "-f", "rawvideo", "-"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, np.uint8).reshape(-1, W * H * 3 // 2)
    if len(a) == 0:
        raise recording.Bad(f"no frames in {path}")
    return a


class VideoWriter:
    def __init__(self, folder):
        self.folder, self.p, self.seg = folder, None, None

    def write(self, seg, nv12):
        if seg != self.seg:
            self.close()
            self.seg = seg
            self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-color_range", "pc", "-s", f"{W}x{H}", "-r", str(HZ),
                                       "-i", "-", "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error:pools=2:lossless=1",
                                       "-pix_fmt", "yuv420p", "-color_range", "pc", "-tag:v", "hvc1", os.path.join(self.folder, f"video_{seg:03d}.mov")],
                                      stdin=subprocess.PIPE)
        n = W * H
        self.p.stdin.write(np.concatenate([nv12[:n], nv12[n::2], nv12[n + 1::2]]).tobytes())

    def close(self):
        if self.p:
            self.p.stdin.close()
            if self.p.wait():
                raise RuntimeError("ffmpeg failed to write the video")
            self.p = None


def write_dng(path, bayer):
    """uncompressed 16 bit RGGB DNG, black 512, white 16383, camera colour = linear sRGB"""
    h, w = bayer.shape
    xyz_to_rgb = [3.2405, -1.5371, -0.4985, -0.9693, 1.8760, 0.0416, 0.0556, -0.2040, 1.0572]
    rat = lambda v: b"".join(struct.pack("<ii", int(round(x * 10000)), 10000) for x in v)
    data = bayer.astype("<u2").tobytes()
    tags = [(254, 4, 1, 0), (256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, 16), (259, 3, 1, 1), (262, 3, 1, 32803), (271, 2, 5, b"Test\0"), (272, 2, 5, b"Test\0"),
            (273, 4, 1, None), (274, 3, 1, 1), (277, 3, 1, 1), (278, 4, 1, h), (279, 4, 1, len(data)), (284, 3, 1, 1), (33421, 3, 2, struct.pack("<HH", 2, 2)),
            (33422, 1, 4, bytes([0, 1, 1, 2])), (50706, 1, 4, bytes([1, 4, 0, 0])), (50708, 2, 5, b"Test\0"), (50714, 4, 1, 512), (50717, 4, 1, 16383),
            (50721, 10, 9, rat(xyz_to_rgb)), (50728, 5, 3, rat([1, 1, 1])), (50778, 3, 1, 21)]
    ifd_end = 8 + 2 + 12 * len(tags) + 4
    extra, entries = b"", []
    for tag, typ, n, val in tags:
        if isinstance(val, bytes) and len(val) > 4:
            entries.append((tag, typ, n, struct.pack("<I", ifd_end + len(extra))))
            extra += val + b"\0" * (len(val) % 2)
        elif isinstance(val, bytes):
            entries.append((tag, typ, n, val.ljust(4, b"\0")))
        else:
            entries.append((tag, typ, n, val if val is None else struct.pack("<H2x" if typ == 3 else "<I", val)))
    start = ifd_end + len(extra)
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<IH", 8, len(tags)))
        for tag, typ, n, val in entries:
            f.write(struct.pack("<HHI", tag, typ, n) + (struct.pack("<I", start) if val is None else val))
        f.write(struct.pack("<I", 0) + extra + data)


RAW_SCALE, RAW_TX, RAW_TY = 1.4, 40.0, 120.0      # video pixel (u, v) is at binned raw pixel (s u + tx, s v + ty)


def raw_from(nv12):
    """a Bayer mosaic of a 4:3 sensor that sees the video frame in its middle"""
    from raw_dev import sample
    y = nv12[:W * H].reshape(H, W).astype(np.float32) / 255
    bw, bh = int(W * RAW_SCALE + 2 * RAW_TX), int(H * RAW_SCALE + 2 * RAW_TY)
    bw, bh = bw // 2 * 2, bh // 2 * 2
    b = sample(y, 1 / RAW_SCALE, -RAW_TX / RAW_SCALE, -RAW_TY / RAW_SCALE, bw, bh)
    lin = np.where(b <= 0.04045, b / 12.92, ((b + 0.055) / 1.055) ** 2.4)
    full = np.repeat(np.repeat(lin, 2, 0), 2, 1)
    return np.round(512 + full * (16383 - 512))


def make(folder, seconds=300, rpy_deg=(0.4, -1.8, 1.2), lat_delay=0.4, lon_delay=0.7, gap=(100.0, 1.5), cut=True, video="none", clip=None, raw=False,
         model=os.path.join(ROOT, "models", "driving_supercombo.onnx"), seed=0, profile=motion, gps_lag=GPS_LAG, outage=None):
    """profile: replacement for motion(). outage: (from, to) seconds without a fix."""
    out_dir(folder, folder)
    rng = np.random.default_rng(seed)
    t, v, k, a = profile(seconds)
    r = v * k
    R = rot_from_euler(np.radians(rpy_deg))
    ti = t[t < seconds]
    n = len(ti)
    f_cal = np.stack([-a[:n], -v[:n] * r[:n], np.full(n, G)], -1)           # gravity minus acceleration: Core Motion's sign
    acc = f_cal @ R.T + rng.normal(0, 0.15, (n, 3))
    gyro = np.stack([np.zeros(n), np.zeros(n), r[:n]], -1) @ R.T + GYRO_BIAS + rng.normal(0, 0.003, (n, 3))
    cm = lambda x: np.stack([-x[:, 2], -x[:, 1], -x[:, 0]], -1)
    imu = np.concatenate([cm(gyro), cm(acc)], 1)
    write_csv(os.path.join(folder, "imu.csv"), "t,gx,gy,gz,ax,ay,az", [[float(T0 + ti[i]), *map(float, imu[i])] for i in range(n)], cut)

    tg = np.arange(0, seconds, 1.0) + 0.13
    past = np.maximum(tg - gps_lag, 0)
    vg = np.maximum(np.interp(past, t, v) + rng.normal(0, 0.08, len(tg)), 0)
    yaw = np.cumsum(r) * 0.01
    course = np.degrees(np.interp(past, t, yaw)) + 40 + rng.normal(0, 0.5, len(tg))
    gps = [[float(T0 + tg[i]), 0.0, float(i * 1e-4), float(100 + rng.normal(0, 0.3)), float(vg[i]), 0.2, float(course[i] % 360) if vg[i] > 1 else -1.0,
            2.0, 5.0, 4.0] for i in range(len(tg))]
    if outage:
        keep = (tg < outage[0]) | (tg >= outage[1])
        tg, vg, gps = tg[keep], vg[keep], [r for r, k in zip(gps, keep) if k]
    write_csv(os.path.join(folder, "gps.csv"), "t,lat,lon,alt,speed,speed_acc,course,course_acc,h_acc,v_acc", gps, cut)

    tf = np.arange(0.2, seconds - 0.2, 1 / HZ)
    number = np.arange(len(tf))
    if gap:
        keep = (tf < gap[0]) | (tf >= gap[0] + gap[1])
        tf, number = tf[keep], number[keep]
    tf = tf + rng.normal(0, 0.0003, len(tf))
    frames_nv12 = None
    if video == "clip":
        if not clip:
            raise recording.Bad("--video clip needs --clip")
        frames_nv12 = clip_frames(clip, len(tf))
        tf, number = tf[:len(frames_nv12)], number[:len(frames_nv12)]
    nf = len(tf)
    fx = 1087.0 if video == "clip" else 1044.0
    dropped = np.concatenate([[0], np.diff(number) - 1])

    want_k = np.interp(tf + lat_delay, t, k) + smooth(tf, rng.normal(0, 4e-4, nf), 0.3)
    want_a = np.interp(tf + lon_delay, t, a) + smooth(tf, rng.normal(0, 0.15, nf), 0.5)
    # as the app: the last fix if it is younger than 3 s, else a made up 15 m/s
    last = np.searchsorted(tg, tf, "right") - 1
    fixed = last >= 0
    fixed[fixed] = tf[fixed] - tg[last[fixed]] < 3
    v_ego = np.full(nf, 15.0)
    v_ego[fixed] = vg[last[fixed]]
    v_true = np.interp(tf, t, v)
    used = np.where((tf > 45)[:, None], np.radians([0.0, rpy_deg[1], rpy_deg[2]]), 0.0)
    outputs = np.zeros((nf, recording.OUT_LEN), np.float32)
    writer = VideoWriter(folder) if video != "none" else None
    frame_rows, model_rows, seg, index = [], [], -1, 0
    real = video == "clip"
    if real:
        net = offline.Model(model)
    parse = core.Parser() if real else None
    prev_a, prev_k, alpha = 0.0, 0.0, 1 - np.exp(-0.05 / 0.3)
    bursts = {int(nf * q) for q in (0.55, 0.7)} if raw and video != "none" else set()
    burst_items = []
    for i in range(nf):
        s = int((tf[i] - tf[0]) // 60)
        index = index + 1 if s == seg else 0
        seg = s
        frame_rows.append([int(number[i]), float(T0 + tf[i]), seg, index, 0.004, 100.0, 0.8, fx, fx, W / 2, H / 2, int(dropped[i])])
        pic = None
        if video != "none":
            pic = frames_nv12[i] if real else pattern(int(number[i]))
            writer.write(seg, pic)
        if real:
            outputs[i] = net.step(core.warp(pic, W, H, (fx, fx, W / 2, H / 2), used[i]))
            ka = parse(outputs[i], v_ego[i])
        else:
            want = want_a[i] if i else alpha * want_a[0]
            outputs[i, 2062] = want_k[i] * max(2.5, v_true[i]) ** 2                # the model sees the true speed
            outputs[i, 2063] = (want - (1 - alpha) * prev_a) / alpha
            prev_a = want
            if v_ego[i] > 0.3:
                prev_k = float(outputs[i, 2062]) / max(2.5, v_ego[i]) ** 2
            ka = (prev_k, want)
        model_rows.append([i, int(number[i]), float(T0 + tf[i] + 0.03 + rng.uniform(0, 0.005)), 22.0, *map(float, used[i]), float(v_ego[i]), float(ka[0]), float(ka[1])])
        for b, at in enumerate(sorted(bursts)):
            if i in (at, at + 4, at + 8):
                burst_items.append((b, (i - at) // 4, i, pic))
    if writer:
        writer.close()
    write_csv(os.path.join(folder, "frames.csv"), "frame,t,segment,index_in_segment,exposure_s,iso,lens_position,fx,fy,cx,cy,dropped_before", frame_rows, cut)
    write_csv(os.path.join(folder, "model.csv"), "step,frame,t_done,ms,roll,pitch,yaw,v_ego,desired_curvature,desired_accel", model_rows, cut)
    with open(os.path.join(folder, "outputs.f32"), "wb") as f:
        f.write(outputs.tobytes())
        if cut:
            f.write(b"\0" * 1000)

    cal = []
    for i, tc in enumerate(np.arange(0.5, seconds, 0.25)):
        blocks = int(np.clip((tc - 20) / 5, 0, 50))
        w = 1 - np.exp(-max(tc - 20, 0) / 8)
        cal.append([float(T0 + tc), 1 if blocks >= 5 else 0, blocks, 0.0, float(np.radians(rpy_deg[1]) * w), float(np.radians(rpy_deg[2]) * w), 0.004, 0.003, 1.25])
    write_csv(os.path.join(folder, "calib.csv"), "t,status,valid_blocks,roll,pitch,yaw,spread_pitch,spread_yaw,height", cal, cut)

    for b in sorted({x[0] for x in burst_items}):
        d = os.path.join(folder, "raw", f"burst_{b:03d}")
        os.makedirs(d, exist_ok=True)
        rows = []
        for _, j, i, pic in (x for x in burst_items if x[0] == b):
            write_dng(os.path.join(d, f"{j}.dng"), raw_from(pic))
            rows.append([j, int(number[i]), float(T0 + tf[i]), 0.004, 100.0, f"{j}.dng"])
        write_csv(os.path.join(d, "raw.csv"), "n,frame,t,exposure_s,iso,file", rows, False)
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump({"version": 1, "phone model": "synthetic", "model_backend": "onnxruntime" if real else "made up", "ended": not cut, "v_ego_without_fix": 15.0,
                   "wall_clock_start": "1970-01-01T00:00:00Z"}, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--rpy", nargs=3, type=float, default=(0.4, -1.8, 1.2), metavar=("ROLL", "PITCH", "YAW"), help="mounting angles, deg")
    ap.add_argument("--lat-delay", type=float, default=0.4)
    ap.add_argument("--lon-delay", type=float, default=0.7)
    ap.add_argument("--no-gap", action="store_true")
    ap.add_argument("--no-cut", action="store_true", help="do not cut the last lines")
    ap.add_argument("--video", choices=("none", "pattern", "clip"), default="none")
    ap.add_argument("--clip")
    ap.add_argument("--raw", action="store_true", help="write two raw bursts (needs a video)")
    a = ap.parse_args()
    try:
        make(a.folder, a.seconds, a.rpy, a.lat_delay, a.lon_delay, None if a.no_gap else (min(100.0, a.seconds / 2), 1.5), not a.no_cut, a.video, a.clip, a.raw)
    except recording.Bad as e:
        sys.exit(f"make_synthetic: {e}")


if __name__ == "__main__":
    main()
