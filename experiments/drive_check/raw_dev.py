"""Develop raw bursts (linear Bayer DNG) the way comma's camera chain does and plainly, and see what the model makes of each.

The comma constants are openpilot system/camerad (commit 6c03e6e9) sensors/os04c10.cc and cameras/ife.h: black level removed, white balance fixed
(the OS04C10 does it in the sensor), colour matrix, gamma 10x/(1+9x) as a 64 segment table, 2x2 downscale, BT.601 limited range YUV."""
import csv, os
import numpy as np
import core
import offline
from recording import Bad

XYZ_FROM_SRGB = np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
# os04c10.cc color_correct_matrix, 12 bit two's complement with 7 fraction bits. Read as G, B, R order (the order ife.h loads the gamma tables in); unverified.
OS04C10_GBR = np.array([[194, -32, -34], [-89, 217, 0], [-54, -17, 199]]) / 128
OS04C10_RGB = OS04C10_GBR[np.ix_([2, 0, 1], [2, 0, 1])]
GAMMA_X = np.arange(65) / 64
GAMMA_Y = np.floor(10 * GAMMA_X / (1 + 9 * GAMMA_X) * 1023 + 0.5) / 1023
VARIANTS = ("comma", "comma_ccm", "plain")


def read_dng(path):
    """binned linear camera RGB (half size, one pixel per 2x2 Bayer cell) and the file's colour data"""
    import rawpy
    try:
        with rawpy.imread(path) as r:
            a = r.raw_image_visible.astype(np.float32)
            pat = np.array(r.raw_pattern)
            names = r.color_desc.decode()
            black = np.array(r.black_level_per_channel, np.float32)
            white = float(r.white_level)
            info = dict(asshot=np.array(r.camera_whitebalance[:3], float), daylight=np.array(r.daylight_whitebalance[:3], float),
                        cam_xyz=np.array(r.rgb_xyz_matrix[:3], float),
                        rgb_cam=np.array(r.color_matrix[:3, :3], float))
    except rawpy.LibRawError as e:
        raise Bad(f"{os.path.basename(path)}: not a readable DNG ({e})")
    if pat.shape != (2, 2) or sorted(names[i] for i in pat.ravel()) != ["B", "G", "G", "R"]:
        raise Bad(f"{os.path.basename(path)}: not a Bayer picture (ProRAW and processed DNGs cannot be used)")
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    rgb = np.zeros((h // 2, w // 2, 3), np.float32)
    for y in range(2):
        for x in range(2):
            c = pat[y, x]
            v = np.clip((a[y:h:2, x:w:2] - black[c]) / (white - black[c]), 0, 1)
            k = "RGB".index(names[c])
            rgb[..., k] += v / (2 if k == 1 else 1)
    return rgb, info


def camera_to_srgb(info):
    """libraw fills color_matrix from a DNG's ColorMatrix, and rgb_xyz_matrix for cameras it knows"""
    m = info["rgb_cam"]
    if abs(np.linalg.det(m)) > 1e-6:
        return m, True
    m = info["cam_xyz"] @ XYZ_FROM_SRGB
    if abs(np.linalg.det(m)) < 1e-6:
        return np.eye(3), False
    return np.linalg.inv(m / m.sum(1, keepdims=True)), True


def develop(rgb, info, variant, gain=1.0):
    """linear camera RGB -> [h, w, 3] display RGB 0..1"""
    wb = info["asshot" if variant == "plain" else "daylight"]
    if not (np.all(np.isfinite(wb)) and np.all(wb > 0)):
        wb = np.ones(3)
    x = np.clip(rgb * (wb / wb[1] * gain).astype(np.float32), 0, 1)
    ccm = OS04C10_RGB if variant == "comma_ccm" else camera_to_srgb(info)[0]
    x = np.clip(x @ ccm.T.astype(np.float32), 0, 1)
    if variant == "plain":
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.interp(x, GAMMA_X, GAMMA_Y)


def to_nv12(rgb, variant):
    h, w = rgb.shape[:2]
    R, G, B = (rgb[..., i] * 255 for i in range(3))
    sub = lambda p: p.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    if variant == "plain":                                   # full range BT.709, taken to be what the phone video uses (unverified)
        Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
        U, V = (B - Y) / 1.8556 + 128, (R - Y) / 1.5748 + 128
    else:                                                    # ife.h YUV registers, /1024
        Y = (264 * R + 520 * G + 104 * B) / 1024 + 16
        U = (-152 * R - 296 * G + 448 * B) / 1024 + 128
        V = (448 * R - 376 * G - 72 * B) / 1024 + 128
    uv = np.stack([sub(U), sub(V)], -1).reshape(-1)
    return np.clip(np.round(np.concatenate([Y.reshape(-1), uv])), 0, 255).astype(np.uint8)


def sample(img, s, tx, ty, w, h, over=2):
    """[h, w, ...] with output pixel (u, v) = img at (s*(u+0.5)+tx-0.5, ...), averaged over over x over sub samples"""
    out = 0
    for j in range(over):
        for i in range(over):
            x = np.clip(s * (np.arange(w) + (i + 0.5) / over) + tx - 0.5, 0, img.shape[1] - 1.001)
            y = np.clip(s * (np.arange(h) + (j + 0.5) / over) + ty - 0.5, 0, img.shape[0] - 1.001)
            x0, y0 = x.astype(int), y.astype(int)
            fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
            if img.ndim == 3:
                fx, fy = fx[:, None], fy[:, None, None]
            else:
                fy = fy[:, None]
            top = img[y0][:, x0] * (1 - fx) + img[y0][:, x0 + 1] * fx
            bot = img[y0 + 1][:, x0] * (1 - fx) + img[y0 + 1][:, x0 + 1] * fx
            out = out + top * (1 - fy) + bot * fy
    return out / (over * over)


def edges(a):
    gy, gx = np.gradient(a.astype(np.float32))
    return np.sqrt(np.hypot(gx, gy))


def match(image, tmpl):
    """best normalised cross correlation of tmpl placed inside image: (score, x, y)"""
    H, W = image.shape
    h, w = tmpl.shape
    if h > H or w > W:
        return -1.0, 0, 0
    t = tmpl - tmpl.mean()
    size = (H, W)
    num = np.fft.irfft2(np.fft.rfft2(image, size) * np.conj(np.fft.rfft2(t, size)), size)[:H - h + 1, :W - w + 1]
    def window(a):
        c = np.zeros((H + 1, W + 1))
        c[1:, 1:] = a.cumsum(0).cumsum(1)
        return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]
    var = window(image.astype(float) ** 2) - window(image.astype(float)) ** 2 / (h * w)
    score = num / np.sqrt(np.maximum(var, 1e-6) * (t ** 2).sum() + 1e-12)
    y, x = np.unravel_index(np.argmax(score), score.shape)
    return float(score[y, x]), int(x), int(y)


def align(gray, video_y):
    """scale and offset so that video pixel (u, v) shows what gray (binned raw) shows at s*(u, v) + (tx, ty)"""
    h, w = video_y.shape
    d = 4
    small = video_y[:h // d * d, :w // d * d].reshape(h // d, d, w // d, d).mean((1, 3))
    tmpl = edges(np.sqrt(small / 255))
    s_max = min(gray.shape[1] / w, gray.shape[0] / h) * 1.01

    def at(s):
        big = sample(gray, s * d, 0, 0, int(gray.shape[1] / s / d), int(gray.shape[0] / s / d))
        score, x, y = match(edges(np.sqrt(big)), tmpl)
        return score, s, x * d * s, y * d * s
    best = max(at(s) for s in s_max * np.linspace(0.55, 1.0, 40))
    best = max(at(s) for s in best[1] * np.linspace(0.985, 1.015, 25))
    _, s, tx, ty = best
    full = edges(np.sqrt(video_y / 255))
    cut = (slice(8, -8), slice(8, -8))
    ref = full[cut] - full[cut].mean()

    def score(s, tx, ty):
        e = edges(np.sqrt(sample(gray, s, tx, ty, w, h, 1)))[cut]
        e = e - e.mean()
        return float((e * ref).sum() / np.sqrt((e ** 2).sum() * (ref ** 2).sum() + 1e-12))
    best = max((score(s, tx + i * s, ty + j * s), s, tx + i * s, ty + j * s) for i in range(-d, d + 1) for j in range(-d, d + 1))
    for step in (0.002, 0.001):                              # finer scale about the picture centre
        _, s, tx, ty = best
        best = max((score(z, tx + (s - z) * w / 2, ty + (s - z) * h / 2), z, tx + (s - z) * w / 2, ty + (s - z) * h / 2) for z in (s - step, s, s + step))
    sc, s, tx, ty = best
    return s, tx, ty, sc


def bursts(rec):
    base = os.path.join(rec["folder"], "raw")
    out = []
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        d = os.path.join(base, name)
        index = os.path.join(d, "raw.csv")
        if not os.path.isfile(index):
            continue
        items = []
        with open(index, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    n, frame, file = int(r["n"]), int(r["frame"]), r["file"].strip()
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                path = os.path.join(d, os.path.basename(file))      # names only: nothing outside the burst folder
                if os.path.isfile(path):
                    items.append((n, frame, path))
        if items:
            out.append((name, sorted(items)))
    return out


def action(o, v):
    return o[2062] / max(2.5, v) ** 2, o[2063]


def run(rec, out, a, warmup=100, gain=1.0):
    found = bursts(rec)
    if not found:
        raise Bad("no raw/<burst>/raw.csv with DNG files")
    rows, m = offline.step_rows(rec), rec["model"]
    model = offline.Model(a.model, a.threads)
    fr = rec["frames"]
    names = ("video", "video_next") + VARIANTS
    res, previews = {"bursts": []}, []
    lines = ["## 6. Raw bursts developed again", "",
             "Each moment is fed to the model from the same state (warmed on the video before the burst). `video` is the recorded frame; the others replace "
             "it. `video_next` is the video one frame later: a difference no larger than that is small.", ""]
    for name, items in found:
        video = offline.Video(rec)
        try:
            frame_row = {int(f): i for i, f in enumerate(fr["frame"])}
            items = [it for it in items if it[1] in frame_row]
            if not items:
                lines += [f"Burst {name}: none of its frames is in frames.csv.", ""]
                continue
            first = items[0][1]
            before = [i for i in range(m.n) if rows[i] >= 0 and m["frame"][i] < first][-warmup:]
            model.reset()
            for i in before:
                rpy = np.radians(a.calib) if a.calib else np.array([m["roll"][i], m["pitch"][i], m["yaw"][i]])
                model.step(offline.model_input(rec, video, rows[i], rpy))
            state = {k: v.copy() for k, v in model.state.items()}
            at = [int(np.argmin(np.abs(m["frame"] - it[1]))) for it in items]
            hold = [int(np.clip(at[j + 1] - at[j], 1, 20)) if j + 1 < len(at) else 5 for j in range(len(at))]
            inputs = {k: [] for k in names}
            scores, medians = [], {k: [] for k in names}
            for (n, frame, path), i in zip(items, at):
                row = frame_row[frame]
                rpy = np.radians(a.calib) if a.calib else np.array([m["roll"][i], m["pitch"][i], m["yaw"][i]])
                nv12 = video.read(int(fr["segment"][row]), int(fr["index_in_segment"][row])).copy()
                w, h = video.w, video.h
                k = offline.intrinsics_of(rec, row)
                nxt = row + 1 if row + 1 < len(fr["frame"]) else row
                nv_next = video.read(int(fr["segment"][nxt]), int(fr["index_in_segment"][nxt])).copy()
                rgb, info = read_dng(path)
                if not camera_to_srgb(info)[1]:
                    lines.append(f"Note: {os.path.basename(path)} has no colour matrix, identity used.")
                s, tx, ty, score = align(rgb.mean(-1), nv12[:w * h].reshape(h, w).astype(np.float32))
                if score < 0.4:
                    raise Bad(f"burst {name}: {os.path.basename(path)} does not match video frame {frame} (correlation {score:.2f}), so its field of view is unknown")
                scores.append(score)
                pics = {"video": nv12, "video_next": nv_next}
                for v in VARIANTS:
                    pics[v] = to_nv12(develop(sample(rgb, s, tx, ty, w, h), info, v, gain), v)
                    if not any(p[0] == name and p[1] == v for p in previews):
                        previews.append((name, v, pics[v][:w * h].reshape(h, w)))
                if not any(p[0] == name and p[1] == "video" for p in previews):
                    previews.append((name, "video", nv12[:w * h].reshape(h, w)))
                for key, pic in pics.items():
                    inputs[key].append(core.warp(pic, w, h, k, rpy))
                    medians[key].append(float(np.median(pic[:w * h])))
            outs = {}
            for key in names:
                model.state = {k: v.copy() for k, v in state.items()}
                got = []
                for img, count in zip(inputs[key], hold):
                    for _ in range(count):
                        o = model.step(img)
                    got.append(o)
                outs[key] = np.array(got)
            v_ego = m["v_ego"][at]
            ka = {key: np.array([action(o, v) for o, v in zip(outs[key], v_ego)]) for key in names}
            sl = offline.output_slices(a.model)
            entry = dict(burst=name, moments=len(items), warmup_steps=len(before), alignment_corr_min=min(scores), variants={})
            lines += [f"### Burst {name}: {len(items)} moment(s), {len(before)} warm up steps, alignment correlation at least {min(scores):.2f}", "",
                      "| picture | median luma | mean abs curvature diff 1/m | lat accel diff m/s^2 | accel diff m/s^2 | plan diff | lane lines diff |",
                      "| --- | --- | --- | --- | --- | --- | --- |"]
            for key in names:
                d = np.abs(ka[key] - ka["video"])
                e = dict(median_luma=float(np.mean(medians[key])), curvature=float(d[:, 0].mean()), lateral_accel=float((d[:, 0] * v_ego ** 2).mean()),
                         acceleration=float(d[:, 1].mean()))
                for g in ("plan", "lane_lines"):
                    lo, hi = sl.get(g, (0, 0))
                    e[g] = float(np.abs(outs[key][:, lo:hi] - outs["video"][:, lo:hi]).mean()) if hi > lo else None
                entry["variants"][key] = e
                if key != "video":
                    lines.append(f"| {key} | {e['median_luma']:.0f} | {e['curvature']:.2e} | {e['lateral_accel']:.3f} | {e['acceleration']:.3f} | "
                                 f"{e['plan'] if e['plan'] is None else format(e['plan'], '.4f')} | {e['lane_lines'] if e['lane_lines'] is None else format(e['lane_lines'], '.4f')} |")
            lines += ["", f"Median luma of the video frames: {entry['variants']['video']['median_luma']:.0f}.", ""]
            res["bursts"].append(entry)
        finally:
            video.close()
    if previews:
        import plots
        order = ["video", *VARIANTS]
        names_b = sorted({p[0] for p in previews})[:4]
        fig, ax = plots.plt.subplots(len(names_b), len(order), figsize=(3.2 * len(order), 2 * len(names_b)), squeeze=False)
        for r, b in enumerate(names_b):
            for c, v in enumerate(order):
                pic = next((p[2] for p in previews if p[0] == b and p[1] == v), None)
                ax[r][c].axis("off")
                if pic is not None:
                    ax[r][c].imshow(pic, cmap="gray", vmin=0, vmax=255)
                    ax[r][c].set_title(f"{b} {v}")
        plots._save(fig, os.path.join(out, "raw.png"))
        lines += ["![raw](raw.png)", ""]
    lines += ["Limits: no lens shading correction (a DNG gain map is not applied), no noise reduction or sharpening, exposure as the raw photo was taken "
              "(comma's auto exposure is not imitated).", ""]
    return res, lines
