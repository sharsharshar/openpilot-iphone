"""Read a recording folder (docs/DRIVE_RECORDING.md, version 1). Damaged lines are dropped and counted, nonsense is refused."""
import json, os, re
import numpy as np

OUT_LEN = 2580
STATUS = {"uncalibrated": 0, "calibrated": 1, "invalid": 2, "recalibrating": 3}   # calibrationd numbering
COLUMNS = {
    "frames.csv": "frame t segment index_in_segment exposure_s iso lens_position fx fy cx cy dropped_before".split(),
    "model.csv": "step frame t_done ms roll pitch yaw v_ego desired_curvature desired_accel".split(),
    "calib.csv": "t status valid_blocks roll pitch yaw spread_pitch spread_yaw height".split(),
    "imu.csv": "t gx gy gz ax ay az".split(),
    "gps.csv": "t lat lon alt speed speed_acc course course_acc h_acc v_acc".split(),
}


class Bad(Exception):
    """The folder is not a usable recording. The message says why."""


class Table(dict):
    n = 0
    bad_lines = 0
    truncated = False


def _value(name, s):
    s = s.strip()
    if name == "status" and s.lower() in STATUS:
        return float(STATUS[s.lower()])
    return float(s)


def read_csv(path, name, limit=5_000_000):
    need = COLUMNS[name]
    with open(path, "rb") as f:
        data = f.read(1 << 29)
    text = data.decode("utf-8", "replace")
    lines = text.split("\n")
    truncated = lines[-1] != ""          # the writer ends every line, so an unterminated one is cut
    lines = lines[:-1]
    if not lines:
        raise Bad(f"{name} is empty or has no complete line")
    head = [c.strip() for c in lines[0].rstrip("\r").split(",")]
    missing = [c for c in need if c not in head]
    if missing:
        raise Bad(f"{name}: missing column(s) {', '.join(missing)}; header is '{lines[0][:200]}'")
    if len(lines) > limit:
        raise Bad(f"{name}: more than {limit} lines")
    idx = [head.index(c) for c in need]
    rows, bad = [], 0
    for line in lines[1:]:
        p = line.rstrip("\r").split(",")
        if len(p) != len(head):
            bad += 1
            continue
        try:
            row = [_value(c, p[i]) for c, i in zip(need, idx)]
        except ValueError:
            bad += 1
            continue
        if not np.isfinite(row[need.index("t" if "t" in need else "t_done")]):
            bad += 1
            continue
        rows.append(row)
    a = np.array(rows, float).reshape(-1, len(need))
    t = Table((c, a[:, i]) for i, c in enumerate(need))
    t.n, t.bad_lines, t.truncated = len(rows), bad, truncated
    return t


def load(folder):
    if not os.path.isdir(folder):
        raise Bad(f"{folder} is not a folder")
    mp = os.path.join(folder, "meta.json")
    if not os.path.isfile(mp):
        raise Bad(f"no meta.json in {folder}: not a drive recording")
    try:
        with open(mp, encoding="utf-8") as f:
            meta = json.loads(f.read(1 << 22))
    except (ValueError, UnicodeDecodeError) as e:
        raise Bad(f"meta.json is not valid JSON ({e})")
    if not isinstance(meta, dict) or meta.get("version") != 1:
        raise Bad("meta.json: this tool reads version 1 only")
    rec = {"folder": folder, "meta": meta, "missing": []}
    for name in COLUMNS:
        p = os.path.join(folder, name)
        key = name[:-4]
        if not os.path.isfile(p):
            if name == "frames.csv":
                raise Bad("no frames.csv")
            rec[key] = None
            rec["missing"].append(name)
            continue
        try:
            t = read_csv(p, name)
        except Bad as e:
            if name == "frames.csv":
                raise
            rec["missing"].append(f"{name} ({e})")
            t = None
        if t is not None and not t.n:
            why = f"no usable line, {t.bad_lines} unreadable" if t.bad_lines else "header only"
            rec["missing"].append(f"{name} ({why})")
            t = None
        rec[key] = t
    fr = rec["frames"]
    if fr is None:
        raise Bad("frames.csv has no usable line")
    for c in ("frame", "segment", "index_in_segment"):
        if not np.all(np.isfinite(fr[c]) & (fr[c] >= 0) & (fr[c] < 1e9)):
            raise Bad(f"frames.csv: column {c} holds values that are not small non negative numbers")
    if np.ptp(fr["t"]) > 48 * 3600:
        raise Bad("frames.csv: the times span more than two days, so they are not host clock seconds")
    out = os.path.join(folder, "outputs.f32")
    rec["outputs"] = None
    rec["outputs_partial"] = 0
    if os.path.isfile(out) and os.path.getsize(out) >= OUT_LEN * 4:
        n = os.path.getsize(out) // (OUT_LEN * 4)
        rec["outputs_partial"] = os.path.getsize(out) % (OUT_LEN * 4)
        rec["outputs"] = np.memmap(out, "<f4", "r", shape=(n, OUT_LEN))
    else:
        rec["missing"].append("outputs.f32")
    rec["videos"] = {int(m.group(1)): os.path.join(folder, f) for f in sorted(os.listdir(folder))
                     if (m := re.fullmatch(r"video_(\d{1,6})\.mov", f))}
    return rec


def frame_rows(rec, frames):
    """Row of frames.csv for each frame number, -1 where that frame was not recorded."""
    fr = rec["frames"]["frame"]
    order = np.argsort(fr, kind="stable")
    i = np.clip(np.searchsorted(fr[order], frames), 0, len(fr) - 1)
    row = order[i]
    return np.where(fr[row] == frames, row, -1)
