"""Is the recording complete: gaps, drops, jitter, clock order."""
import shutil, subprocess
import numpy as np
from recording import frame_rows
from signals import GPS


def rate_stats(t, min_gap=0.0):
    d = np.diff(t)
    if len(d) == 0:
        return None
    med = float(np.median(d[d > 0])) if np.any(d > 0) else 0.0
    gaps = d > max(1.5 * med, med + 0.005, min_gap)
    return dict(n=len(t), seconds=float(t[-1] - t[0]), hz=1 / med if med else 0.0, jitter_ms_rms=float(np.std(d[~gaps]) * 1e3) if np.any(~gaps) else 0.0,
                max_dt_s=float(d.max()), gaps=int(gaps.sum()), gap_seconds=float((d[gaps] - med).sum()), backwards=int((d < 0).sum()), repeated=int((d == 0).sum()),
                gap_list=[(float(t[i] - t[0]), float(d[i])) for i in np.argsort(-d)[:10] if gaps[i]])


def video_frames(path):
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                       capture_output=True, text=True, timeout=120)
    try:
        return int(r.stdout.strip().split(",")[0])
    except ValueError:
        return -1


def check(rec, video=True):
    fr, out, problems, notes = rec["frames"], {}, [], []
    t = fr["t"]
    t0 = float(t[0])
    if rec["meta"].get("ended") is not True:
        notes.append("meta.json does not say ended: the app did not close this recording properly")
    for key in ("video_errors", "rows_dropped", "write_failures", "frames_dropped_by_camera", "frames_dropped_by_recorder", "stop_reason"):
        if rec["meta"].get(key):                                      # extra keys the app writes about itself
            notes.append(f"meta.json {key}: {str(rec['meta'][key])[:200]}")
    for m in rec["missing"]:
        problems.append(f"missing: {m}")
    for key in ("frames", "model", "calib", "imu", "gps"):
        tab = rec[key]
        if tab is None:
            continue
        if tab.truncated:
            notes.append(f"{key}.csv ends in a cut line (dropped)")
        if tab.bad_lines:
            problems.append(f"{key}.csv: {tab.bad_lines} unreadable line(s) skipped")
        tt = tab["t_done"] if key == "model" else tab["t"]
        s = rate_stats(tt, {"model": 0.25, "gps": 2.0}.get(key, 0.0))     # the model may skip single frames by design
        if s:
            out[key] = s
            if s["backwards"]:
                problems.append(f"{key}.csv: time goes backwards {s['backwards']} time(s)")
            if key == "model" and s["hz"] and not 18 <= s["hz"] <= 22:
                notes.append(f"the model ran at {s['hz']:.1f} steps/s; it was trained at 20")
            if s["gaps"] and key != "calib":
                problems.append(f"{key}.csv: {s['gaps']} gap(s), {s['gap_seconds']:.2f} s missing, longest step {s['max_dt_s']:.3f} s")
        if key != "frames":
            lo, hi = float(tt.min()), float(tt.max())
            overlap = max(0.0, min(hi, t[-1]) - max(lo, t0))
            out.setdefault(key, {})["starts_after_frames_s"] = lo - t0
            out[key]["ends_after_frames_s"] = hi - float(t[-1])
            if key == "calib" and len(tt) == 1:
                notes.append("calib.csv has one line: the calibration never used a step")
            elif overlap <= 0:
                problems.append(f"{key}.csv does not overlap the frames in time: it is not on the same clock")
            elif overlap < 0.9 * (t[-1] - t0) and key != "calib":
                problems.append(f"{key}.csv covers only {overlap:.0f} of {t[-1] - t0:.0f} s")

    num = fr["frame"]
    step = np.diff(num)
    out["frame_numbers"] = dict(jumps=int((step > 1).sum()), missing=int((step[step > 1] - 1).sum()), not_increasing=int((step <= 0).sum()),
                                dropped_before_total=int(np.nansum(fr["dropped_before"])))
    if out["frame_numbers"]["missing"] or out["frame_numbers"]["dropped_before_total"]:
        problems.append("frames: {missing} frame number(s) skipped, dropped_before totals {dropped_before_total}".format(**out["frame_numbers"]))
    if out["frame_numbers"]["not_increasing"]:
        problems.append("frames: frame numbers do not increase")

    segs = {}
    for s in map(int, np.unique(fr["segment"])):
        idx = fr["index_in_segment"][fr["segment"] == s]
        info = dict(lines=len(idx), indices_missing=int(idx.max() + 1 - len(np.unique(idx))), file=s in rec["videos"], video_frames=None)
        if not info["file"]:
            problems.append(f"video segment {s:03d} is listed in frames.csv but video_{s:03d}.mov is missing")
        elif video:
            info["video_frames"] = video_frames(rec["videos"][s])
            if info["video_frames"] == -1:
                problems.append(f"video_{s:03d}.mov cannot be read (an app death leaves a .mov without its index)")
            elif info["video_frames"] is not None and info["video_frames"] < idx.max() + 1:
                problems.append(f"video_{s:03d}.mov has {info['video_frames']} frames, frames.csv needs {int(idx.max()) + 1}")
        if info["indices_missing"]:
            problems.append(f"segment {s:03d}: {info['indices_missing']} index value(s) missing in frames.csv")
        segs[s] = info
    out["segments"] = segs

    m = rec["model"]
    if m is not None:
        rows = frame_rows(rec, m["frame"])
        ok = rows >= 0
        lat = m["t_done"][ok] - t[rows[ok]]
        d = np.diff(m["step"])
        out["model_run"] = dict(steps=m.n, unknown_frame=int((~ok).sum()), step_jumps=int((d != 1).sum()), frames_not_run=int(len(t) - len(np.unique(rows[ok]))),
                                latency_ms_median=float(np.median(lat) * 1e3) if len(lat) else None, latency_ms_p99=float(np.percentile(lat, 99) * 1e3) if len(lat) else None,
                                run_ms_median=float(np.median(m["ms"])), finished_before_capture=int((lat < 0).sum()))
        r = out["model_run"]
        if r["finished_before_capture"]:
            problems.append(f"clock order: {r['finished_before_capture']} model step(s) finished before their frame was captured")
        if r["unknown_frame"]:
            problems.append(f"model.csv: {r['unknown_frame']} step(s) name a frame that frames.csv does not have")
        if len(lat) and r["latency_ms_median"] > 1000:
            problems.append("model finish times are more than 1 s after capture: check the clocks")
        if r["step_jumps"]:
            problems.append(f"model.csv: step numbers jump {r['step_jumps']} time(s)")
        if rec["outputs"] is not None:
            n = len(rec["outputs"])
            if rec["outputs_partial"]:
                notes.append("outputs.f32 ends in a cut record (dropped)")
            if abs(n - m.n) > 25:
                problems.append(f"outputs.f32 has {n} records, model.csv {m.n} lines")
            elif n != m.n:
                notes.append(f"outputs.f32 has {n} records, model.csv {m.n} lines (flushed at different moments)")
    g = rec["gps"]
    if g is not None:
        invalid = float(np.mean((g["speed"] < 0) | (g["h_acc"] < 0)))
        out["gps_invalid_fraction"] = invalid
        if invalid > 0.05:
            problems.append(f"GPS: {invalid:.0%} of fixes have invalid speed or position")
    grid = np.arange(t0, float(t[-1]), 0.05)
    speed = GPS(g).speed_at(grid) if g is not None else np.full(len(grid), np.nan)
    without = float(np.mean(~np.isfinite(speed))) if len(grid) else 1.0
    out["no_speed_fraction"] = without
    if without == 1.0:
        problems.append("no usable GPS speed anywhere (location off, no fix or speed_acc 2 m/s or worse): curvature and acceleration are not compared")
    elif without > 0:
        (problems if without > 0.05 else notes).append(f"no usable GPS speed for {without * (t[-1] - t0):.0f} s ({without:.0%}): curvature and acceleration are not compared there")
    return dict(problems=problems, notes=notes, stats=out)
