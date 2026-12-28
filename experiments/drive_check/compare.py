"""What the model wanted against what the driver did. Open loop: the model never drove, so the car never followed it."""
import numpy as np
from signals import smooth, interp, rot_from_euler
from recording import frame_rows

GRID = 0.05
SPEED_BINS = [(0, 10), (10, 20), (20, 30), (30, 99)]
CURVE_BINS = [("straight (|k| < 0.002)", 0, 0.002), ("curve (0.002 to 0.01)", 0.002, 0.01), ("tight (> 0.01)", 0.01, 9)]


def curvature_at_gps_speed(rec, v):
    """The model's curvature for each model.csv line at speed v instead of the v_ego the app had, which is a fix up to 3 s old
    or a made up number. NaN where v is. Returns (curvature, where it came from)."""
    m, o = rec["model"], rec["outputs"]
    k = np.full(m.n, np.nan)
    if o is not None:
        try:
            import core
            parse = core.Parser()
            n = min(m.n, len(o))
            k[:n] = [parse(o[i], v[i] if np.isfinite(v[i]) else 0.0)[0] for i in range(n)]
            k[~np.isfinite(v)] = np.nan
            return k, "outputs.f32"
        except (OSError, ImportError, RuntimeError):
            pass
    # op_parse_outputs does not smooth curvature: undo its 1 / max(2.5, v_ego)^2 (below 0.3 m/s it holds the last value)
    k = m["desired_curvature"] * (np.maximum(m["v_ego"], 2.5) / np.maximum(v, 2.5)) ** 2
    return np.where(m["v_ego"] > 0.3, k, np.nan), "model.csv, rescaled"


def series(rec, imu, gps, rpy, glag):
    """Everything on one 20 Hz grid of capture times. Without a usable GPS speed there is no speed, never the model's."""
    m = rec["model"]
    rows = frame_rows(rec, m["frame"])
    ok = rows >= 0
    t_line = np.where(ok, rec["frames"]["t"][rows], np.nan)
    v_line = np.full(m.n, np.nan)
    if gps:
        v_line[ok] = gps.speed_at(t_line[ok], glag)
    k_line, k_from = curvature_at_gps_speed(rec, v_line)
    tm = t_line[ok]
    order = np.argsort(tm, kind="stable")
    tm = tm[order]
    get = lambda k: (k_line if k == "k_des" else m[k])[ok][order]
    t = np.arange(tm[0], tm[-1], GRID)
    s = dict(t=t, k_from=k_from, k_des=interp(t, tm, get("k_des"), 0.3), a_des=interp(t, tm, get("desired_accel"), 0.3), v_model=interp(t, tm, get("v_ego"), 0.3))
    used = np.stack([interp(t, tm, get(k), 0.3) for k in ("roll", "pitch", "yaw")], -1)
    s["rpy_off"] = np.degrees(np.abs(used[:, 1:] - rpy[1:]).max(1))
    s["v"] = gps.speed_at(t, glag) if gps else np.full(len(t), np.nan)
    s["a_meas"] = gps.accel_at(t, glag) if gps else np.full(len(t), np.nan)
    s["k_meas"] = np.full(len(t), np.nan)
    s["yaw_rate"] = np.full(len(t), np.nan)
    if imu is not None:
        w = imu.gyro_at(t, 0.1) @ rot_from_euler(rpy)          # R^T w, as rows
        s["yaw_rate"] = w[:, 2]
        s["k_meas"] = np.where(s["v"] > 3, w[:, 2] / np.maximum(s["v"], 3), np.nan)
    for k in ("k_des", "k_meas"):
        s[k + "_s"] = np.where(np.isfinite(s[k]), smooth(t, s[k], 0.5), np.nan)
    s["a_des_s"] = np.where(np.isfinite(s["a_des"]), smooth(t, s["a_des"], 2.0), np.nan)   # as much smoothing as the GPS difference has
    return s


def lag_of(t, want, did, mask, min_std):
    """tau that best matches did(t + tau) to want(t): positive means the car did it after the model asked."""
    lags = np.arange(-40, 51) * GRID
    def curve(sel):
        c = np.full(len(lags), np.nan)
        for j, k in enumerate(range(-40, 51)):
            a, b = (want[:len(want) - k], did[k:]) if k >= 0 else (want[-k:], did[:k])
            s = sel[:len(sel) - k] if k >= 0 else sel[-k:]
            m = s & np.isfinite(a) & np.isfinite(b)
            if m.sum() > 200 and a[m].std() > min_std and b[m].std() > min_std:
                c[j] = np.corrcoef(a[m], b[m])[0, 1]
        return c
    c = curve(mask)
    r = dict(lag_s=None, corr=None, spread_s=None, seconds=float(mask.sum() * GRID), lags=lags, curve=c)
    if not np.isfinite(c).any():
        return r
    i = int(np.nanargmax(c))
    r["corr"] = float(c[i])
    if c[i] < 0.5 or i in (0, len(c) - 1):
        return r
    frac = 0.0
    if np.isfinite(c[i - 1]) and np.isfinite(c[i + 1]):
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        frac = 0.5 * (c[i - 1] - c[i + 1]) / d if d < 0 else 0.0
    r["lag_s"] = float(lags[i] + frac * GRID)
    part = []
    for block in np.array_split(np.flatnonzero(mask), 4):
        sel = np.zeros(len(mask), bool)
        sel[block] = True
        cb = curve(sel)
        if np.isfinite(cb).any() and np.nanmax(cb) > 0.5:
            part.append(lags[int(np.nanargmax(cb))])
    r["spread_s"] = float(np.ptp(part)) if len(part) >= 2 else None
    return r


def shift(x, lag):
    """x(t + lag) on the same grid"""
    k = int(round((lag or 0) / GRID))
    y = np.full(len(x), np.nan)
    if k >= 0:
        y[:len(x) - k] = x[k:]
    else:
        y[-k:] = x[:k]
    return y


def stats(want, did, mask, v=None):
    m = mask & np.isfinite(want) & np.isfinite(did)
    if m.sum() < 40:
        return None
    w, d = want[m], did[m]
    r = dict(seconds=float(m.sum() * GRID), mean_abs_diff=float(np.abs(w - d).mean()), bias=float((w - d).mean()),
             corr=float(np.corrcoef(w, d)[0, 1]) if w.std() > 0 and d.std() > 0 else None,
             gain=float((w * d).sum() / (d * d).sum()) if (d * d).sum() > 0 else None,
             mean_abs_model=float(np.abs(w).mean()), mean_abs_driver=float(np.abs(d).mean()))
    if v is not None:
        r["mean_abs_lat_accel_diff"] = float(np.abs(v[m] ** 2 * (w - d)).mean())
    return r


def moments(t, score, info, t0, top=10, apart=10.0, floor=0.0):
    out, score = [], np.where(np.isfinite(score), score, -1.0)
    for _ in range(top):
        i = int(np.argmax(score))
        if score[i] <= floor:
            break
        out.append(dict(t_s=float(t[i] - t0), t_host=float(t[i]), **{k: float(v[i]) for k, v in info.items()}))
        score[np.abs(t - t[i]) < apart] = -1.0
    return out


def compare(rec, imu, gps, rpy, glag):
    s = series(rec, imu, gps, rpy, glag)
    t, v = s["t"], s["v"]
    r = dict(used_angles_off_fraction=float(np.mean(s["rpy_off"][np.isfinite(s["rpy_off"])] > 0.5)) if np.isfinite(s["rpy_off"]).any() else None)
    r["speed_seconds"] = float(np.isfinite(v).sum() * GRID)
    r["curvature_from"] = s["k_from"]
    made_up = rec["meta"].get("v_ego_without_fix", 15.0)
    made_up = float(made_up) if isinstance(made_up, (int, float)) else 15.0
    both = np.isfinite(v) & np.isfinite(s["v_model"]) & ~np.isclose(s["v_model"], made_up, rtol=0, atol=1e-3)
    r["v_ego_minus_gps_speed"] = float(np.mean(np.abs(s["v_model"][both] - v[both]))) if both.any() else None
    lat = lag_of(t, s["k_des_s"], s["k_meas_s"], (v > 5) & np.isfinite(s["k_meas_s"]), 2e-4)
    lon = lag_of(t, s["a_des_s"], s["a_meas"], (v > 1) & np.isfinite(s["a_meas"]), 0.15)
    r["lag_lat"], r["lag_lon"] = lat, lon
    k_did = shift(s["k_meas_s"], lat["lag_s"])
    a_did = shift(s["a_meas"], lon["lag_s"])
    s["k_did"], s["a_did"] = k_did, a_did
    lm, am = v > 5, v > 1
    r["curvature_all"] = stats(s["k_des_s"], k_did, lm, v)
    r["curvature_all_no_lag"] = stats(s["k_des_s"], s["k_meas_s"], lm, v)
    r["curvature_by_speed"] = {f"{a} to {b} m/s": stats(s["k_des_s"], k_did, lm & (v >= a) & (v < b), v) for a, b in SPEED_BINS}
    r["curvature_by_curve"] = {n: stats(s["k_des_s"], k_did, lm & (np.abs(k_did) >= a) & (np.abs(k_did) < b), v) for n, a, b in CURVE_BINS}
    r["accel_all"] = stats(s["a_des_s"], a_did, am)
    r["accel_all_no_lag"] = stats(s["a_des_s"], s["a_meas"], am)
    r["accel_by_speed"] = {f"{a} to {b} m/s": stats(s["a_des_s"], a_did, am & (v >= a) & (v < b)) for a, b in SPEED_BINS}
    r["accel_by_curve"] = {n: stats(s["a_des_s"], a_did, am & lm & (np.abs(k_did) >= a) & (np.abs(k_did) < b)) for n, a, b in CURVE_BINS}
    t0 = rec["frames"]["t"][0]
    lat_diff = smooth(t, np.where(lm, v ** 2 * np.abs(s["k_des_s"] - k_did), np.nan), 1.0)
    lon_diff = smooth(t, np.where(am, np.abs(s["a_des_s"] - a_did), np.nan), 1.0)
    r["worst_lateral"] = moments(t, np.where(lm, lat_diff, np.nan), dict(speed=v, model=s["k_des_s"], driver=k_did, diff_lat_accel=lat_diff), t0, floor=0.3)
    r["worst_longitudinal"] = moments(t, np.where(am, lon_diff, np.nan), dict(speed=v, model=s["a_des_s"], driver=a_did, diff_accel=lon_diff), t0, floor=0.3)
    fr = rec["frames"]
    for lst in (r["worst_lateral"], r["worst_longitudinal"]):
        for x in lst:
            i = int(np.argmin(np.abs(fr["t"] - x["t_host"])))
            seg, idx = int(fr["segment"][i]), int(fr["index_in_segment"][i])
            x["video"] = f"video_{seg:03d}.mov"
            x["at_s"] = float(fr["t"][i] - fr["t"][fr["segment"] == seg].min())
            x["frame"] = int(fr["frame"][i])
    return r, s
