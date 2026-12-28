"""Did calibration converge, and does it agree with gravity, the gyro turn axis and the GPS speed."""
import numpy as np
from signals import smooth, interp, rot_from_euler, tilt_of

DEG = np.pi / 180
PITCH_LIMITS, YAW_LIMITS = (-0.0907, 0.17), (-0.0691, 0.0691)


def estimator(c, t0):
    status = c["status"].astype(int)
    rpy = np.stack([c["roll"], c["pitch"], c["yaw"]], -1)
    calibrated = status == 1
    last = c["t"] >= c["t"][-1] - 60
    r = dict(final_status={0: "uncalibrated", 1: "calibrated", 2: "invalid", 3: "recalibrating"}.get(status[-1], str(status[-1])),
             valid_blocks=int(c["valid_blocks"][-1]), rpy_deg=(rpy[-1] / DEG).tolist(), height_m=float(c["height"][-1]),
             spread_deg=[float(c["spread_pitch"][-1] / DEG), float(c["spread_yaw"][-1] / DEG)],
             first_calibrated_s=float(c["t"][calibrated][0] - t0) if calibrated.any() else None,
             resets=int(np.sum((np.diff(c["valid_blocks"]) < 0) | ((status[1:] == 3) & (status[:-1] != 3)))),
             last_minute_range_deg=(np.ptp(rpy[last], axis=0) / DEG).tolist(),
             within_limits=bool(PITCH_LIMITS[0] < rpy[-1, 1] < PITCH_LIMITS[1] and YAW_LIMITS[0] < rpy[-1, 2] < YAW_LIMITS[1]))
    r["converged"] = bool(status[-1] == 1 and r["valid_blocks"] >= 5 and max(r["last_minute_range_deg"][1:]) < 0.5)
    return r


def gps_lag(imu, gps, down):
    """seconds to add to a time before reading GPS, from course rate against gyro yaw rate. None without enough turning."""
    t = np.arange(imu.t[0] + 3, imu.t[-1] - 3, 0.2)
    r = smooth(imu.t, imu.gyro @ down, 2.0, t)
    lags = np.arange(-1.0, 3.01, 0.1)
    best = []
    for lag in lags:
        y = gps.yaw_rate_at(t, lag)
        m = np.isfinite(y) & np.isfinite(r)
        if m.sum() < 100 or np.std(r[m]) < 0.01:
            best.append(np.nan)
            continue
        best.append(np.corrcoef(r[m], y[m])[0, 1])
    best = np.array(best)
    if not np.isfinite(best).any():
        return dict(lag_s=None, corr=None)
    i = int(np.nanargmax(np.abs(best)))
    return dict(lag_s=float(lags[i]) if abs(best[i]) > 0.6 else None, corr=float(best[i]))


def from_sensors(imu, gps):
    """Angles that do not use the model. Returns a dict; parts that the drive cannot support are None."""
    mean_acc = np.nanmedian(imu.acc, axis=0)
    down = mean_acc / np.linalg.norm(mean_acc)
    r = dict(gyro_bias=imu.bias.tolist(), gyro_bias_from=imu.bias_from, warnings=[])
    if imu.unit_note:
        r["warnings"].append(imu.unit_note)
    if down[2] < 0.5:
        r["warnings"].append(f"gravity points to ({down[0]:.2f}, {down[1]:.2f}, {down[2]:.2f}) in device axes, not down (+z): the phone was mounted upside down "
                             "(USB port to the left) or rotated, or the accelerometer sign differs from Core Motion's. Angles below are not trustworthy")
    lag = gps_lag(imu, gps, down) if gps else dict(lag_s=None, corr=None)
    r["gps_lag"] = lag
    if lag["corr"] is not None and lag["corr"] < -0.6:
        r["warnings"].append("gyro yaw rate has the opposite sign to the GPS course rate: the axis mapping or the mounting is not as documented")
    glag = lag["lag_s"] or 0.0

    t = np.arange(imu.t[0] + 1, imu.t[-1] - 1, 1.0)
    acc = imu.acc_at(t, 1.0)
    rate = imu.gyro_at(t, 1.0) @ down
    v = gps.speed_at(t, glag) if gps else np.full(len(t), np.nan)
    dv = gps.accel_at(t, glag) if gps else np.full(len(t), np.nan)

    steady = (np.abs(rate) < 0.02) & np.isfinite(acc[:, 0])
    if gps:
        steady &= np.abs(dv) < 0.2
    r["gravity"] = None
    if steady.sum() >= 20:
        down_dev = acc[steady]
        if gps:                                  # what is left of the car's own acceleration: it reads gravity minus acceleration
            own = np.stack([dv, v * rate, np.zeros(len(t))], -1)[steady]
            down_dev = down_dev + np.where(np.isfinite(own), own, 0)
        roll, pitch = tilt_of(np.median(down_dev, axis=0))
        grade = 0.0
        if gps:
            alt = interp(t + glag, gps.t, gps.alt, 3.0)
            h = 5.0
            slope = (interp(t + glag + h, gps.t, gps.alt, 3.0) - interp(t + glag - h, gps.t, gps.alt, 3.0)) / (2 * h * np.maximum(v, 5))
            m = steady & np.isfinite(slope) & (v > 5) & np.isfinite(alt)
            if m.sum() > 20:
                grade = float(np.arctan(np.median(slope[m])))
        r["gravity"] = dict(roll_deg=roll / DEG, pitch_deg=(pitch + grade) / DEG, road_grade_deg=grade / DEG, seconds=int(steady.sum()))

    g = imu.gyro_at(t, 1.0)
    turn = (np.abs(rate) > 0.05) & np.isfinite(g[:, 0])
    if gps:
        turn &= v > 3
    r["gyro_turn"] = None
    if turn.sum() >= 8:
        z = g[turn] @ down
        k = (g[turn] * z[:, None]).sum(0) / (z ** 2).sum()
        roll, pitch = tilt_of(k)
        r["gyro_turn"] = dict(roll_deg=roll / DEG, pitch_deg=pitch / DEG, seconds=int(turn.sum()))

    r["accel_yaw"] = None
    if gps and r["gravity"]:
        m = np.isfinite(acc[:, 0]) & np.isfinite(dv) & np.isfinite(v) & (v > 3)
        cent = v * rate
        m &= (np.abs(dv) > 0.4) | (np.abs(cent) > 0.4) | steady
        excited = m & ((np.abs(dv) > 0.6) | (np.abs(cent) > 0.6))
        if excited.sum() >= 20:
            def fit(idx):
                n = len(idx)
                z, o, a, c = np.zeros(n), np.ones(n), dv[idx], cent[idx]
                A = np.concatenate([np.stack([-a, c, o, z], 1), np.stack([-c, -a, z, o], 1)])
                b = np.concatenate([acc[idx, 0], acc[idx, 1]])
                w = np.ones(len(b))
                for _ in range(6):                                   # Huber weights against bumps
                    x = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
                    e = np.abs(b - A @ x)
                    w = np.sqrt(np.minimum(1, 0.5 / np.maximum(e, 1e-9)))
                return np.arctan2(x[1], x[0]), np.hypot(x[0], x[1])
            idx = np.flatnonzero(m)
            yaw, gain = fit(idx)
            blocks = np.array_split(idx, max(2, len(idx) // 30))
            rng = np.random.default_rng(0)
            boot = [fit(np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]))[0] for _ in range(60)]
            r["accel_yaw"] = dict(yaw_deg=yaw / DEG, std_deg=float(np.std(boot) / DEG), gain=float(gain), seconds=int(excited.sum()))
    return r


def agreement(est, sensors):
    """estimator minus each independent angle, degrees"""
    out = []
    if not est or not sensors:
        return out
    roll, pitch, yaw = est["rpy_deg"]
    for name, key in (("gravity", "gravity"), ("gyro turn axis", "gyro_turn")):
        s = sensors[key]
        if s:
            out.append(dict(source=name, axis="pitch", calib=pitch, other=s["pitch_deg"], diff=pitch - s["pitch_deg"]))
            out.append(dict(source=name, axis="roll (never estimated)", calib=roll, other=s["roll_deg"], diff=roll - s["roll_deg"]))
    s = sensors["accel_yaw"]
    if s:
        out.append(dict(source="accelerometer and GPS", axis="yaw", calib=yaw, other=s["yaw_deg"], diff=yaw - s["yaw_deg"], std=s["std_deg"]))
    return out
