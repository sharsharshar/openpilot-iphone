"""IMU and GPS as time series, in openpilot device axes, and small helpers."""
import numpy as np

# openpilot x, y, z = -z, -y, -x of Core Motion (docs/DRIVE_RECORDING.md)
def to_device(x, y, z):
    return np.stack([-z, -y, -x], -1)


def rot_from_euler(rpy):
    """device from calibrated, Rz(yaw) Ry(pitch) Rx(roll) (openpilot orientation.py)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def tilt_of(down):
    """roll, pitch of the device from the 'down' direction in device axes (positive pitch: camera points down)."""
    d = np.asarray(down, float) / np.linalg.norm(down)
    return float(np.arcsin(np.clip(-d[1], -1, 1))), float(np.arctan2(d[0], d[2]))


def smooth(t, x, seconds, t_out=None):
    """Mean of x over a centred window of the given length, at t_out; NaN where the window has no sample."""
    t_out = t if t_out is None else t_out
    ok = np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(t) == 0:
        return np.full(len(t_out), np.nan)
    c = np.concatenate([[0], np.cumsum(x)])
    a = np.searchsorted(t, t_out - seconds / 2, "left")
    b = np.searchsorted(t, t_out + seconds / 2, "right")
    return np.where(b > a, (c[b] - c[a]) / np.maximum(b - a, 1), np.nan)


def interp(t_out, t, x, max_gap):
    """Linear interpolation that leaves NaN across gaps and outside the data."""
    ok = np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(t) < 2:
        return np.full(len(t_out), np.nan)
    y = np.interp(t_out, t, x)
    i = np.clip(np.searchsorted(t, t_out), 1, len(t) - 1)
    y[(t_out < t[0]) | (t_out > t[-1]) | (t[i] - t[i - 1] > max_gap)] = np.nan
    return y


class GPS:
    def __init__(self, g):
        order = np.argsort(g["t"], kind="stable")
        g = {k: v[order] for k, v in g.items()}
        keep = np.concatenate([[True], np.diff(g["t"]) > 0])
        g = {k: v[keep] for k, v in g.items()}
        self.t = g["t"]
        good = (g["speed"] >= 0) & (g["speed_acc"] >= 0) & (g["speed_acc"] < 2)        # the fixes the app would use
        self.speed = np.where(good, g["speed"], np.nan)
        self.good_fixes = int(good.sum())
        self.alt = np.where(g["v_acc"] > 0, g["alt"], np.nan)
        course = np.where((g["course"] >= 0) & (self.speed > 3), g["course"], np.nan)
        ok = np.isfinite(course)
        self.t_course = self.t[ok]
        self.course = np.unwrap(np.radians(course[ok]))

    def speed_at(self, t, lag=0.0):
        return interp(t + lag, self.t, self.speed, 3.0)

    def accel_at(self, t, lag=0.0, half=1.0):
        return (self.speed_at(t + half, lag) - self.speed_at(t - half, lag)) / (2 * half)

    def yaw_rate_at(self, t, lag=0.0, half=1.0):
        """clockwise from above is positive, like openpilot's yaw (z down)"""
        a = interp(t + lag + half, self.t_course, self.course, 3.0)
        b = interp(t + lag - half, self.t_course, self.course, 3.0)
        return (a - b) / (2 * half)


class IMU:
    def __init__(self, m, gps=None):
        order = np.argsort(m["t"], kind="stable")
        self.t = m["t"][order]
        self.gyro = to_device(m["gx"], m["gy"], m["gz"])[order]
        acc = to_device(m["ax"], m["ay"], m["az"])[order]
        norm = float(np.nanmedian(np.linalg.norm(acc, axis=1)))
        self.unit_note = None
        if 0.7 < norm < 1.3:
            acc = acc * 9.80665
            self.unit_note = "imu.csv acceleration looks like it is in g, not m/s^2 (scaled here)"
        elif not 7 < norm < 13:
            self.unit_note = f"imu.csv acceleration has a typical length of {norm:.2f}, which is not gravity"
        self.acc = acc          # Core Motion sign: points down at rest
        self.bias = np.zeros(3)
        self.bias_from = "none (the car never stood still)"
        if gps is not None:
            still = gps.speed_at(self.t) < 0.3
            still &= np.linalg.norm(self.gyro - np.nanmedian(self.gyro[still], axis=0) if still.any() else self.gyro, axis=1) < 0.02
            if still.sum() > 500:
                self.bias = np.median(self.gyro[still], axis=0)
                self.bias_from = f"{still.sum() / 100:.0f} s standing still"
        self.gyro = self.gyro - self.bias

    def gyro_at(self, t, window=0.05):
        return np.stack([smooth(self.t, self.gyro[:, i], window, t) for i in range(3)], -1)

    def acc_at(self, t, window):
        return np.stack([smooth(self.t, self.acc[:, i], window, t) for i in range(3)], -1)
