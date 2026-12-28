"""PNG plots: blue = model or phone calibration, orange = driver or sensors. One y axis per panel."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#bbbbbb", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "lines.linewidth": 1.2, "legend.frameon": False, "font.size": 9})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def timing(rec, path):
    t = rec["frames"]["t"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
    ax[0].plot(t[1:] - t[0], np.diff(t) * 1e3, color=BLUE)
    ax[0].set_ylabel("frame interval, ms")
    m = rec["model"]
    if m is not None:
        from recording import frame_rows
        rows = frame_rows(rec, m["frame"])
        ok = rows >= 0
        ax[1].plot(m["t_done"][ok] - t[0], (m["t_done"][ok] - t[rows[ok]]) * 1e3, color=BLUE)
    ax[1].set_ylabel("capture to result, ms")
    ax[1].set_xlabel("s since first frame")
    _save(fig, path)


def calibration(c, sensors, t0, path):
    fig, ax = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for i, name in enumerate(("roll", "pitch", "yaw")):
        ax[i].plot(c["t"] - t0, np.degrees(c[name]), color=BLUE, label="phone calibration", drawstyle="steps-post")
        refs = []
        if sensors:
            g, k, y = sensors["gravity"], sensors["gyro_turn"], sensors["accel_yaw"]
            if i < 2 and g:
                refs.append(("gravity", g[name + "_deg"], ORANGE, "--"))
            if i < 2 and k:
                refs.append(("gyro turn axis", k[name + "_deg"], AQUA, ":"))
            if i == 2 and y:
                refs.append(("accelerometer and GPS", y["yaw_deg"], ORANGE, "--"))
        for label, val, col, ls in refs:
            ax[i].axhline(val, color=col, linestyle=ls, label=label)
        ax[i].set_ylabel(f"{name}, deg")
        ax[i].legend(loc="center right", ncols=3)
    ax[2].set_xlabel("s since first frame")
    _save(fig, path)


def timeseries(s, t0, which, path):
    t = s["t"] - t0
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, height_ratios=(3, 1))
    if which == "curvature":
        a, b, unit = s["k_des_s"], s["k_meas_s"], "curvature, 1/m (right positive)"
    else:
        a, b, unit = s["a_des_s"], s["a_meas"], "acceleration, m/s^2"
    ax[0].plot(t, a, color=BLUE, label="model wanted")
    ax[0].plot(t, b, color=ORANGE, label="driver did")
    ax[0].set_ylabel(unit)
    ax[0].legend(loc="upper right", ncols=2)
    ax[1].plot(t, s["v"], color=MUTED)
    ax[1].set_ylabel("speed, m/s")
    ax[1].set_xlabel("s since first frame (no lag applied)")
    _save(fig, path)


def scatter(s, path):
    v = s["v"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    pairs = [(v ** 2 * s["k_did"], v ** 2 * s["k_des_s"], v > 5, "lateral acceleration v^2 k, m/s^2"),
             (s["a_did"], s["a_des_s"], v > 1, "longitudinal acceleration, m/s^2")]
    for x, (did, want, m, title) in zip(ax, pairs):
        m = m & np.isfinite(did) & np.isfinite(want)
        x.set_title(title)
        x.set_xlabel("driver")
        x.set_ylabel("model")
        if m.any():
            lim = float(max(np.percentile(np.abs(np.concatenate([did[m], want[m]])), 99.5), 0.5))
            x.scatter(did[m], want[m], s=4, color=BLUE, alpha=0.25, linewidths=0)
            x.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=0.8)
            x.set_xlim(-lim, lim)
            x.set_ylim(-lim, lim)
    _save(fig, path)


def lags(lat, lon, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for r, col, name in ((lat, BLUE, "curvature"), (lon, ORANGE, "acceleration")):
        if np.isfinite(r["curve"]).any():
            ax.plot(r["lags"], r["curve"], color=col, label=name)
            if r["lag_s"] is not None:
                ax.axvline(r["lag_s"], color=col, linewidth=0.8, linestyle="--")
    ax.set_xlabel("s the driver is behind the model (negative: driver acts first)")
    ax.set_ylabel("correlation")
    if ax.lines:
        ax.legend()
    _save(fig, path)
