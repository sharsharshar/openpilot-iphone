# Drive recording format, version 1

What the app writes while the phone watches a normal drive, and what `experiments/drive_check` reads. Nothing in a
recording controls anything. A recording shows roads, people, number plates and where you were: `drives/` is git
ignored, and recordings are never committed or uploaded by any tool here.

One folder per drive, `Documents/drives/<yyyymmdd-HHMMSS>/`. Every time is in seconds on the phone's host clock
(`CMClockGetHostTimeClock`, `mach_absolute_time`), written with 6 decimals. CSV files have one header line, are flushed
at least once a second, and may end in the middle of a line if the app died. Unknown columns must be ignored.

| file | content |
|---|---|
| `meta.json` | `version` 1, app build, phone model, iOS version, camera format (width, height, frames per second, field of view), camera settings that were asked for and that took effect, model backend, `wall_clock_start` and the host time it belongs to, `ended` true when closed properly |
| `video_000.mov`, ... | HEVC, one file per 60 s, frames exactly as the model saw them (before warping), full range |
| `frames.csv` | `frame,t,segment,index_in_segment,exposure_s,iso,lens_position,fx,fy,cx,cy,dropped_before` one line per recorded frame; `t` is the capture time |
| `model.csv` | `step,frame,t_done,ms,roll,pitch,yaw,v_ego,desired_curvature,desired_accel` one line per model run; the angles are the ones used in the warp, radians, openpilot device frame |
| `outputs.f32` | the raw model output of each step, 2580 little-endian float32, in `model.csv` order |
| `calib.csv` | `t,status,valid_blocks,roll,pitch,yaw,spread_pitch,spread_yaw,height` at every calibration update |
| `imu.csv` | `t,gx,gy,gz,ax,ay,az` 100 Hz, rad/s and m/s^2, Core Motion device axes, raw (gravity included, no bias removed) |
| `gps.csv` | `t,lat,lon,alt,speed,speed_acc,course,course_acc,h_acc,v_acc` SI units and degrees, negative = invalid as Core Location gives it |
| `raw/<burst>/` | `<n>.dng` Bayer photos, plus `raw.csv`: `n,frame,t,exposure_s,iso,file` where `frame` is the nearest line of `frames.csv` |

Axes. openpilot device frame: x forward, y right, z down. Core Motion device frame: x to the right edge, y to the top
edge, z out of the screen. In the mount (screen facing the driver, USB port to the driver's right) that makes
openpilot x = -z, y = -y, z = -x of Core Motion, before the calibration angles.

Values.
- `status`: 0 uncalibrated, 1 calibrated, 2 invalid, 3 recalibrating. Angles and spreads are radians, smoothed.
- `ax,ay,az` keep Core Motion's sign: face up at rest `az` is about -9.81.
- `frame` is -1 for an unrecorded frame.
- `v_ego` is `meta.json` `v_ego_without_fix` when there is no usable fix (3 s old or more, or `speed_acc` 2 m/s or worse).
- After a crash `frames.csv` may name up to about 2 s of frames that are missing from the last movie.
- `meta.json` may have more keys.
