# Sensitivity experiments on real driving footage

All numbers below were measured by the scripts in this directory (logs in the scratch directory). Nothing here is a claim about
how the model behaves in a car; it is the same offline replay as the synthetic experiments, but on road video.

## Data
- Source: openpilot's model-replay test segment, route `98395b7c5b27882e|0000002b--2686b5a2d0`, segment 1
  (`fcamera.hevc` narrow road camera, `ecamera.hevc` wide road camera, `rlog.zst`), from the public `openpilotci` blob store.
- Both videos: HEVC, 1344x760, yuv420p, 20 fps (`r_frame_rate` 20/1), 1200 frames each (`ffprobe -count_frames`). Decoded with
  `ffmpeg -pix_fmt nv12 -f rawvideo` (first 600 frames per camera, 0.92 GB each; kept outside the repo).
- Log parsed with pycapnp + zstandard (`extract_log.py`; schemas `log.capnp`, `custom.capnp`, `deprecated.capnp` from openpilot master, `car.capnp` from the opendbc repo).
- Device and sensor from the log: `deviceState.deviceType = mici`, `narrowRoadCameraState.sensor = wideRoadCameraState.sensor = os04c10`.
  openpilot `camera.py` `DEVICE_CAMERAS[("mici","os04c10")]` is `_os_config`: narrow 1344x760 focal 1522*3/4 = 1141.5 px, wide 1344x760 focal 567/4*3 = 425.25 px, principal point at the frame centre (672, 380). Those are the intrinsics used.
- Calibration: `extrinsicsCalibration.rpyCalib` (status `calibrated`, 100 %) = [-1.72e-05, -0.029515, -0.006385] rad, the message valid at the first frame used; it changes by at most 7e-5 rad over the stretch, so it is held constant. The same angles are used for both cameras, as `modeld.py` does.
- Frame alignment: narrow and wide `frameId` are identical for all 1200 frames (1203..2402) and start-of-frame times differ by at most 0.02 ms. Video frame i has frameId 1203+i.
- Stretch used: video frames 0..599 (30 s, continuous, 20 Hz). `carState.vEgo` (interpolated to the camera-state message time) is 11.8 to 22.2 m/s, mean 17.3. Night-time highway with a lead car, cones and a curve.
- Model inputs: `new_img[0]` = narrow camera warped with `op_warp_matrix(K_narrow, rpyCalib, 0)`, `new_img[1]` = wide camera with `op_warp_matrix(K_wide, rpyCalib, 1)`, via `op_frame_to_model_input` (NV12 stride 1344, height 760). `desire` zeros, `traffic_convention` [1,0], `action_t` [0.2,0.5], state from zeros, float32 model.
- Reference: `real_reference_fp32.npz` (keys `frames` uint8 [600,2,6,128,256], `desire`, `traffic_convention`, `action_t`, `outputs` float32 [600,2576]) plus `real_meta.npz` (v_ego, frame ids, rpy), in the scratch directory.
- Warm steps = steps 100..599 (500 steps). "all" = all 600 (real) or all 40 (synthetic; there is no warm-only for 40 steps).

## Warp check
- `op_warp_matrix` (C) vs the oracle `get_warp_matrix`, float32: max abs difference 0 for both cameras.
- C warp vs tinygrad oracle on real frames (frames 0, 300, 599 of each camera, 196608 samples each): 5 of 6 bitwise identical; narrow frame 300 differs in 1 sample by 1 grey level (a rounding tie on a float32 coordinate; not further investigated). Also every one of the 600x2 warped images has only integer values.
- Images (scratch `png/warped_{0,300,599}.png`, narrow left and wide right, 6-channel YUV converted back to RGB, BT.601; and `png/rawY_*.png` for the raw luma): the road is centred, lane markings converge on a vanishing point close to the model-frame principal point. In the narrow image the horizon / vanishing point is at about y = 50-60 of 256 and x = 250-290 of 512 (openpilot's model frame puts it at (256, 47.6)); in the wide image it is at about y = 150-160 (model frame: 151.8) and x = 250. The lead car's tail-lights sit on the horizon near the centre, cones and dashed lane lines are visible and straight where the road is straight. The wide image shows a wider field of view, no bonnet. The footage is dark (night) with strong motion blur on near objects. I judged this by eye; I did not measure the vanishing point numerically.

## Is the model seeing a road? (float32 model, state from zeros)

### Statistics (from `build_reference.py`; log `build_reference.log` in scratch)
Lane-line probabilities (outer-left, inner-left, inner-right, outer-right), mean over steps:
- real, warm: 0.034, 0.852, 0.942, 0.234 (inner lines min 0.255 / 0.751, max 0.993 / 0.991)
- real, all 600: 0.049, 0.806, 0.935, 0.248
- synthetic, 40 steps: 0.013, 0.047, 0.019, 0.002 (max 0.254 on any line)

Plan speed at t=0 against logged vEgo (warm steps): mean difference +0.34 m/s, mean abs 0.51, RMS 0.62, max abs 1.59, correlation 0.987. First 100 steps: mean abs 0.68. Synthetic plan speed at t=0 averages 4.2 m/s (range 0.96..7.49); the synthetic input has no speed.

Lead probability: real warm mean 0.895 (max 0.999); synthetic mean 0.306 (max 0.595).

Evolution (mean per 100 steps, vEgo / plan v(t=0)): 21.6/21.0, 21.0/21.3, 18.5/19.0, 16.0/16.4, 12.5/13.4, 13.9/13.5 m/s. Lane probabilities stay high on the inner lines throughout (0.58 in the first 100 steps while the state warms up, then 0.67 to 0.95). Lead probability 0.96, 1.00, 1.00, 1.00, 0.94, 0.54 per 100 steps. Mean desired curvature goes -0.0009, -0.0006, -0.0025, +0.0002, +0.0055, +0.0074 1/m (positive curvature is left in openpilot's convention; the road bends that way after about step 400; plan y at 10 s goes from about -6/-32 m to +49 m; sign convention as in openpilot).

Against the device's own `modelV2` (different model version, matched by frameId, 500 warm steps; loose comparison only):
- speed at t=0: mean abs difference 0.43 m/s, correlation 0.994 (device vs vEgo: 0.39 m/s mean abs)
- plan x at 10 s: 144.5 m (device) vs 144.1 m (ours), correlation 0.950
- plan y at 10 s: mean abs difference 3.9 m (our mean abs 23.3 m, device 22.3 m), correlation 0.986
- desired curvature: mean abs difference 0.00026 1/m (typical magnitude 0.0033), correlation 0.998
- desired acceleration: mean abs difference 0.14 m/s^2 (typical magnitude 0.31), correlation 0.850
- inner lane-line probabilities: device 0.847 / 0.928, ours 0.852 / 0.942; lead probability device 0.924, ours 0.895 (correlation 0.951)
These device-vs-ours differences are a yardstick: two different model versions fed (nearly) the same video differ by about this much.

## Scale for the driving-relevant columns
- openpilot's `model_replay.py` compares replay output with a stored reference. On a PC it ignores `position`, lane lines, road edges, leads and path coefficients and compares the rest with tolerance 0.3 (`compare_logs`: `|a-b| <= max(0.3, 0.3*max(|a|,|b|))`), which includes `desiredCurvature` and `desiredAcceleration`; on the device the tolerance is the log-compare EPSILON (effectively exact). So upstream's own PC tolerance is very loose, and its exact on-device check is a regression test, not a driving requirement.
- Curvature to lateral acceleration: a curvature error of d (1/m) at speed v is a lateral acceleration error of v^2 d. At 17 m/s, 0.001 1/m is 0.29 m/s^2; at 22 m/s, 0.48 m/s^2. Acceleration is already in m/s^2.
- I did not find an openpilot number that says what plan-position or lane-probability error is acceptable, so those columns are reported without a threshold.

## Float16 model vs float32 reference
The raw numbers are for `models/driving_supercombo.onnx` run on the same frames, state from zeros, compared with the float32 reference.
Note on the synthetic baseline: the task text and earlier docs give worst 1.71 / mean 0.010 for float16 on synthetic frames. That is the difference between the stored `reference/driving_reference.npz` (float16 outputs generated earlier) and the float32 reference; I reproduced it (1.714 / 0.0254 worst step mean / 0.01025). A fresh float16 run on this machine (onnxruntime 1.32.0) gives 0.351 / 0.0057 / 0.00318 against the float32 reference, and differs from the stored float16 reference by 1.625 / 0.0219 / 0.0096. So the float16 CPU result is not reproducible between runs of different environments, and the synthetic comparison below uses the fresh run. I did not find out which part of the environment changed.

## Reading the tables
Real warm = steps 100..599; synthetic = all 40 steps with a fixed speed of 15 m/s for the action calculation (the synthetic data has no speed). Differences are absolute values; "driving" tables show mean / worst over the steps. "plan x/y" are forward and lateral position in metres at T_IDXS[14] = 1.91 s and T_IDXS[32] = 10 s. Lane-line probability difference is taken per line and averaged over the 4 lines. The "float16 weights (what ships today)" row in the compression table is 0 by construction: the float32 model is an exact upcast of the float16 weights.
The raw "real all steps" columns equal what the unmodified `gelu_variants.py` and `quantize_study.py` print on the real reference (checked: the logs `existing_gelu.log` and `existing_quant.log` match, run through `run_existing.py`, which only turns the npz into in-memory arrays because those scripts re-read the whole 1.2 GB frames array at every step when given an npz).


### Float16 model vs float32 reference: raw output differences (all 2576 outputs)

| variant | real warm: worst / worst-step-mean / mean | real all steps | synthetic (40 steps) |
|---|---|---|---|
| float16 model (original ONNX) | 0.179 / 0.0025 / 0.00098 | 0.216 / 0.0033 / 0.00098 | 0.351 / 0.0057 / 0.00318 |

### Float16 model vs float32 reference: driving-relevant differences, mean / worst over steps (real = warm steps 100-599; synthetic = all 40, speed assumed 15 m/s)

| variant | data | curvature (1/m) | accel (m/s^2) | plan x @1.9s (m) | plan y @1.9s (m) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob |
|---|---|---|---|---|---|---|---|---|---|
| float16 model (original ONNX) | real | 1e-06 / 1.5e-05 | 0.0042 / 0.018 | 0.0062 / 0.019 | 0.00029 / 0.0027 | 0.026 / 0.072 | 0.0078 / 0.051 | 0.00025 / 0.0023 | 3.8e-05 / 0.00093 |
| float16 model (original ONNX) | synthetic | 1.5e-06 / 5.7e-06 | 0.001 / 0.0022 | 0.021 / 0.046 | 0.00047 / 0.0018 | 0.093 / 0.22 | 0.0053 / 0.016 | 7.2e-05 / 0.0013 | 0.00082 / 0.0024 |

### GELU variants (float32 model): raw output differences (all 2576 outputs)

| variant | real warm: worst / worst-step-mean / mean | real all steps | synthetic (40 steps) |
|---|---|---|---|
| tanh form (as shipped) | 0.000 / 0.0000 / 0.00000 | 0.000 / 0.0000 / 0.00000 | 0.000 / 0.0000 / 0.00000 |
| exact erf form | 1.438 / 0.0162 / 0.00438 | 1.438 / 0.0162 / 0.00421 | 3.498 / 0.0492 / 0.02235 |
| x * sigmoid(1.702 x) | 71.878 / 0.7897 / 0.26480 | 71.878 / 0.7897 / 0.24649 | 132.152 / 2.2474 / 1.27011 |
| piecewise linear, 8 segments | 191.214 / 4.9058 / 2.71129 | 191.214 / 4.9058 / 2.65623 | 294.453 / 4.6469 / 3.61326 |
| piecewise linear, 16 segments | 91.414 / 2.2163 / 0.82730 | 91.414 / 2.2163 / 0.77570 | 189.540 / 2.5848 / 1.58891 |
| piecewise linear, 32 segments | 65.827 / 0.7836 / 0.24067 | 65.827 / 0.7836 / 0.23079 | 135.559 / 2.0200 / 0.82674 |
| piecewise linear, 64 segments | 22.391 / 0.2402 / 0.07010 | 22.391 / 0.2402 / 0.06622 | 45.073 / 0.6699 / 0.25558 |

### GELU variants (float32 model): driving-relevant differences, mean / worst over steps (real = warm steps 100-599; synthetic = all 40, speed assumed 15 m/s)

| variant | data | curvature (1/m) | accel (m/s^2) | plan x @1.9s (m) | plan y @1.9s (m) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob |
|---|---|---|---|---|---|---|---|---|---|
| tanh form (as shipped) | real | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tanh form (as shipped) | synthetic | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| exact erf form | real | 2.3e-06 / 1.7e-05 | 0.002 / 0.0056 | 0.011 / 0.048 | 0.0014 / 0.0087 | 0.12 / 0.66 | 0.066 / 0.35 | 0.00075 / 0.014 | 0.00034 / 0.0094 |
| exact erf form | synthetic | 1.6e-05 / 3.8e-05 | 0.0036 / 0.0076 | 0.08 / 0.26 | 0.0038 / 0.0081 | 0.4 / 1.1 | 0.027 / 0.073 | 0.00026 / 0.0027 | 0.0028 / 0.008 |
| x * sigmoid(1.702 x) | real | 0.00014 / 0.0012 | 0.094 / 0.61 | 0.93 / 3.6 | 0.098 / 0.66 | 7.3 / 56 | 3.9 / 22 | 0.037 / 0.38 | 0.017 / 0.36 |
| x * sigmoid(1.702 x) | synthetic | 0.00069 / 0.0023 | 0.076 / 0.25 | 11 / 24 | 0.18 / 0.37 | 56 / 1.2e+02 | 1.9 / 5.5 | 0.045 / 0.2 | 0.14 / 0.31 |
| piecewise linear, 8 segments | real | 0.0056 / 0.013 | 0.3 / 1.4 | 5.8 / 12 | 2.3 / 5 | 42 / 98 | 37 / 82 | 0.21 / 0.78 | 0.89 / 1 |
| piecewise linear, 8 segments | synthetic | 0.0056 / 0.0089 | 0.17 / 0.36 | 27 / 39 | 2 / 3.4 | 1.3e+02 / 1.9e+02 | 14 / 29 | 0.27 / 0.81 | 0.16 / 0.47 |
| piecewise linear, 16 segments | real | 0.00035 / 0.0024 | 0.19 / 1 | 2.8 / 7.5 | 0.14 / 0.9 | 22 / 91 | 8.1 / 31 | 0.15 / 0.47 | 0.14 / 0.49 |
| piecewise linear, 16 segments | synthetic | 0.00066 / 0.0012 | 0.14 / 0.22 | 13 / 37 | 0.25 / 0.68 | 63 / 1.9e+02 | 3.6 / 9.9 | 0.11 / 0.33 | 0.12 / 0.43 |
| piecewise linear, 32 segments | real | 0.00013 / 0.00056 | 0.071 / 0.39 | 0.73 / 1.8 | 0.068 / 0.24 | 5.2 / 29 | 2.5 / 17 | 0.035 / 0.44 | 0.019 / 0.26 |
| piecewise linear, 32 segments | synthetic | 0.00036 / 0.0011 | 0.078 / 0.28 | 4.3 / 11 | 0.13 / 0.38 | 20 / 56 | 1.2 / 3.5 | 0.032 / 0.19 | 0.068 / 0.19 |
| piecewise linear, 64 segments | real | 4e-05 / 0.00025 | 0.024 / 0.1 | 0.15 / 0.64 | 0.019 / 0.12 | 1.6 / 12 | 0.65 / 4.4 | 0.013 / 0.16 | 0.0041 / 0.087 |
| piecewise linear, 64 segments | synthetic | 0.00012 / 0.00052 | 0.03 / 0.082 | 0.89 / 2.9 | 0.034 / 0.13 | 4.4 / 14 | 0.21 / 0.75 | 0.0048 / 0.05 | 0.028 / 0.086 |

### Weight compression (float32 model, weights replaced): raw output differences (all 2576 outputs)

| variant | real warm: worst / worst-step-mean / mean | real all steps | synthetic (40 steps) |
|---|---|---|---|
| float16 weights (what ships today) | 0.000 / 0.0000 / 0.00000 | 0.000 / 0.0000 / 0.00000 | 0.000 / 0.0000 / 0.00000 |
| 8-bit linear, per output channel | 72.610 / 0.6056 / 0.13609 | 72.610 / 0.6056 / 0.12901 | 75.860 / 1.1822 / 0.69808 |
| 8-bit linear, per tensor | 177.093 / 4.1258 / 2.09063 | 177.093 / 4.1258 / 1.98945 | 263.918 / 3.9920 / 3.13864 |
| 8-bit lookup table (256 values per tensor) | 210.124 / 3.8395 / 1.56232 | 243.617 / 3.8395 / 1.54159 | 138.923 / 2.9935 / 1.42448 |
| 6-bit lookup table (64 values) | 240.245 / 5.1016 / 3.28074 | 248.418 / 5.1016 / 3.27792 | 110.477 / 1.9719 / 1.32202 |
| 4-bit lookup table (16 values) | 169.198 / 4.4828 / 3.10374 | 198.577 / 4.4828 / 3.14147 | 175.943 / 2.4572 / 2.06762 |

### Weight compression (float32 model, weights replaced): driving-relevant differences, mean / worst over steps (real = warm steps 100-599; synthetic = all 40, speed assumed 15 m/s)

| variant | data | curvature (1/m) | accel (m/s^2) | plan x @1.9s (m) | plan y @1.9s (m) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob |
|---|---|---|---|---|---|---|---|---|---|
| float16 weights (what ships today) | real | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| float16 weights (what ships today) | synthetic | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 8-bit linear, per output channel | real | 6.8e-05 / 0.00044 | 0.15 / 0.27 | 0.26 / 1.5 | 0.022 / 0.14 | 4.6 / 33 | 1.7 / 12 | 0.02 / 0.21 | 0.0092 / 0.15 |
| 8-bit linear, per output channel | synthetic | 0.00022 / 0.00073 | 0.053 / 0.088 | 1.5 / 4.2 | 0.068 / 0.23 | 6.7 / 19 | 0.91 / 4.2 | 0.0061 / 0.077 | 0.077 / 0.23 |
| 8-bit linear, per tensor | real | 0.0022 / 0.0065 | 3.6 / 4.9 | 12 / 23 | 1.2 / 3.4 | 90 / 1.8e+02 | 28 / 73 | 0.49 / 0.98 | 0.16 / 0.82 |
| 8-bit linear, per tensor | synthetic | 0.0037 / 0.0061 | 2.7 / 4.3 | 31 / 48 | 1.6 / 2.9 | 1.5e+02 / 2.4e+02 | 31 / 40 | 0.085 / 0.29 | 0.14 / 0.51 |
| 8-bit lookup table (256 values per tensor) | real | 0.0014 / 0.0079 | 0.32 / 1.3 | 9.6 / 36 | 0.71 / 3 | 54 / 1.8e+02 | 15 / 54 | 0.22 / 0.96 | 0.35 / 0.7 |
| 8-bit lookup table (256 values per tensor) | synthetic | 0.0011 / 0.0034 | 0.86 / 1.3 | 8.4 / 15 | 0.42 / 1.4 | 54 / 91 | 1.6 / 6.3 | 0.074 / 0.23 | 0.25 / 0.53 |
| 6-bit lookup table (64 values) | real | 0.0033 / 0.014 | 0.42 / 1.5 | 30 / 41 | 1.3 / 4.7 | 1.3e+02 / 2e+02 | 23 / 72 | 0.49 / 0.96 | 0.33 / 0.69 |
| 6-bit lookup table (64 values) | synthetic | 0.0019 / 0.0042 | 1 / 1.6 | 4.7 / 10 | 0.61 / 1.6 | 32 / 63 | 10 / 23 | 0.019 / 0.25 | 0.14 / 0.35 |
| 4-bit lookup table (16 values) | real | 0.0042 / 0.018 | 0.38 / 0.91 | 23 / 35 | 1.5 / 5.4 | 92 / 1.6e+02 | 25 / 70 | 0.42 / 0.97 | 0.31 / 0.68 |
| 4-bit lookup table (16 values) | synthetic | 0.0029 / 0.0055 | 1.3 / 1.9 | 7.7 / 15 | 0.64 / 1.6 | 41 / 83 | 9.7 / 18 | 0.25 / 0.8 | 0.27 / 0.6 |

## Observations (read off the tables above)
- Float16 model: real warm worst raw difference 0.179, mean 0.00098; driving-relevant: curvature 1e-6 mean / 1.5e-5 worst 1/m, acceleration 0.004 / 0.018 m/s^2, plan position at 10 s 0.03 / 0.07 m forward.
- GELU: the exact (erf) form gives raw worst 1.44 / mean 0.0044 on real against 3.50 / 0.022 on synthetic; driving: curvature 2e-6 mean / 1.7e-5 worst, acceleration 0.002 / 0.006, plan x at 10 s 0.12 / 0.66 m, lane probability 0.0008 / 0.014. The sigmoid approximation gives raw 71.9 / 0.265 (synthetic 132 / 1.27); driving: curvature 1.4e-4 mean / 1.2e-3 worst, acceleration 0.09 / 0.61, plan x at 10 s 7.3 / 56 m, lane probability 0.037 / 0.38. Piecewise-linear GELU improves with segment count (64 segments: curvature 4e-5 / 2.5e-4, acceleration 0.024 / 0.10, plan y at 10 s 0.65 / 4.4 m, lane probability 0.013 / 0.16; 8 segments is badly off: curvature 0.0056 mean, lead probability off by 0.89 on average).
- Weight compression: 8-bit per output channel gives raw 72.6 / 0.129 on real (synthetic 75.9 / 0.70); driving: curvature 6.8e-5 mean / 4.4e-4 worst, acceleration 0.15 / 0.27, plan x at 10 s 4.6 / 33 m, lane probability 0.020 / 0.21. 8-bit per tensor and the 8/6/4-bit lookup tables are much worse (curvature mean 1.4e-3 to 4.2e-3 1/m, lane-probability mean 0.22 to 0.49; plan x at 10 s mean 54 to 130 m). Per-tensor 8-bit acceleration mean 3.6 m/s^2.
- Raw (absolute) sensitivity on real footage is lower than on synthetic for float16 (about 2x worst, 3x mean), the GELU variants (1.5x to 2.4x worst, 1.3x to 5x mean) and 8-bit per channel (similar worst, 5x lower mean). It is not lower for the lookup tables: 6-bit and 4-bit have a larger mean raw difference on real (3.28, 3.14) than on synthetic (1.32, 2.07), and 8-bit LUT is about the same (1.54 vs 1.42). So on real footage the model is still highly sensitive to coarse weight compression and to a crude GELU, and the sensitivity to GELU form and float16 is smaller than the synthetic numbers suggested but not absent.
- Yardstick from the device comparison (two model versions on the same video): curvature 2.6e-4 mean abs, acceleration 0.14 m/s^2, plan y at 10 s 3.9 m. Variants with mean differences well below these: float16, exact GELU. Variants at or above them: sigmoid GELU (accel worst 0.61), 8-bit per channel (acceleration mean 0.15, plan x at 10 s up to 33 m), 64-segment PWL (y at 10 s worst 4.4 m), and everything else.

## More clips

The question: do the conclusions from the one night-highway clip hold on other footage? Five more segments were found, a reference was built for each
with the same pipeline (generalised, see Files), the same sanity checks were run, and the same sensitivity study was repeated on each. All numbers below were
measured by the scripts in this directory; the per-clip data (video, logs, references, `sens_*.json`) lives in a scratch directory outside the repo.

### Where the segments came from
- The openpilot process-replay list (`selfdrive/test/process_replay/test_processes.py`, copy in the scratch directory) names 17 real-car segments (and a set of regenerated `regen...` ones). I sent HTTP HEAD requests for
  `fcamera.hevc`, `ecamera.hevc`, `rlog.zst`, `rlog.bz2` (and `qlog.zst`) for each under `https://commadataci.blob.core.windows.net/openpilotci/<dongle>/<route>/<segment>/`.
  - Single road camera only (`ecamera.hevc` is 404; 2021 recordings, probably comma two or early tici, not checked; logs are `rlog.bz2`): HYUNDAI Sonata, TOYOTA Prius, TOYOTA RAV4, HONDA Civic, HONDA Accord, CHRYSLER Pacifica, NISSAN X-Trail, VOLKSWAGEN Golf. Not usable.
  - Both cameras and a log: HYUNDAI2 (Kia EV6), TOYOTA3 (Corolla TSS2), RAM, SUBARU, GM (Bolt EUV), MAZDA, FORD, RIVIAN, TESLA (Model Y). Logs are `rlog.bz2` for the 2021 to 2023 recordings (Python's `bz2`; `extract_log.py` now accepts both) and `rlog.zst` for TOYOTA3, RIVIAN and TESLA.
  - Not built although they qualify: SUBARU (daylight overcast highway at 32 m/s; sensor field unknown = AR0231), FORD (dusk/night, 6 to 16 m/s then 30 m/s), RIVIAN (night highway, 25 to 28 m/s; about the same condition as the first clip) and MAZDA (narrow has 1201 frames and the narrow/wide frame ids are offset by one; upstream's own comment calls its sensor timing bad; not used). I stopped at five clips for time and disk.
  - Five of the `regen...` segments in the list (2024/2025) that I probed have `rlog.zst` only, no video. The `tools/replay` demo route `a2a0ccea32023010|2023-07-27--13-01-19` (segments 0 and 1): all five file names are 404 in `openpilotci`.
- Hugging Face: `commaai/commaCarSegments` (the dataset upstream's tooling refers to; manifest 9.4 MB) contains `rlog.zst` only, by its README structure, so there is no video. I did not look at other comma datasets (comma2k19 is known to have one road camera on a different device; commaVQ is tokenised video), so "no other source" is not established.
- The GitHub API is blocked for the commaai organisation; not used. No host other than the ones named in the task was needed, and none was refused.

### Clips
Each is the first 600 frames (30 s, 20 Hz) of a 1200-frame (60 s) segment; narrow and wide video both have 1200 frames and identical frame ids (ffprobe `-count_frames`, `frameId` from the log). Steps 100..599 are "warm", as before.
Intrinsics are from openpilot's `DEVICE_CAMERAS` (`rf_common.camera_config`): `_os_config` (1344x760, narrow f 1141.5, wide f 425.25) for the mici/os04c10 clips, `_ar_ox_config` (1928x1208, narrow f 2648, wide f 567) for tici/tizi with ar0231/ox03c10. Principal point at the frame centre. Calibration: `extrinsicsCalibration.rpyCalib` where the log has it; the four older logs have only `liveCalibration.rpyCalib`, used the same way (status reads `uncalibrated` with `calPerc` 100 in those logs, as parsed with the master schema; the angles are steady, spread over the 30 s at most 1.4e-5 to 1e-4 rad). One angle triple for both cameras, as before.

| name | route | device / sensor | video | vEgo over the 600 frames (min / mean / max, m/s) | conditions (from the frames and the speed trace) |
|---|---|---|---|---|---|
| original | `98395b7c5b27882e\|0000002b--2686b5a2d0` seg 1 | mici / os04c10 | 1344x760 | 11.8 / 17.3 / 22.2 | night highway, lead car, cones, a curve |
| tesla | `aebd8f1d4ea16066\|000002d8--5850d3ea5c` seg 2 (Tesla Model Y) | mici / os04c10 (same device and sensor as the original) | 1344x760 | 1.3 / 15.4 / 27.5 | daylight; decelerates from 27 m/s to about 1.7 m/s on an arterial road towards a junction with traffic lights (visible in frame 300), lead vehicle at the end |
| gm | `376bf99325883932\|2022-10-27--13-41-22` seg 1 (Chevrolet Bolt EUV) | tici (initData) / ox03c10 | 1928x1208 | 3.3 / 6.4 / 9.9 | daylight residential streets, double yellow line, no right lane line, sharp turns (|curvature| up to 0.06 1/m), stop line |
| toyota3 | `8011d605be1cbb77\|000000cc--8e8d8ec716` seg 6 (Corolla TSS2) | tizi / ox03c10 | 1928x1208 | 30.1 / 30.3 / 30.5 | dusk/daylight freeway at constant 30 m/s, adjacent traffic, gentle curve at the start, an exit ramp visible in frame 300 |
| ram | `17fc16d840fe9d21\|2023-04-26--13-28-44` seg 5 (Ram 1500) | tici (initData) / ox03c10 | 1928x1208 | 5.6 / 17.5 / 24.8 | daylight highway, then a slow turn at about 7 m/s (curvature up to 0.05 1/m), then back to 15 m/s; lead vehicle part of the time |
| hyundai2 | `d545129f3ca90f28\|2022-11-07--20-43-08` seg 3 (Kia EV6) | tici (initData) / ar0231 | 1928x1208 | 6.7 / 11.8 / 13.2 | night, lit urban road, double yellow on the left only, lead car throughout; a different sensor (AR0231) |

Device/sensor/stats were read from the logs. "tici (initData)": `deviceState.deviceType` is unknown in those older logs, so `initData.deviceType` was used (the config is the same for tici, tizi and unknown with these sensors).
The sensor comes from `cameraState.sensor` in each log (gm, ram: ox03c10; hyundai2: ar0231).

### Sanity results per clip (float32 model, state from zeros; `build_reference.py`, logs `build_reference.log` in each clip directory)
Warps were judged by eye from `png/warped_{0,300,599}.png` (narrow left, wide right), and plan speed and the device's own `modelV2` were compared numerically. None of the five clips failed.

| clip | warp seen by eye | C matrix vs oracle | C warp vs tinygrad oracle (6 frames, 196,608 samples each) | inner lane-line prob (L / R), warm mean | lead prob, warm mean | plan v(t=0) minus vEgo, warm: mean abs / corr | vs device modelV2 (500 warm steps) |
|---|---|---|---|---|---|---|---|
| original | road centred, VP near model centre | 0 | 5 of 6 identical, 1 sample off by 1 | 0.852 / 0.942 | 0.895 | 0.51 / 0.987 | speed 0.43 m/s corr 0.994; y@10s 3.9 m corr 0.986; curvature corr 0.998 |
| tesla | road centred; lane edge, dashes, junction vanish at horizon in both views | 0 | 2 of 6 identical, the other 4 differ in 1 sample (grey-level differences 11, 9, 1, 3) | 0.829 / 0.801 | 0.746 | 0.39 / 0.999 | speed 0.16 m/s corr 1.000; y@10s 0.46 m corr 0.991; curvature 1.5e-4 corr 0.971; accel 0.04 corr 0.996 |
| gm | double yellow converges at the horizon in frame 0; frame 300 is mid-turn facing a wall, frame 599 at a stop line with the cross street visible; horizon plausible in both views | 0 | 5 of 6 identical, 1 sample off by 4 | 0.277 / 0.059 (weak lines: device model 0.345 / 0.042) | 0.076 | 0.49 / 0.964 | speed 0.42 m/s corr 0.966; y@10s 9.8 m corr 0.916; lead corr 0.48; no `modelV2.action` in this log |
| toyota3 | freeway lines converge at the horizon, lead cars and gantry sit on it | 0 | 3 of 6 identical (all wide), narrow off by 2 to 3 samples (diff up to 4) | 0.976 / 0.918 | 0.013 | 0.19 / not defined (speed constant; corr -0.09) | speed 0.60 m/s; y@10s 1.1 m corr 0.994; curvature 5e-5 corr 0.991 |
| ram | lane lines and lead truck as expected; bonnet is outside the cropped model view | 0 | 1 of 6 identical, the others off by 1 to 3 samples (diff up to 3) | 0.661 / 0.677 | 0.327 | 0.56 / 0.996 | speed 1.7 m/s corr 0.993 (device vs vEgo 2.1 m/s); y@10s 7.5 m corr 0.787; no `modelV2.action` |
| hyundai2 | double yellow and lead tail-lights at the horizon, dark; the bottom rows of the narrow image repeat the last source row (the warp samples below the frame edge) | 0 | 0 of 6 identical, 1 to 4 samples off (diff up to 4) | 0.934 / 0.109 (device model 0.967 / 0.192) | 0.980 | 0.30 / 0.979 | speed 0.73 m/s corr 0.947; y@10s 0.43 m corr 0.94; no `modelV2.action` |

All 600 x 2 warped images are integer-valued in every clip. The scripts print the oracle mismatches (a rounding tie on a float32 coordinate is the likely cause, as for the original clip; not traced).
Where the original clip's statistics are quoted they are the ones in the section above; re-running the generalised scripts on the first clip reproduced `real_reference_fp32.npz`, `real_meta.npz`, `log.pkl` fields and the fixtures bit for bit (np.array_equal / cmp).

### Sensitivity results across clips
Same variants and metrics as above, computed by the unchanged `sensitivity.py` with `RF_SCRATCH` pointing at each clip directory (it runs the original ONNX float16 model and the variants against that clip's float32 reference, and again against the synthetic reference, which gave the same synthetic numbers every time).
`compare_clips.py` prints these tables. The PWL 8 and 16 segment and the 8/6/4-bit lookup-table rows are in each clip's `sens_*.json`; only a subset is in the tables below (PWL 8/16 are worse than 32 on every clip).
Column "original" is the first clip. 500 warm steps per clip.

##### Mean over the 500 warm steps of |variant - float32 reference|

**raw output difference over all 2576 outputs**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00098 | 0.0008 | 0.0013 | 0.0011 | 0.001 | 0.00069 |
| exact erf form | 0.0044 | 0.0036 | 0.0067 | 0.0024 | 0.0046 | 0.0021 |
| x * sigmoid(1.702 x) | 0.26 | 0.23 | 0.5 | 0.14 | 0.31 | 0.15 |
| piecewise linear, 64 segments | 0.07 | 0.051 | 0.11 | 0.039 | 0.066 | 0.046 |
| piecewise linear, 32 segments | 0.24 | 0.17 | 0.41 | 0.16 | 0.24 | 0.14 |
| 8-bit linear, per output channel | 0.14 | 0.095 | 0.16 | 0.06 | 0.13 | 0.065 |
| 8-bit linear, per tensor | 2.1 | 2.1 | 3.1 | 2.1 | 1.9 | 2.3 |
| 8-bit lookup table (256 values per tensor) | 1.6 | 0.89 | 1.7 | 0.71 | 1.2 | 0.84 |
| 6-bit lookup table (64 values) | 3.3 | 2.5 | 2.8 | 5.2 | 3.3 | 2.4 |
| 4-bit lookup table (16 values) | 3.1 | 3.3 | 3.7 | 3.6 | 3.2 | 2.3 |

**desired curvature (1/m)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 1e-06 | 7.4e-07 | 8e-06 | 1.3e-07 | 4.1e-06 | 6.4e-07 |
| exact erf form | 2.3e-06 | 3.2e-06 | 2.6e-05 | 5.5e-07 | 1e-05 | 2.5e-06 |
| x * sigmoid(1.702 x) | 0.00014 | 0.0002 | 0.0028 | 2.4e-05 | 0.0011 | 0.00015 |
| piecewise linear, 64 segments | 4e-05 | 3.4e-05 | 0.00042 | 8.9e-06 | 0.0002 | 3.7e-05 |
| piecewise linear, 32 segments | 0.00013 | 9.4e-05 | 0.0018 | 2.5e-05 | 0.00077 | 0.00011 |
| 8-bit linear, per output channel | 6.8e-05 | 0.00013 | 0.00055 | 1.5e-05 | 0.00029 | 5.2e-05 |
| 8-bit linear, per tensor | 0.0022 | 0.0036 | 0.023 | 0.001 | 0.0098 | 0.002 |
| 8-bit lookup table (256 values per tensor) | 0.0014 | 0.00037 | 0.02 | 7.8e-05 | 0.0071 | 0.00076 |
| 6-bit lookup table (64 values) | 0.0033 | 0.00088 | 0.024 | 0.00031 | 0.012 | 0.0013 |
| 4-bit lookup table (16 values) | 0.0042 | 0.021 | 0.036 | 0.0031 | 0.02 | 0.0019 |

**desired acceleration (m/s^2)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.0042 | 0.0029 | 0.0019 | 0.0055 | 0.0041 | 0.003 |
| exact erf form | 0.002 | 0.0024 | 0.0018 | 0.001 | 0.0026 | 0.00089 |
| x * sigmoid(1.702 x) | 0.094 | 0.16 | 0.12 | 0.023 | 0.17 | 0.044 |
| piecewise linear, 64 segments | 0.024 | 0.028 | 0.031 | 0.0054 | 0.022 | 0.023 |
| piecewise linear, 32 segments | 0.071 | 0.095 | 0.12 | 0.011 | 0.092 | 0.052 |
| 8-bit linear, per output channel | 0.15 | 0.2 | 0.23 | 0.27 | 0.2 | 0.19 |
| 8-bit linear, per tensor | 3.6 | 3.3 | 2.6 | 2.7 | 3.2 | 3.2 |
| 8-bit lookup table (256 values per tensor) | 0.32 | 0.5 | 0.57 | 0.39 | 0.53 | 0.3 |
| 6-bit lookup table (64 values) | 0.42 | 1.1 | 0.65 | 0.061 | 1.3 | 0.67 |
| 4-bit lookup table (16 values) | 0.38 | 0.32 | 1.2 | 0.94 | 1.2 | 0.5 |

**plan x at 10 s (m)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.026 | 0.018 | 0.014 | 0.062 | 0.025 | 0.017 |
| exact erf form | 0.12 | 0.091 | 0.067 | 0.062 | 0.092 | 0.078 |
| x * sigmoid(1.702 x) | 7.3 | 6.3 | 4.4 | 3.4 | 6.5 | 5.4 |
| piecewise linear, 64 segments | 1.6 | 1.1 | 1.2 | 0.89 | 0.96 | 1.5 |
| piecewise linear, 32 segments | 5.2 | 4.4 | 4.2 | 4 | 4.4 | 3.3 |
| 8-bit linear, per output channel | 4.6 | 2.1 | 0.97 | 0.68 | 2.3 | 3.1 |
| 8-bit linear, per tensor | 90 | 1.4e+02 | 1.4e+02 | 41 | 94 | 1.5e+02 |
| 8-bit lookup table (256 values per tensor) | 54 | 48 | 21 | 9 | 43 | 37 |
| 6-bit lookup table (64 values) | 1.3e+02 | 73 | 41 | 2.9e+02 | 1.1e+02 | 73 |
| 4-bit lookup table (16 values) | 92 | 83 | 73 | 1.5e+02 | 45 | 48 |

**plan y at 10 s (m)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.0078 | 0.002 | 0.0085 | 0.0045 | 0.0082 | 0.00048 |
| exact erf form | 0.066 | 0.01 | 0.043 | 0.013 | 0.046 | 0.0019 |
| x * sigmoid(1.702 x) | 3.9 | 0.49 | 3.9 | 0.59 | 3.7 | 0.16 |
| piecewise linear, 64 segments | 0.65 | 0.16 | 0.65 | 0.12 | 0.51 | 0.044 |
| piecewise linear, 32 segments | 2.5 | 0.6 | 3.2 | 0.39 | 2 | 0.13 |
| 8-bit linear, per output channel | 1.7 | 0.54 | 1.2 | 0.36 | 1.5 | 0.19 |
| 8-bit linear, per tensor | 28 | 16 | 32 | 27 | 24 | 21 |
| 8-bit lookup table (256 values per tensor) | 15 | 1.9 | 17 | 4.2 | 13 | 0.7 |
| 6-bit lookup table (64 values) | 23 | 5.5 | 21 | 10 | 17 | 1.2 |
| 4-bit lookup table (16 values) | 25 | 32 | 38 | 23 | 33 | 3.2 |

**lane-line probability**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00025 | 0.00017 | 8e-05 | 0.00011 | 0.00011 | 0.00017 |
| exact erf form | 0.00075 | 0.00065 | 0.00029 | 0.00073 | 0.00047 | 0.00038 |
| x * sigmoid(1.702 x) | 0.037 | 0.037 | 0.014 | 0.045 | 0.029 | 0.016 |
| piecewise linear, 64 segments | 0.013 | 0.009 | 0.0076 | 0.0085 | 0.0084 | 0.0081 |
| piecewise linear, 32 segments | 0.035 | 0.031 | 0.022 | 0.038 | 0.032 | 0.027 |
| 8-bit linear, per output channel | 0.02 | 0.016 | 0.0068 | 0.011 | 0.012 | 0.011 |
| 8-bit linear, per tensor | 0.49 | 0.44 | 0.098 | 0.68 | 0.41 | 0.28 |
| 8-bit lookup table (256 values per tensor) | 0.22 | 0.18 | 0.12 | 0.23 | 0.099 | 0.28 |
| 6-bit lookup table (64 values) | 0.49 | 0.49 | 0.086 | 0.68 | 0.41 | 0.28 |
| 4-bit lookup table (16 values) | 0.42 | 0.18 | 0.35 | 0.25 | 0.28 | 0.27 |

**lead probability**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 3.8e-05 | 0.0001 | 9.1e-05 | 2.6e-05 | 0.00011 | 1.6e-05 |
| exact erf form | 0.00034 | 0.00067 | 0.00045 | 8.7e-05 | 0.00078 | 7.1e-05 |
| x * sigmoid(1.702 x) | 0.017 | 0.036 | 0.021 | 0.0044 | 0.04 | 0.0078 |
| piecewise linear, 64 segments | 0.0041 | 0.0088 | 0.011 | 0.0017 | 0.012 | 0.0016 |
| piecewise linear, 32 segments | 0.019 | 0.029 | 0.042 | 0.0064 | 0.049 | 0.009 |
| 8-bit linear, per output channel | 0.0092 | 0.035 | 0.013 | 0.0039 | 0.021 | 0.0026 |
| 8-bit linear, per tensor | 0.16 | 0.22 | 0.61 | 0.77 | 0.46 | 0.09 |
| 8-bit lookup table (256 values per tensor) | 0.35 | 0.17 | 0.12 | 0.08 | 0.14 | 0.29 |
| 6-bit lookup table (64 values) | 0.33 | 0.45 | 0.39 | 0.46 | 0.43 | 0.53 |
| 4-bit lookup table (16 values) | 0.31 | 0.47 | 0.32 | 0.37 | 0.31 | 0.28 |

##### Worst single step (maximum over the 500 warm steps)

**raw output difference, worst single output of the 2576**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.179 | 0.273 | 0.424 | 0.168 | 0.385 | 0.104 |
| exact erf form | 1.44 | 2.75 | 6.31 | 0.323 | 2.22 | 0.78 |
| x * sigmoid(1.702 x) | 71.9 | 103 | 230 | 19.5 | 89.2 | 31 |
| piecewise linear, 64 segments | 22.4 | 25.9 | 94.7 | 7.05 | 22.2 | 14.2 |
| piecewise linear, 32 segments | 65.8 | 70.4 | 173 | 23.1 | 59.7 | 39.2 |
| 8-bit linear, per output channel | 72.6 | 30.9 | 81.8 | 7.1 | 87.5 | 18.5 |
| 8-bit linear, per tensor | 177 | 237 | 350 | 170 | 217 | 195 |
| 8-bit lookup table (256 values per tensor) | 210 | 130 | 370 | 148 | 222 | 135 |
| 6-bit lookup table (64 values) | 240 | 296 | 288 | 414 | 263 | 156 |
| 4-bit lookup table (16 values) | 169 | 277 | 265 | 263 | 304 | 162 |

**desired curvature (1/m)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 1.5e-05 | 5e-06 | 8.3e-05 | 1.2e-06 | 8.8e-05 | 6.7e-06 |
| exact erf form | 1.7e-05 | 2e-05 | 0.00028 | 1.8e-06 | 0.00028 | 2.7e-05 |
| x * sigmoid(1.702 x) | 0.0012 | 0.0014 | 0.054 | 9e-05 | 0.027 | 0.0011 |
| piecewise linear, 64 segments | 0.00025 | 0.00022 | 0.005 | 2.7e-05 | 0.0052 | 0.00023 |
| piecewise linear, 32 segments | 0.00056 | 0.00064 | 0.014 | 8.8e-05 | 0.031 | 0.00073 |
| 8-bit linear, per output channel | 0.00044 | 0.001 | 0.0056 | 4.5e-05 | 0.0046 | 0.00045 |
| 8-bit linear, per tensor | 0.0065 | 0.017 | 0.11 | 0.0022 | 0.095 | 0.0066 |
| 8-bit lookup table (256 values per tensor) | 0.0079 | 0.0035 | 0.12 | 0.00043 | 0.078 | 0.0051 |
| 6-bit lookup table (64 values) | 0.014 | 0.0029 | 0.11 | 0.0012 | 0.1 | 0.0067 |
| 4-bit lookup table (16 values) | 0.018 | 0.098 | 0.12 | 0.0046 | 0.12 | 0.0088 |

**desired acceleration (m/s^2)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.018 | 0.014 | 0.0086 | 0.021 | 0.018 | 0.011 |
| exact erf form | 0.0056 | 0.0078 | 0.0092 | 0.0021 | 0.0066 | 0.0033 |
| x * sigmoid(1.702 x) | 0.61 | 0.62 | 0.66 | 0.07 | 0.88 | 0.22 |
| piecewise linear, 64 segments | 0.1 | 0.1 | 0.12 | 0.017 | 0.075 | 0.13 |
| piecewise linear, 32 segments | 0.39 | 0.36 | 0.46 | 0.037 | 0.63 | 0.29 |
| 8-bit linear, per output channel | 0.27 | 0.39 | 0.43 | 0.32 | 0.32 | 0.33 |
| 8-bit linear, per tensor | 4.9 | 4.6 | 4.9 | 3 | 6.2 | 3.8 |
| 8-bit lookup table (256 values per tensor) | 1.3 | 1.4 | 2 | 0.57 | 1.9 | 0.74 |
| 6-bit lookup table (64 values) | 1.5 | 1.9 | 1.7 | 0.2 | 2.8 | 1.6 |
| 4-bit lookup table (16 values) | 0.91 | 1.1 | 3 | 1.5 | 3.3 | 1.4 |

**plan x at 10 s (m)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.072 | 0.11 | 0.05 | 0.13 | 0.087 | 0.067 |
| exact erf form | 0.66 | 0.75 | 0.66 | 0.24 | 0.47 | 0.52 |
| x * sigmoid(1.702 x) | 56 | 44 | 27 | 11 | 22 | 24 |
| piecewise linear, 64 segments | 12 | 6.3 | 7.5 | 3.5 | 6 | 11 |
| piecewise linear, 32 segments | 29 | 25 | 28 | 12 | 26 | 19 |
| 8-bit linear, per output channel | 33 | 15 | 6.5 | 2.5 | 9.8 | 18 |
| 8-bit linear, per tensor | 1.8e+02 | 2.3e+02 | 2.3e+02 | 76 | 2e+02 | 1.9e+02 |
| 8-bit lookup table (256 values per tensor) | 1.8e+02 | 1.1e+02 | 55 | 24 | 1e+02 | 1.2e+02 |
| 6-bit lookup table (64 values) | 2e+02 | 2.2e+02 | 86 | 3e+02 | 2.1e+02 | 1.2e+02 |
| 4-bit lookup table (16 values) | 1.6e+02 | 1.7e+02 | 2e+02 | 2.4e+02 | 1.9e+02 | 1e+02 |

**plan y at 10 s (m)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.051 | 0.017 | 0.078 | 0.022 | 0.13 | 0.0038 |
| exact erf form | 0.35 | 0.093 | 0.32 | 0.066 | 0.53 | 0.017 |
| x * sigmoid(1.702 x) | 22 | 3.6 | 35 | 4.3 | 48 | 1 |
| piecewise linear, 64 segments | 4.4 | 1.5 | 6.9 | 0.95 | 8.5 | 0.38 |
| piecewise linear, 32 segments | 17 | 4.8 | 18 | 4.2 | 37 | 0.94 |
| 8-bit linear, per output channel | 12 | 4.5 | 13 | 2.1 | 21 | 0.76 |
| 8-bit linear, per tensor | 73 | 34 | 1.1e+02 | 69 | 95 | 31 |
| 8-bit lookup table (256 values per tensor) | 54 | 17 | 81 | 27 | 92 | 4 |
| 6-bit lookup table (64 values) | 72 | 21 | 77 | 45 | 93 | 5.5 |
| 4-bit lookup table (16 values) | 70 | 66 | 1.2e+02 | 66 | 1.2e+02 | 20 |

**lane-line probability**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.0023 | 0.0027 | 0.0011 | 0.0022 | 0.0014 | 0.0015 |
| exact erf form | 0.014 | 0.0091 | 0.011 | 0.0072 | 0.0077 | 0.0039 |
| x * sigmoid(1.702 x) | 0.38 | 0.39 | 0.32 | 0.33 | 0.31 | 0.18 |
| piecewise linear, 64 segments | 0.16 | 0.12 | 0.23 | 0.089 | 0.11 | 0.073 |
| piecewise linear, 32 segments | 0.44 | 0.26 | 0.48 | 0.31 | 0.26 | 0.21 |
| 8-bit linear, per output channel | 0.21 | 0.25 | 0.13 | 0.098 | 0.2 | 0.17 |
| 8-bit linear, per tensor | 0.98 | 0.97 | 0.89 | 0.98 | 0.98 | 0.98 |
| 8-bit lookup table (256 values per tensor) | 0.96 | 0.71 | 0.86 | 0.69 | 0.6 | 0.92 |
| 6-bit lookup table (64 values) | 0.96 | 0.97 | 0.87 | 0.96 | 0.95 | 0.96 |
| 4-bit lookup table (16 values) | 0.97 | 0.69 | 0.96 | 0.77 | 0.91 | 0.97 |

**lead probability**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00093 | 0.00068 | 0.00087 | 0.00019 | 0.0014 | 0.00045 |
| exact erf form | 0.0094 | 0.0047 | 0.0035 | 0.00099 | 0.0093 | 0.0023 |
| x * sigmoid(1.702 x) | 0.36 | 0.24 | 0.18 | 0.059 | 0.34 | 0.18 |
| piecewise linear, 64 segments | 0.087 | 0.078 | 0.054 | 0.031 | 0.11 | 0.033 |
| piecewise linear, 32 segments | 0.26 | 0.2 | 0.2 | 0.071 | 0.32 | 0.15 |
| 8-bit linear, per output channel | 0.15 | 0.28 | 0.1 | 0.025 | 0.2 | 0.054 |
| 8-bit linear, per tensor | 0.82 | 0.77 | 0.84 | 0.91 | 0.92 | 0.21 |
| 8-bit lookup table (256 values per tensor) | 0.7 | 0.56 | 0.44 | 0.16 | 0.65 | 0.71 |
| 6-bit lookup table (64 values) | 0.69 | 0.78 | 0.73 | 0.64 | 0.78 | 0.73 |
| 4-bit lookup table (16 values) | 0.68 | 0.84 | 0.74 | 0.62 | 0.69 | 0.71 |


### What the tables say
- **Float16 model: negligible on every clip.** Worst step over the six clips: curvature at most 8.8e-5 1/m (gm, ram) with a mean of at most 8e-6; acceleration at most 0.021 m/s^2; plan x at 10 s at most 0.13 m; lane-line probability at most 0.0027; lead probability at most 0.0014. Raw worst output difference 0.10 to 0.42 (original 0.18), mean 0.0007 to 0.0013.
- **GELU exact (erf): negligible on every clip.** Worst step: curvature at most 2.8e-4 1/m (gm and ram, the turning clips; about 0.01 m/s^2 of lateral acceleration at gm's 6 m/s, 0.06 at ram's 15 m/s), acceleration at most 0.009 m/s^2, plan x at 10 s at most 0.75 m, lane probability at most 0.014, lead probability at most 0.009. The raw worst difference is 0.32 to 6.3 (original 1.44; gm is the largest) and the raw mean 0.002 to 0.007; the raw means are about 3 to 5 times float16's but the driving-relevant ones stay far below the device-vs-ours yardstick on the clips that have one.
- **GELU sigmoid: far from negligible on five of six clips.** Mean curvature difference 1.4e-4 (original), 2.0e-4 (tesla), 2.8e-3 (gm), 1.1e-3 (ram), 1.5e-4 (hyundai2), 2.4e-5 (toyota3); acceleration mean 0.02 to 0.17 m/s^2 and worst 0.07 to 0.88; plan x at 10 s mean 3.4 to 7.3 m, worst 11 to 56 m; lane-line probability worst 0.18 to 0.39; lead probability worst 0.06 to 0.36. On the two turning clips the worst-step curvature error is 0.054 (gm) and 0.027 (ram) 1/m. The exception is the constant-speed freeway clip toyota3, where curvature and acceleration errors are small (worst 9e-5 and 0.07) although the lane-line probability still moves by up to 0.33 at the worst step. So the sigmoid form "too far" claim holds, with the size depending on what the road is doing.
- **8-bit linear per output channel: well above float16 and erf on every clip, size depends on the clip and on the metric.** Raw mean 0.06 to 0.16. Acceleration mean 0.15 to 0.27 m/s^2 (worst 0.27 to 0.43) on all six, larger than the device-vs-ours yardstick (0.04 to 0.14) where there is one; curvature mean 1.5e-5 (toyota3) to 5.5e-4 (gm), at or below the yardstick (5e-5 to 2.6e-4) on the three clips that have one (original 6.8e-5, tesla 1.3e-4, toyota3 1.5e-5), and 5.5e-4 / 2.9e-4 on gm / ram where there is no yardstick; plan x at 10 s mean 0.7 to 4.6 m (worst 2.5 to 33 m); lane-line probability worst 0.10 to 0.25, lead worst up to 0.28. Whether that is "too far" depends on a threshold I do not have; it is tens of times the float16 differences (and about 30 times erf's) on every clip. It is smaller than sigmoid GELU in position and lane terms and larger in acceleration terms.
- **64-segment piecewise-linear GELU** (not mentioned in the task list but in the original study): mean curvature 9e-6 to 4.2e-4, acceleration mean 0.005 to 0.031, plan x at 10 s mean 0.9 to 1.6 m (worst 3.5 to 12 m), lane probability worst 0.07 to 0.23; between erf and sigmoid on every clip, as before.
- **Lookup tables and 8-bit per tensor: broken on every clip.** All of the 8-, 6- and 4-bit lookup tables and per-tensor 8-bit give a raw mean of 0.7 to 5.2 (float16: 0.001), acceleration mean 0.06 to 1.3 m/s^2, plan x at 10 s mean 9 to 290 m, lane-line probability mean 0.08 to 0.68 and worst 0.6 to 0.97, lead probability worst 0.16 to 0.92. The weakest case is the 8-bit lookup table (256 values per tensor) on the freeway clip toyota3 (curvature 7.8e-5, acceleration 0.39, plan x at 10 s 9 m, lane probability 0.23) and, for curvature only, on tesla (3.7e-4) and hyundai2 (7.6e-4); on the turning clips gm and ram its mean curvature error is 0.02 and 0.007 1/m. The ordering seen on the original clip (float16 < erf << PWL-64 < 8-bit per channel < PWL-32 ~ sigmoid << 8-bit LUT < per-tensor 8-bit ~ 6/4-bit LUT, by raw mean) is the same on all six clips by raw mean, except that on gm the 6-bit LUT (2.8) is just below per-tensor 8-bit (3.1).
- **Errors are larger on the clips with turns.** For sigmoid GELU, PWL, 8-bit per channel and the LUTs, the mean curvature difference on gm and ram is about 5 to 20 times that on the original, tesla and hyundai2 clips (more against toyota3). The first clip had one gentle curve; it understated this. Lateral acceleration equivalent: 1.1e-3 1/m at 17 m/s is 0.3 m/s^2.
- **Raw sensitivity on the original clip was not an outlier.** The raw mean differences of the other clips are within about 0.4x to 2x of the original for the same variant (sigmoid: 0.14 to 0.50 against 0.26), gm being the highest and toyota3/hyundai2 the lowest.

### Not new here, restated for the cross-clip view
- The device-vs-ours yardstick only exists for three clips with a device `modelV2.action` (original, tesla, toyota3: curvature mean abs difference 2.6e-4, 1.5e-4, 5.0e-5 1/m; acceleration 0.14, 0.04, 0.12 m/s^2, where toyota3's device acceleration is exactly 0 in the log).
- Speed plan vs vEgo: mean abs 0.19 to 0.56 m/s over the warm steps (original 0.51), correlation 0.96 to 0.999 where defined.

## Fixtures (scratch only, not in the repo)
`frames_u8.bin` (40 x [2,6,128,256] uint8, 15,728,640 bytes) and `outputs_f32.bin` (40 x 2576 float32 little-endian, 412,160 bytes) in the scratch directory: real frames 300..339 (video frames, warm region), expected outputs recomputed with the float32 model from zero state over exactly those 40 frames. Step 0 of these differs from the long-run output at the same frame (mean abs 1.49) because the state is cold; step 39 matches the long run to 0.0000 (mean abs, 4 decimals) - an observation, see Not checked.

## Not checked
- Whether the HEVC-decoded frames equal what the camera ISP gave modeld on the car (the video is lossy; the on-device model input is from raw NV12). Colour range handling of ffmpeg's decode was not inspected.
- The vanishing point in the warped images was judged by eye, not measured.
- One mismatching sample (of 196,608) in the narrow frame 300 warp was not traced to its cause.
- (Superseded for the tested variants by "More clips".) The original sections above use only one segment (30 s, 600 frames used, night-time highway). The first 100 steps are cold-start and are excluded from "warm".
- No closed-loop driving, no steering/longitudinal controller, no comparison on an iPhone, Core ML or iOS (only the onnxruntime CPU emulations of the existing experiments).
- "What matters for driving" thresholds are not established; the only external numbers are upstream's replay tolerance and the device-vs-ours yardstick. Lane-line, plan-position and lead errors have no justified threshold here.
- The float16 baseline discrepancy (1.71 stored vs 0.35 fresh on synthetic) was not diagnosed.
- Quantisation variants are weight-only emulations in float32 as in `quantize_study.py` (no activation quantisation, no real Core ML/ANE kernels).
- Speed used for synthetic action calculations is an assumed 15 m/s.
- Fixture step-39 agreement with the long run was observed (0.0000 mean abs) but not tested for being exact.
- More clips (see "More clips"): each is the first 30 s of a 60 s segment; the second half was not used. Six clips in total (two in daylight on streets or ramps, two highways, two at night, 3 devices/sensors: os04c10, ox03c10, ar0231), not a survey: no rain, snow, tunnel, glare, left-hand traffic, or fisheye-heavy wide-camera scenes were looked at.
- For the four older logs the calibration comes from `liveCalibration.rpyCalib` with status `uncalibrated` (calPerc 100) as parsed with the master schema; I did not check how those logs were produced. The warps look right by eye, but the vanishing points were not measured in the new clips either.
- Wide-camera focal length for tici/tizi (567 px) is flagged in openpilot's `camera.py` as "probably wrong? magnification is not consistent across frame"; the wide warps look plausible but were not checked quantitatively. The same angles are used for narrow and wide, as in `modeld.py`.
- The bottom rows of the narrow warp of the AR0231/OX03C10 clips (hyundai2 shows it clearly) repeat the last source row because the warp samples beyond the frame; this mirrors the clamping in the C core and the tinygrad oracle but was not compared to what the device's warp does there.
- Up to 4 samples per 196,608 differ between the C warp and the tinygrad oracle on single frames of the new clips (grey-level differences up to 11); not traced.
- The device `modelV2` of gm, ram and hyundai2 has no `action` field (older log), so the curvature/acceleration yardstick is missing for them; the speed/position comparison against an older device model is only a loose cross-check (ram: device vs vEgo is 2.1 m/s off, ours 0.56).
- The sensitivity runs in this section used 2 onnxruntime threads and ran several at a time; the numbers do not depend on that (CPU float32), but only the original clip's run was checked against the previous values, bit for bit for the reference, not re-run for the sensitivity JSON.
- SUBARU, FORD, RIVIAN (all with video and a log) were not processed; MAZDA has a frame-id offset between cameras.

## Files
`extract_log.py` (log to pickle; `rlog.zst` or `rlog.bz2`; `liveCalibration` fallback), `build_reference.py` (decode, warp, oracle check, PNGs, reference, fixtures, sanity statistics; frame size and intrinsics from the device and sensor in the log, `RF_START`, `RF_NF`, `RF_FIXTURES`), `rf_common.py` (adds `camera_config`, `intrinsics`; the other names are unchanged), `run_clip.sh` (one clip: log, decode, reference, delete the NV12 files), `compare_clips.py` (cross-clip tables), `sensitivity.py` (float16, GELU and compression on real and synthetic; `report` prints the tables), `run_existing.py` (runs the existing scripts unchanged on the big npz).

# openpilot 1.0 model

Date of work: 2026-12-16. Measurements only; no design advice. This section repeats the studies above (real footage, GELU variants, weight compression, noise floor) with the openpilot 1.0 small model ("new") next to the v0.11.2 small model ("old"). The sections above are the old-model results and are unchanged.

## Models, data, method
- **Old model**: openpilot v0.11.2 small model, `driving_supercombo.onnx` sha256 `65a08adc...`, output length 2576, plan branch for desired curvature and acceleration. **New model**: `models/driving_supercombo.onnx` sha256 `586696c9...` (the 1.0 small model; same graph and weights as the "Crumbly Cheddar" file in `experiments/openpilot_1_0/NOTES.md`), output length 2580, 37 Gelu nodes, an `action` output, state queues 132 and 128 rows. Float32 copies come from `scripts/make_fp32.py`; the new float32 copy is byte-identical to `models/driving_supercombo_fp32.onnx` (`cmp`).
- **Clips**: the same six segments as "More clips" above (`original`, `tesla`, `gm`, `toyota3`, `ram`, `hyundai2`), first 600 frames of each, downloaded again from `commadataci.blob.core.windows.net` and decoded again (the earlier downloads were gone). Warp, intrinsics, calibration, `desire` zeros, `traffic_convention` [1,0], `action_t` [0.2,0.5], state from zeros: all as before. The 600 model-input frames of each clip are built once and run through both models. onnxruntime 1.32.0 CPU, 2 threads, onnx 1.23.2, numpy 2.5.5.
- **Warm steps** = steps 100..599 (500 steps), as before. **Turn steps** = warm steps where the model's own reference desired curvature has |value| > 0.01 1/m (as in the phone-errors study). For the new model that is the action-derived curvature, for the old model the plan-derived one. Counts: original 73 (new) / 77 (old), gm 239 / 205, ram 117 / 114. tesla, toyota3 and hyundai2 have no turn steps (|curvature| stays below 0.01).
- **Driving quantities** (per step, state carried like modeld): desired curvature, desired acceleration, plan x and y at 1.9 s and 10 s, mean lane-line probability of the 4 lines, lead probability. Output layout, state shapes and the model's `output_slices` are read from the model file (restricted unpickler: only `builtins.slice` can be built).
  - **Old model**: curvature and acceleration from the plan (`get_curvature_from_plan`, `get_accel_from_plan`), as before.
  - **New model**: `action` branch as in `core/opcore.c` and upstream `modeld.py`: acceleration = `action[1]`, curvature = `action[0] / max(2.5, v_ego)^2`, then the same 0.3 s acceleration smoothing. "(action)" in the tables.
  - **New model, like-for-like column**: the same outputs run through the old plan formulas (`curv_plan`, `acc_plan`; "(plan formula)" in the tables). For the old model the plan-formula column is its ordinary curvature and acceleration.
- **Noise floor** (as in `phone_errors/noise_floor_check.py`): +-1 grey level of random noise on every model-input sample (seed 0) and a 1-sample horizontal shift of every channel. Value = mean (or worst) over warm steps of |perturbed - unperturbed| for the same model on the same clip. "x floor" = a variant's mean change divided by the +-1 grey level noise mean of the same model, same clip, same steps. Bands used in the words below (my choice, the old study read 1 to 3 as inside the floor): at or below floor <= 1.5x, near 1.5 to 3x, above 3 to 10x, far above > 10x.
- **Variants** are the old definitions. Float16: `models/driving_supercombo.onnx` run in onnxruntime against the float32 reference. GELU: node replacement in the float32 graph. Weights: quantise-then-dequantise of every Conv/Gemm/MatMul weight with at least 1024 elements (old model 135 tensors, 29,935,808 weights; new model 132 tensors, 34,211,840 weights; about 99.8 percent of the fp16 weight elements in both). Everything is a weight-only emulation in float32, no calibration, no fine-tuning, as before.

## What each GELU node uses (new model)
The `approximate` attribute of the 37 Gelu nodes (read from the file): **19 are `none` (exact erf) and 18 are `tanh`**. The 19 erf nodes are `node_gelu` to `node_gelu_18`, all sitting between Conv layers (graph nodes 27 to 132). The 18 tanh nodes are `node_gelu_19` to `node_gelu_36`, all in the Gemm/MatMul part (graph nodes 142 to 427). The old model has 20 Gelu nodes, all `tanh`. So the variants mean this on the new model:
- "exact erf form": the 18 tanh nodes become erf (the 19 erf nodes are unchanged). "tanh form, all nodes" (new row, not in the old study): the 19 erf nodes become tanh.
- "x * sigmoid(1.702 x)" and "piecewise linear, N segments" replace all 37 nodes. The piecewise-linear function approximates each node's own form (erf for 19 nodes, tanh for 18). On the old model it approximated tanh for all 20, as before.
- "as shipped" is the unchanged model (difference 0 by construction and not shown in the tables).

All generators applied to the new graph without changes of method. The one point that needed care is "8-bit linear, per output channel": the old definition uses axis 0 of the tensor. Axis 0 is the output channel for Conv weights and for Gemm weights with `transB=1`, but for MatMul weights [in, out] it is the input channel. MatMul weights are 12 percent of the quantised weights in the old model and 45 percent in the new one. I kept the old definition (row "per output channel") and added "per output channel (by node type)" (MatMul and Gemm `transB=0`: axis 1). The two rows differ by at most a few percent in every table; none of the readings below depends on which is used.

## Checks that the generalised scripts still give the old results
All run in this session on the original clip with the old model, through the generalised scripts:
- `build_reference.py` (old model, tag `old`): lane-line probabilities warm mean 0.034 / 0.852 / 0.942 / 0.234, lead probability 0.895, plan speed vs vEgo mean abs 0.51 m/s corr 0.987, per-100-step lines (vEgo / plan speed 21.6/21.0, 21.0/21.3, ... as above), device comparison: speed 0.43 m/s corr 0.994, plan y at 10 s 3.9 m corr 0.986, curvature 0.00026 1/m corr 0.998, acceleration 0.14 m/s^2 corr 0.850, inner lane 0.852 / 0.942, lead corr 0.951. All equal the numbers printed above. The other five clips also give the printed per-clip numbers (e.g. tesla speed 0.16 corr 1.000, y at 10 s 0.46 corr 0.991, curvature 1.5e-4 corr 0.971, acceleration 0.04 corr 0.996; ram speed 1.7 corr 0.993, y at 10 s 7.5 corr 0.787).
- `noise_floor_check.py` (old model, original clip): curvature 4.7e-5 / 3.4e-4, acceleration 0.014 / 0.095, plan x at 10 s 1.3 / 15.8, plan y 0.77 / 5.3, lane 0.011 / 0.16 (noise); shift 1.3e-4 / 7.0e-4, 0.022 / 0.18, 2.2 / 22.9, 1.1 / 9.0, 0.014 / 0.17. Equal to "Independent noise-floor check" in `phone_errors/RESULTS.md`.
- `sensitivity.py f16|gelu|quant` (old model, original clip, warm steps): float16 curvature 1e-6 / 1.5e-5, acceleration 0.0042 / 0.018; exact erf 2.3e-6 / 1.7e-5; sigmoid 1.4e-4 / 1.2e-3, acceleration 0.094 / 0.61, plan x at 10 s 7.3 / 56; PWL 64 segments 4e-5 / 2.5e-4; 8-bit per channel 6.8e-5 / 4.4e-4, acceleration 0.15 / 0.27; per tensor 2.2e-3 / 6.5e-3; 8-bit lookup table 1.4e-3 / 7.9e-3; raw outputs float16 0.179 / 0.0025 / 0.00098, exact erf 1.438 / 0.0162 / 0.00438, sigmoid 71.878 / 0.7897 / 0.26480, 8-bit per channel 72.610 / 0.6056 / 0.13609. All equal to the tables above.
- `gelu_variants.py` and `quantize_study.py` run standalone on the old model and the old synthetic reference (`reference/driving_reference_fp32.npz` before the migration commit, same sha256 as the file I used): every row equals the tables in `gelu_sensitivity/RESULTS.md` and `weight_compression/RESULTS.md` (e.g. exact erf 3.498 / 0.0492 / 0.02235; 8-bit per channel 75.860 / 1.1822 / 0.69808).
- The driving quantities of the generalised `rf_common.driving_quantities` equal the pre-migration oracle (`core/tests/oracle` of the old model) step for step on the old-model outputs of the original clip (max difference 0 for curvature, acceleration, plan x and y at 10 s, lane and lead probability). For the new model, the `action` branch equals `core/opcore.c` `op_parse_outputs` (compiled with `cc`, called through ctypes) step for step: max difference 1.9e-9 / 1.5e-8 / 7.5e-9 1/m in curvature and 1.2e-7 / 1.3e-7 / 2.5e-7 m/s^2 in acceleration on original / gm / ram (float32 C against float64 Python).
- Not reproduced bit for bit: the C-warp-against-tinygrad-oracle check. It ran with tinygrad 0.14.0 (the earlier run used another pin), the model inputs come from the C warp in both cases, and the number of 1-sample mismatches per checked frame differs slightly from the older table (0 to 4 samples of 196,608, grey-level differences up to 11).

## Result 1: the yardstick (our model against the device's own logged modelV2)
The device that recorded each clip ran an openpilot release of its own, mostly older than both models here; I did not verify that the model it ran equals either of them. Software version from `initData.version` in each log: original 0.10.2 (branch nightly-dev), tesla 0.11.2 (master, commit `93eec90077`), gm 0.8.17, toyota3 0.9.9, ram 0.9.2 (branch ram-controls, dirty), hyundai2 0.8.17. Which model file each device ran is not in the fields I read. The tesla log says 0.11.2, the release the old model shipped in, but its commit is not the v0.11.2 tag commit and I did not check which model it ran. So differences to the device are differences between model versions, not errors.
Only original, tesla and toyota3 have a logged `desiredCurvature`; gm, ram and hyundai2 logs have none. toyota3's logged `desiredAcceleration` is exactly 0 for the whole clip, so its acceleration "correlation" is not defined. Warm steps, frames matched by frameId, 500 steps per clip.

| clip | model | speed at t=0: mean abs diff (m/s) / corr | plan y @10s: mean abs diff (m) / corr | curvature: mean abs diff (1/m) / corr | accel: mean abs diff (m/s^2) / corr | inner lane probs (device vs ours) | lead prob corr |
|---|---|---|---|---|---|---|---|
| original | new (action) | 0.38 / 0.993 | 4.09 / 0.985 | 0.00042 / 0.997 | 0.13 / 0.795 | 0.85, 0.93 vs 0.87, 0.97 | 0.96 |
| original | new (plan formula) | 0.38 / 0.993 | 4.09 / 0.985 | 0.0005 / 0.991 | 0.16 / 0.826 | 0.85, 0.93 vs 0.87, 0.97 | 0.96 |
| original | old | 0.42 / 0.994 | 3.94 / 0.986 | 0.00026 / 0.998 | 0.14 / 0.850 | 0.85, 0.93 vs 0.85, 0.94 | 0.95 |
| tesla | new (action) | 0.22 / 1.000 | 1.21 / 0.956 | 0.00046 / 0.816 | 0.19 / 0.904 | 0.83, 0.79 vs 0.88, 0.86 | 0.91 |
| tesla | new (plan formula) | 0.22 / 1.000 | 1.21 / 0.956 | 0.00033 / 0.866 | 0.17 / 0.944 | 0.83, 0.79 vs 0.88, 0.86 | 0.91 |
| tesla | old | 0.16 / 1.000 | 0.46 / 0.991 | 0.00015 / 0.971 | 0.043 / 0.996 | 0.83, 0.79 vs 0.83, 0.80 | 0.97 |
| gm | new (action) | 0.37 / 0.956 | 9.13 / 0.918 | - | - | 0.34, 0.04 vs 0.31, 0.02 | 0.22 |
| gm | new (plan formula) | 0.37 / 0.956 | 9.13 / 0.918 | - | - | 0.34, 0.04 vs 0.31, 0.02 | 0.22 |
| gm | old | 0.42 / 0.966 | 9.83 / 0.916 | - | - | 0.34, 0.04 vs 0.28, 0.06 | 0.48 |
| toyota3 | new (action) | 1.22 / -0.098 | 1.38 / 0.996 | 4.7e-05 / 0.994 | 0.053 / n.d. | 0.98, 0.90 vs 0.99, 0.91 | 0.70 |
| toyota3 | new (plan formula) | 1.22 / -0.098 | 1.38 / 0.996 | 5.8e-05 / 0.988 | 0.13 / n.d. | 0.98, 0.90 vs 0.99, 0.91 | 0.70 |
| toyota3 | old | 0.60 / 0.133 | 1.09 / 0.994 | 4.9e-05 / 0.991 | 0.12 / n.d. | 0.98, 0.90 vs 0.98, 0.92 | 0.55 |
| ram | new (action) | 1.82 / 0.990 | 6.91 / 0.879 | - | - | 0.70, 0.70 vs 0.68, 0.69 | 0.97 |
| ram | new (plan formula) | 1.82 / 0.990 | 6.91 / 0.879 | - | - | 0.70, 0.70 vs 0.68, 0.69 | 0.97 |
| ram | old | 1.71 / 0.993 | 7.53 / 0.787 | - | - | 0.70, 0.70 vs 0.66, 0.68 | 0.93 |
| hyundai2 | new (action) | 0.70 / 0.946 | 0.44 / 0.930 | - | - | 0.97, 0.19 vs 0.94, 0.04 | 0.13 |
| hyundai2 | new (plan formula) | 0.70 / 0.946 | 0.44 / 0.930 | - | - | 0.97, 0.19 vs 0.94, 0.04 | 0.13 |
| hyundai2 | old | 0.73 / 0.947 | 0.43 / 0.940 | - | - | 0.97, 0.19 vs 0.93, 0.11 | 0.20 |

Reading the table (numbers only):
- On original, new against device: curvature mean abs difference 0.00042 (action) and 0.00050 (plan formula) 1/m against 0.00026 for the old model; acceleration 0.13 and 0.16 against 0.14 m/s^2. Curvature correlation 0.997 and 0.991 against 0.998.
- On tesla the old model is closer to the device than the new one: acceleration mean abs difference 0.043 (old) against 0.19 (action) and 0.17 (plan formula) m/s^2; plan y at 10 s 0.46 m against 1.21 m; curvature correlation 0.971 against 0.816 and 0.866. The tesla road is nearly straight (mean |curvature| about 0.0008 1/m), so the curvature correlations rest on small values.
- On toyota3 curvature agrees equally well (mean abs difference 4.7e-5 new action, 5.8e-5 new plan formula, 4.9e-5 old).
- Plan y at 10 s against the device: original 4.09 m (new) vs 3.94 (old); gm 9.13 vs 9.83; toyota3 1.38 vs 1.09; ram 6.91 vs 7.53; hyundai2 0.44 vs 0.43. Speed at t=0: mean abs difference 0.22 to 1.82 m/s (new), 0.16 to 1.71 (old).
- For scale, the new model's own noise floor for curvature on original is 4.8e-5 1/m, so its 4.2e-4 difference to the device is about 9 times that floor; for the old model 2.6e-4 against 4.7e-5 is about 5.5 times.

## Result 2: noise floors, new against old
Same clip, same steps, same noise draw. Cells are new / old. Turn steps and the other warm steps are in the second block of tables. The last two columns are the new model's plan-formula curvature and acceleration (the old model has no such second column: its curvature and acceleration are plan-derived).

**+-1 grey level of random noise, mean over warm steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (500) | 4.8e-05 / 4.7e-05 | 0.013 / 0.014 | 1.3 / 1.3 | 0.9 / 0.77 | 0.012 / 0.011 | 0.0028 / 0.0032 | 0.059 / 0.062 | 3.6e-05 | 0.022 |
| tesla (500) | 5e-05 / 2.6e-05 | 0.0094 / 0.013 | 0.99 / 0.96 | 0.17 / 0.14 | 0.0094 / 0.0055 | 0.0057 / 0.0082 | 0.043 / 0.034 | 1.9e-05 | 0.0092 |
| gm (500) | 0.00023 / 0.00019 | 0.0067 / 0.0081 | 0.42 / 0.52 | 0.43 / 0.45 | 0.0017 / 0.0028 | 0.0022 / 0.0043 | 0.032 / 0.068 | 0.00016 | 0.0085 |
| toyota3 (500) | 4.2e-06 / 4e-06 | 0.0014 / 0.0023 | 0.56 / 0.42 | 0.13 / 0.12 | 0.0065 / 0.0051 | 0.00031 / 0.0012 | 0.026 / 0.02 | 3.4e-06 | 0.0025 |
| ram (500) | 0.0001 / 6.6e-05 | 0.011 / 0.015 | 2.5 / 0.86 | 0.48 / 0.42 | 0.004 / 0.0034 | 0.0054 / 0.0061 | 0.059 / 0.038 | 0.0001 | 0.022 |
| hyundai2 (500) | 2.1e-05 / 2.4e-05 | 0.0048 / 0.01 | 0.52 / 1 | 0.027 / 0.026 | 0.0016 / 0.0026 | 0.00046 / 0.00074 | 0.024 / 0.022 | 1.7e-05 | 0.0071 |

**+-1 grey level of random noise, worst over warm steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (500) | 0.00034 / 0.00034 | 0.083 / 0.095 | 12 / 16 | 10 / 5.3 | 0.15 / 0.16 | 0.071 / 0.1 | 14 / 30 | 0.00029 | 0.097 |
| tesla (500) | 0.00041 / 0.00021 | 0.038 / 0.05 | 5.7 / 9.1 | 1.9 / 1.4 | 0.23 / 0.069 | 0.038 / 0.079 | 7.8 / 27 | 0.00012 | 0.033 |
| gm (500) | 0.003 / 0.0028 | 0.029 / 0.036 | 4.4 / 4.7 | 7 / 3.5 | 0.052 / 0.09 | 0.018 / 0.043 | 7.2 / 57 | 0.0023 | 0.036 |
| toyota3 (500) | 2.7e-05 / 1.9e-05 | 0.0048 / 0.0091 | 3.2 / 1.7 | 0.86 / 1.2 | 0.08 / 0.07 | 0.0047 / 0.033 | 3.4 / 3.7 | 1.6e-05 | 0.01 |
| ram (500) | 0.0015 / 0.0018 | 0.042 / 0.039 | 14 / 7.3 | 5.1 / 6.5 | 0.062 / 0.067 | 0.057 / 0.051 | 15 / 20 | 0.0015 | 0.08 |
| hyundai2 (500) | 0.00019 / 0.00026 | 0.016 / 0.052 | 3.8 / 5.5 | 0.32 / 0.17 | 0.036 / 0.086 | 0.023 / 0.023 | 4.2 / 7.5 | 0.00023 | 0.022 |

**1-sample horizontal shift, mean over warm steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (500) | 0.00013 / 0.00013 | 0.017 / 0.022 | 2 / 2.2 | 1.3 / 1.1 | 0.015 / 0.014 | 0.0035 / 0.0087 | 0.1 / 0.11 | 6.5e-05 | 0.024 |
| tesla (500) | 0.00033 / 0.00026 | 0.011 / 0.022 | 1.3 / 1.7 | 0.28 / 0.36 | 0.015 / 0.015 | 0.014 / 0.033 | 0.072 / 0.092 | 5.6e-05 | 0.013 |
| gm (500) | 0.00074 / 0.00047 | 0.013 / 0.022 | 1.2 / 1.1 | 0.98 / 0.89 | 0.0045 / 0.0076 | 0.0063 / 0.034 | 0.078 / 0.15 | 0.00041 | 0.019 |
| toyota3 (500) | 6.6e-05 / 4.8e-05 | 0.0057 / 0.0075 | 0.86 / 0.65 | 0.63 / 0.57 | 0.041 / 0.011 | 0.00073 / 0.0032 | 0.067 / 0.054 | 2.4e-05 | 0.0063 |
| ram (500) | 0.00023 / 0.00025 | 0.015 / 0.019 | 2.5 / 2.1 | 1.1 / 0.91 | 0.0083 / 0.0092 | 0.0093 / 0.018 | 0.093 / 0.11 | 0.00016 | 0.019 |
| hyundai2 (500) | 0.00023 / 0.00018 | 0.018 / 0.017 | 1.7 / 2.8 | 0.15 / 0.14 | 0.0055 / 0.0083 | 0.00092 / 0.0027 | 0.079 / 0.074 | 7.8e-05 | 0.021 |

**1-sample horizontal shift, worst over warm steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (500) | 0.00054 / 0.0007 | 0.12 / 0.18 | 20 / 23 | 14 / 9 | 0.19 / 0.17 | 0.11 / 0.4 | 24 / 95 | 0.00059 | 0.1 |
| tesla (500) | 0.0015 / 0.00095 | 0.042 / 0.092 | 6.5 / 12 | 3.9 / 4 | 0.18 / 0.21 | 0.12 / 0.37 | 9.7 / 65 | 0.0003 | 0.052 |
| gm (500) | 0.0063 / 0.0038 | 0.051 / 0.1 | 16 / 12 | 17 / 9.5 | 0.1 / 0.2 | 0.2 / 0.58 | 18 / 79 | 0.0047 | 0.1 |
| toyota3 (500) | 9.6e-05 / 0.00011 | 0.016 / 0.026 | 3.7 / 3 | 2.3 / 4.3 | 0.61 / 0.12 | 0.015 / 0.039 | 6.7 / 11 | 7.6e-05 | 0.023 |
| ram (500) | 0.0024 / 0.0022 | 0.067 / 0.08 | 17 / 9.4 | 12 / 12 | 0.14 / 0.13 | 0.18 / 0.21 | 30 / 46 | 0.002 | 0.1 |
| hyundai2 (500) | 0.00084 / 0.00064 | 0.049 / 0.09 | 11 / 15 | 0.82 / 0.82 | 0.12 / 0.12 | 0.064 / 0.076 | 15 / 28 | 0.00062 | 0.095 |

**+-1 grey level of random noise, mean over turn steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (73) | 0.00016 / 0.00017 | 0.016 / 0.017 | 2.4 / 2.1 | 2.4 / 1.9 | 0.0075 / 0.0075 | 0.0019 / 0.0058 | 0.093 / 0.099 | 0.00011 | 0.026 |
| gm (239) | 0.00039 / 0.0003 | 0.0079 / 0.01 | 0.57 / 0.67 | 0.66 / 0.61 | 0.00065 / 0.00073 | 0.0024 / 0.0044 | 0.033 / 0.075 | 0.00027 | 0.011 |
| ram (117) | 0.00037 / 0.00024 | 0.017 / 0.017 | 0.89 / 0.52 | 0.71 / 0.6 | 0.0015 / 0.0014 | 0.0043 / 0.0079 | 0.04 / 0.063 | 0.00039 | 0.021 |

**+-1 grey level of random noise, worst over turn steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (73) | 0.00034 / 0.00034 | 0.053 / 0.087 | 12 / 11 | 10 / 5.3 | 0.085 / 0.042 | 0.015 / 0.027 | 14 / 25 | 0.00029 | 0.056 |
| gm (239) | 0.003 / 0.0021 | 0.028 / 0.036 | 4.4 / 3.1 | 7 / 3.5 | 0.019 / 0.03 | 0.018 / 0.033 | 7.2 / 57 | 0.0023 | 0.036 |
| ram (117) | 0.0015 / 0.0018 | 0.039 / 0.039 | 6.4 / 2 | 5.1 / 6.5 | 0.018 / 0.033 | 0.048 / 0.051 | 8.7 / 20 | 0.0015 | 0.049 |

**1-sample horizontal shift, mean over turn steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (73) | 0.00017 / 0.00013 | 0.019 / 0.012 | 3.6 / 2 | 2.1 / 1.5 | 0.011 / 0.007 | 0.003 / 0.011 | 0.12 / 0.13 | 0.00011 | 0.029 |
| gm (239) | 0.0011 / 0.00069 | 0.014 / 0.029 | 1.7 / 1.5 | 1.5 / 1.2 | 0.0015 / 0.0017 | 0.0096 / 0.066 | 0.077 / 0.16 | 0.00072 | 0.021 |
| ram (117) | 0.00048 / 0.00059 | 0.011 / 0.01 | 2.4 / 1.2 | 1.7 / 1.6 | 0.0028 / 0.0024 | 0.0043 / 0.013 | 0.08 / 0.14 | 0.00048 | 0.016 |

**1-sample horizontal shift, worst over turn steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (73) | 0.00047 / 0.0007 | 0.079 / 0.046 | 20 / 17 | 8.3 / 9 | 0.079 / 0.036 | 0.051 / 0.13 | 24 / 25 | 0.00053 | 0.1 |
| gm (239) | 0.0063 / 0.0038 | 0.051 / 0.1 | 16 / 11 | 17 / 9.5 | 0.046 / 0.091 | 0.2 / 0.58 | 18 / 79 | 0.0047 | 0.1 |
| ram (117) | 0.0024 / 0.0022 | 0.06 / 0.032 | 16 / 5 | 12 / 12 | 0.059 / 0.048 | 0.026 / 0.089 | 17 / 46 | 0.002 | 0.1 |

**+-1 grey level of random noise, mean over other steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (427) | 2.8e-05 / 2.5e-05 | 0.012 / 0.014 | 1.1 / 1.2 | 0.65 / 0.56 | 0.013 / 0.011 | 0.0029 / 0.0027 | 0.053 / 0.055 | 2.4e-05 | 0.021 |
| tesla (500) | 5e-05 / 2.6e-05 | 0.0094 / 0.013 | 0.99 / 0.96 | 0.17 / 0.14 | 0.0094 / 0.0055 | 0.0057 / 0.0082 | 0.043 / 0.034 | 1.9e-05 | 0.0092 |
| gm (261) | 9.1e-05 / 0.00011 | 0.0056 / 0.0065 | 0.29 / 0.41 | 0.21 / 0.33 | 0.0027 / 0.0042 | 0.0019 / 0.0041 | 0.031 / 0.063 | 5.1e-05 | 0.0058 |
| toyota3 (500) | 4.2e-06 / 4e-06 | 0.0014 / 0.0023 | 0.56 / 0.42 | 0.13 / 0.12 | 0.0065 / 0.0051 | 0.00031 / 0.0012 | 0.026 / 0.02 | 3.4e-06 | 0.0025 |
| ram (383) | 2.4e-05 / 1.6e-05 | 0.0087 / 0.015 | 3 / 0.96 | 0.41 / 0.36 | 0.0047 / 0.004 | 0.0057 / 0.0056 | 0.064 / 0.031 | 1.7e-05 | 0.023 |
| hyundai2 (500) | 2.1e-05 / 2.4e-05 | 0.0048 / 0.01 | 0.52 / 1 | 0.027 / 0.026 | 0.0016 / 0.0026 | 0.00046 / 0.00074 | 0.024 / 0.022 | 1.7e-05 | 0.0071 |

**+-1 grey level of random noise, worst over other steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (427) | 0.00034 / 0.00021 | 0.083 / 0.095 | 12 / 16 | 7.7 / 3.9 | 0.15 / 0.16 | 0.071 / 0.1 | 14 / 30 | 0.00028 | 0.097 |
| tesla (500) | 0.00041 / 0.00021 | 0.038 / 0.05 | 5.7 / 9.1 | 1.9 / 1.4 | 0.23 / 0.069 | 0.038 / 0.079 | 7.8 / 27 | 0.00012 | 0.033 |
| gm (261) | 0.0017 / 0.0028 | 0.029 / 0.032 | 2.7 / 4.7 | 3 / 3.1 | 0.052 / 0.09 | 0.014 / 0.043 | 6 / 25 | 0.0011 | 0.034 |
| toyota3 (500) | 2.7e-05 / 1.9e-05 | 0.0048 / 0.0091 | 3.2 / 1.7 | 0.86 / 1.2 | 0.08 / 0.07 | 0.0047 / 0.033 | 3.4 / 3.7 | 1.6e-05 | 0.01 |
| ram (383) | 0.00016 / 0.00018 | 0.042 / 0.039 | 14 / 7.3 | 2.3 / 2.9 | 0.062 / 0.067 | 0.057 / 0.046 | 15 / 16 | 9.3e-05 | 0.08 |
| hyundai2 (500) | 0.00019 / 0.00026 | 0.016 / 0.052 | 3.8 / 5.5 | 0.32 / 0.17 | 0.036 / 0.086 | 0.023 / 0.023 | 4.2 / 7.5 | 0.00023 | 0.022 |

**1-sample horizontal shift, mean over other steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (427) | 0.00012 / 0.00013 | 0.017 / 0.024 | 1.8 / 2.3 | 1.1 / 1 | 0.016 / 0.015 | 0.0036 / 0.0082 | 0.097 / 0.1 | 5.7e-05 | 0.023 |
| tesla (500) | 0.00033 / 0.00026 | 0.011 / 0.022 | 1.3 / 1.7 | 0.28 / 0.36 | 0.015 / 0.015 | 0.014 / 0.033 | 0.072 / 0.092 | 5.6e-05 | 0.013 |
| gm (261) | 0.00039 / 0.00031 | 0.012 / 0.018 | 0.72 / 0.89 | 0.49 / 0.69 | 0.0073 / 0.012 | 0.0033 / 0.012 | 0.08 / 0.14 | 0.00012 | 0.017 |
| toyota3 (500) | 6.6e-05 / 4.8e-05 | 0.0057 / 0.0075 | 0.86 / 0.65 | 0.63 / 0.57 | 0.041 / 0.011 | 0.00073 / 0.0032 | 0.067 / 0.054 | 2.4e-05 | 0.0063 |
| ram (383) | 0.00016 / 0.00015 | 0.016 / 0.021 | 2.5 / 2.4 | 0.99 / 0.72 | 0.0099 / 0.011 | 0.011 / 0.019 | 0.097 / 0.098 | 6.4e-05 | 0.02 |
| hyundai2 (500) | 0.00023 / 0.00018 | 0.018 / 0.017 | 1.7 / 2.8 | 0.15 / 0.14 | 0.0055 / 0.0083 | 0.00092 / 0.0027 | 0.079 / 0.074 | 7.8e-05 | 0.021 |

**1-sample horizontal shift, worst over other steps; cells: new / old**

| clip (steps) | curvature (1/m) | accel (m/s^2) | plan x @10s (m) | plan y @10s (m) | lane-line prob | lead prob | raw outputs | new: curvature, plan formula | new: accel, plan formula |
|---|---|---|---|---|---|---|---|---|---|
| original (427) | 0.00054 / 0.00049 | 0.12 / 0.18 | 17 / 23 | 14 / 9 | 0.19 / 0.17 | 0.11 / 0.4 | 19 / 95 | 0.00059 | 0.09 |
| tesla (500) | 0.0015 / 0.00095 | 0.042 / 0.092 | 6.5 / 12 | 3.9 / 4 | 0.18 / 0.21 | 0.12 / 0.37 | 9.7 / 65 | 0.0003 | 0.052 |
| gm (261) | 0.0022 / 0.0027 | 0.051 / 0.081 | 3.1 / 12 | 6.9 / 5.8 | 0.1 / 0.2 | 0.029 / 0.17 | 7.2 / 60 | 0.0015 | 0.09 |
| toyota3 (500) | 9.6e-05 / 0.00011 | 0.016 / 0.026 | 3.7 / 3 | 2.3 / 4.3 | 0.61 / 0.12 | 0.015 / 0.039 | 6.7 / 11 | 7.6e-05 | 0.023 |
| ram (383) | 0.00053 / 0.00086 | 0.067 / 0.08 | 17 / 9.4 | 11 / 7.3 | 0.14 / 0.13 | 0.18 / 0.21 | 30 / 40 | 0.00079 | 0.067 |
| hyundai2 (500) | 0.00084 / 0.00064 | 0.049 / 0.09 | 11 / 15 | 0.82 / 0.82 | 0.12 / 0.12 | 0.064 / 0.076 | 15 / 28 | 0.00062 | 0.095 |

Ratio new / old of the mean floor over the six clips (warm steps), median (min to max): +-1 grey level noise: curvature 1.14 (0.86 to 1.95), acceleration 0.69 (0.48 to 0.89), plan x at 10 s 1.00 (0.50 to 2.89), plan y at 10 s 1.10 (0.96 to 1.17), lane-line probability 1.14 (0.62 to 1.70), lead probability 0.65 (0.26 to 0.89), raw outputs 1.19 (0.47 to 1.53). 1-sample shift: curvature 1.26 (0.93 to 1.57), acceleration 0.78 (0.49 to 1.02), plan x 0.98 (0.61 to 1.33), plan y 1.10 (0.77 to 1.26), lane 0.97 (0.59 to 3.65), lead 0.37 (0.19 to 0.52), raw 0.90 (0.52 to 1.25). The one large lane-line ratio is toyota3 under the shift (0.041 against 0.011).

Variation with the noise draw (an extra check, noise seeds 0 to 3, original, gm and ram, both models, +-1 grey level, mean over warm steps): the spread (max - min) / mean of the floor over the four draws is 4 to 21 percent for curvature, 4 to 21 for acceleration, 4 to 10 for plan x at 10 s, 2 to 11 for lane-line probability and 0 to 7 for the raw outputs. Examples (seed 0 to 3 range): original curvature new 4.4e-5 to 5.2e-5, old 4.5e-5 to 4.7e-5; ram plan x at 10 s new 2.3 to 2.5 m, old 0.85 to 0.88 m; gm curvature new 2.3e-4 to 2.9e-4, old 1.8e-4 to 2.0e-4. The new/old differences of the floor listed above that are larger than this spread (ram plan x at 10 s 2.8 x; gm curvature 1.4 x; gm raw outputs 0.5 x; ram raw outputs 1.5 x; ram acceleration 0.68 x) have non-overlapping ranges over the four draws. The lower acceleration floor of the new model (median ratio 0.69 over six clips) is not seen on gm (0.95) and its range overlaps on original (0.83). Differences of 20 percent or less are not distinguishable from the draw.

## Result 3: sensitivity of the new model against its own floor
Every cell: the variant's mean |change| over warm steps (500 per clip) of the new model, and in brackets that value divided by the +-1 grey level noise mean of the same clip. The rows "as shipped" and "float16 weights" are 0 by construction and left out. The 8 and 16 segment piecewise-linear rows exist for the original clip only (other clips: "-").

### Summary over the six clips: median (min..max) of the multiple of the floor, mean over warm steps
Columns: the new model by the `action` branch, by the plan formula, and the old model (plan formula). Old-model rows come from the old model re-run on the same clips and variants (rows that exist only for the new model have "-").


| variant | curvature, new (action) | curvature, new (plan formula) | curvature, old (plan formula) | accel, new (action) | accel, new (plan formula) | accel, old (plan formula) |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.023 (0.015..0.03) | 0.051 (0.033..0.064) | 0.03 (0.021..0.061) | 0.014 (0.0074..0.035) | 0.28 (0.17..2.4) | 0.28 (0.22..2.4) |
| tanh form, all nodes | 0.13 (0.05..0.17) | 0.091 (0.061..0.15) | - | 0.17 (0.083..0.27) | 0.14 (0.069..0.16) | - |
| exact erf form | 0.041 (0.013..0.07) | 0.036 (0.02..0.085) | 0.13 (0.048..0.15) | 0.03 (0.019..0.059) | 0.031 (0.025..0.093) | 0.17 (0.089..0.43) |
| x * sigmoid(1.702 x) | 5.9 (2.8..10) | 7.5 (3.1..21) | 7 (3..17) | 8 (3.4..23) | 4.7 (3.8..13) | 11 (4.4..15) |
| piecewise linear, 32 segments | 6.1 (1.1..9.1) | 4.1 (1.5..11) | 5.5 (2.8..12) | 4.8 (2.2..8) | 3.9 (1.8..7.3) | 5.6 (4.6..15) |
| piecewise linear, 64 segments | 1.6 (0.37..2.9) | 1.4 (0.67..2.3) | 1.9 (0.84..3.1) | 2 (0.79..2.3) | 1.6 (0.63..2.3) | 2.2 (1.4..3.8) |
| 8-bit linear, per output channel | 1.9 (0.99..5.4) | 5.1 (2.4..29) | 3.3 (1.4..5.1) | 4.7 (3.4..6.2) | 16 (6.9..68) | 17 (11..1.2e+02) |
| 8-bit linear, per output channel (by node type) | 2 (0.96..5.4) | 4.8 (2.4..28) | 3.3 (1.5..5.3) | 4.5 (3..6) | 16 (6.7..68) | 17 (11..1.2e+02) |
| 8-bit linear, per tensor | 48 (15..81) | 1.1e+02 (41..1.7e+02) | 1.3e+02 (46..2.5e+02) | 57 (20..90) | 85 (23..3.6e+02) | 2.9e+02 (2.1e+02..1.2e+03) |
| 8-bit lookup table (256 values per tensor) | 40 (10..78) | 28 (11..74) | 30 (14..1.1e+02) | 34 (18..55) | 42 (13..1e+02) | 36 (22..1.7e+02) |

| variant | plan x @10s, new | plan x @10s, old | lane-line prob, new | lane-line prob, old | lead prob, new | lead prob, old | raw outputs, new | raw outputs, old |
|---|---|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.033 (0.014..0.12) | 0.023 (0.017..0.15) | 0.02 (0.01..0.03) | 0.03 (0.023..0.065) | 0.015 (0.0085..0.022) | 0.02 (0.012..0.022) | 0.023 (0.016..0.046) | 0.025 (0.016..0.056) |
| tanh form, all nodes | 0.11 (0.036..0.24) | - | 0.076 (0.043..0.16) | - | 0.088 (0.037..0.28) | - | 0.11 (0.058..0.13) | - |
| exact erf form | 0.065 (0.027..0.15) | 0.1 (0.076..0.15) | 0.17 (0.077..0.28) | 0.13 (0.07..0.15) | 0.03 (0.015..0.047) | 0.1 (0.074..0.13) | 0.085 (0.052..0.11) | 0.1 (0.071..0.12) |
| x * sigmoid(1.702 x) | 5 (2.3..13) | 7.1 (5.2..8.6) | 7.8 (3.9..28) | 6.5 (3.5..8.9) | 3.6 (2.7..6.1) | 5.1 (3.7..11) | 5.3 (4.2..8.8) | 7.1 (4.3..8.1) |
| piecewise linear, 32 segments | 2.9 (1.3..6.3) | 4.9 (3.2..9.5) | 3.4 (2..6.7) | 7.7 (3.3..11) | 2.8 (1.9..4.8) | 7 (3.5..12) | 3.4 (2.2..5.6) | 6.1 (3.9..8) |
| piecewise linear, 64 segments | 1.4 (0.49..1.9) | 1.3 (1.1..2.2) | 1 (0.67..1.7) | 2.1 (1.2..3.1) | 0.94 (0.47..2.6) | 1.7 (1.1..2.7) | 1.3 (0.75..1.7) | 1.7 (1.1..2.1) |
| 8-bit linear, per output channel | 2.8 (1.1..15) | 2.4 (1.6..3.4) | 1.9 (1.6..4.2) | 2.7 (1.8..4.3) | 2.4 (1.4..11) | 3.4 (2.9..4.2) | 2 (1.5..5.8) | 2.9 (2.2..3.4) |
| 8-bit linear, per output channel (by node type) | 2.7 (1.1..15) | 2.4 (1.7..3.3) | 1.9 (1.6..4.2) | 2.7 (1.8..4.3) | 2.5 (1.4..12) | 3.4 (2.9..4.2) | 2 (1.5..5.8) | 2.9 (2.2..3.4) |
| 8-bit linear, per tensor | 45 (15..1.3e+02) | 1.3e+02 (67..2.7e+02) | 34 (11..88) | 95 (35..1.3e+02) | 77 (21..8.2e+02) | 99 (27..6.6e+02) | 34 (16..62) | 57 (34..1.1e+02) |
| 8-bit lookup table (256 values per tensor) | 26 (10..44) | 41 (22..50) | 27 (16..67) | 38 (21..1.1e+02) | 42 (12..3.6e+02) | 49 (21..3.9e+02) | 20 (14..34) | 29 (25..38) |

How the variants sit against the floor (median over clips; ranges above):
- **Float16 weights (onnxruntime float16 model)**: below the floor on every quantity for the new model (median over clips): curvature 0.015 to 0.03 x floor (action) and 0.033 to 0.064 (plan formula), action-derived acceleration 0.0074 to 0.035, raw outputs 0.016 to 0.046. Through the plan formula the acceleration is 0.17 to 2.4 x floor (median 0.28); the one clip above 1.5 x is toyota3 (2.4 x), where that floor is small. The old model gives the same: 0.28 (0.22 to 2.4).
- **GELU "exact erf form"** (18 tanh nodes changed): 0.013 to 0.28 x floor on every quantity. **"tanh form, all nodes"** (19 erf nodes changed): 0.036 to 0.28 x floor. Both below the floor.
- **GELU x * sigmoid(1.702 x)**: above the floor. Curvature 2.8 to 10 x (median 5.9), acceleration (action) 3.4 to 23 x (8.0), lane-line probability 3.9 to 28 x, lead probability 2.7 to 6.1 x.
- **GELU piecewise linear, 64 segments**: at or near the floor (medians 0.94 to 2.0 x). Curvature 0.37 to 2.9 x (1.6), acceleration 0.79 to 2.3 x (2.0), lane 0.67 to 1.7 x, lead 0.47 to 2.6 x, plan x at 10 s 0.49 to 1.9 x. **32 segments**: above, 1.1 to 9.1 x on curvature (6.1), 2.2 to 8.0 x on acceleration (4.8).
- **8-bit per output channel**: curvature 0.99 to 5.4 x (1.9, near), lane 1.6 to 4.2 x (1.9), plan x at 10 s 1.1 to 15 x (2.8), lead 1.4 to 11 x (2.4). Acceleration by the action branch 3.4 to 6.2 x (4.7, above); by the plan formula 6.9 to 68 x (16).
- **8-bit per tensor**: far above on every quantity: curvature 15 to 81 x (48), acceleration 20 to 90 x (57), lane 11 to 88 x.
- **8-bit lookup table (256 values per tensor)**: far above: curvature 10 to 78 x (40), acceleration 18 to 55 x (34), lane 16 to 67 x.

### Has any old-model conclusion reversed?
No. The order of the variants by multiple of the floor is the same for old and new (float16 < erf < PWL-64 < 8-bit per channel < PWL-32 ~ sigmoid << 8-bit lookup table < 8-bit per tensor on most quantities). Float16 and both erf forms are below the floor for both models, sigmoid is above it for both, the lookup table and per-tensor 8-bit are far above it for both. No variant moves from below the floor to above it or the reverse. On the medians over the six clips (new by the `action` branch against old), 11 variant-quantity pairs (counting the new model's plan-formula columns) sit one band lower for the new model, none one band higher: sigmoid acceleration (8.0 above; old 10.6 far above); PWL-32 plan x at 10 s (2.95 near; old 4.9 above) and lead probability (2.8; old 7.0); PWL-64 raw outputs (1.26 at; old 1.7 near), lane-line probability (1.0; old 2.1) and lead probability (0.94; old 1.7); 8-bit per channel curvature (1.9 near; old 3.3 above), acceleration (4.7 above; old 17 far above) and lead probability (2.4; old 3.4). Most of these are within 2x of a band edge. The 8-bit per channel acceleration difference is the branch: the new model through the plan formula gives 16 x, the old model 17 x. The sigmoid acceleration difference is not only the branch: the new model through the plan formula gives 4.7 x, also one band below the old 10.6 x. Two further differences that are the model: exact-erf GELU is smaller against the floor on the new model (0.04 against 0.13 for curvature) because 19 of its 37 nodes already are erf; and raw-output differences of the compression variants are lower in absolute terms on the new model for 8-bit per channel (mean 0.11 against 0.14 on original) and for the lookup table (1.0 against 1.6).

### Per clip, new model (absolute value and multiple of the floor)
**raw output (all outputs): new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00096 (0.016x) | 0.00085 (0.02x) | 0.00081 (0.026x) | 0.0012 (0.046x) | 0.00098 (0.017x) | 0.00077 (0.032x) |
| tanh form, all nodes | 0.0039 (0.067x) | 0.0025 (0.058x) | 0.0035 (0.11x) | 0.0034 (0.13x) | 0.0068 (0.12x) | 0.0025 (0.1x) |
| exact erf form | 0.0032 (0.055x) | 0.003 (0.071x) | 0.0031 (0.098x) | 0.0028 (0.11x) | 0.0031 (0.052x) | 0.0026 (0.11x) |
| x * sigmoid(1.702 x) | 0.26 (4.4x) | 0.18 (4.2x) | 0.28 (8.8x) | 0.16 (6.2x) | 0.25 (4.2x) | 0.2 (8.2x) |
| piecewise linear, 8 segments | 2.2 (37x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.51 (8.7x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.14 (2.4x) | 0.094 (2.2x) | 0.15 (4.9x) | 0.11 (4.3x) | 0.15 (2.5x) | 0.14 (5.6x) |
| piecewise linear, 64 segments | 0.044 (0.75x) | 0.032 (0.75x) | 0.046 (1.5x) | 0.041 (1.6x) | 0.062 (1.1x) | 0.042 (1.7x) |
| 8-bit linear, per output channel | 0.11 (1.9x) | 0.07 (1.6x) | 0.064 (2x) | 0.15 (5.8x) | 0.087 (1.5x) | 0.08 (3.3x) |
| 8-bit linear, per output channel (by node type) | 0.11 (1.9x) | 0.07 (1.6x) | 0.065 (2x) | 0.15 (5.8x) | 0.088 (1.5x) | 0.081 (3.3x) |
| 8-bit linear, per tensor | 0.97 (16x) | 1.5 (35x) | 1 (32x) | 1.6 (62x) | 1.2 (20x) | 0.93 (38x) |
| 8-bit lookup table (256 values per tensor) | 1 (17x) | 0.65 (15x) | 1.1 (34x) | 0.6 (23x) | 0.8 (14x) | 0.78 (32x) |

**curvature (1/m): new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 8.3e-07 (0.017x) | 7.4e-07 (0.015x) | 6.1e-06 (0.026x) | 1.3e-07 (0.03x) | 2.1e-06 (0.021x) | 6.1e-07 (0.03x) |
| tanh form, all nodes | 2.6e-06 (0.054x) | 2.5e-06 (0.05x) | 3.9e-05 (0.17x) | 5.9e-07 (0.14x) | 1.2e-05 (0.11x) | 3.3e-06 (0.16x) |
| exact erf form | 6.4e-07 (0.013x) | 1.9e-06 (0.037x) | 1.2e-05 (0.05x) | 1.9e-07 (0.045x) | 2.1e-06 (0.02x) | 1.4e-06 (0.07x) |
| x * sigmoid(1.702 x) | 0.00013 (2.8x) | 0.00014 (2.8x) | 0.0024 (10x) | 2.2e-05 (5.2x) | 0.00068 (6.5x) | 0.00016 (7.7x) |
| piecewise linear, 8 segments | 0.0038 (79x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.00048 (10x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.0001 (2.2x) | 5.8e-05 (1.1x) | 0.0019 (8.3x) | 3.3e-05 (7.8x) | 0.00045 (4.3x) | 0.00019 (9.1x) |
| piecewise linear, 64 segments | 3.1e-05 (0.64x) | 1.9e-05 (0.37x) | 0.00067 (2.9x) | 9.4e-06 (2.2x) | 0.0001 (0.96x) | 4.7e-05 (2.3x) |
| 8-bit linear, per output channel | 8e-05 (1.7x) | 5e-05 (0.99x) | 0.0005 (2.2x) | 1.8e-05 (4.2x) | 0.00011 (1.1x) | 0.00011 (5.4x) |
| 8-bit linear, per output channel (by node type) | 8.2e-05 (1.7x) | 4.8e-05 (0.96x) | 0.00053 (2.3x) | 1.8e-05 (4.2x) | 0.00011 (1.1x) | 0.00011 (5.4x) |
| 8-bit linear, per tensor | 0.0007 (15x) | 0.002 (40x) | 0.019 (81x) | 0.00011 (27x) | 0.0057 (55x) | 0.0013 (61x) |
| 8-bit lookup table (256 values per tensor) | 0.001 (21x) | 0.00052 (10x) | 0.018 (78x) | 0.00015 (37x) | 0.006 (58x) | 0.00088 (43x) |

**accel (m/s^2): new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 9.3e-05 (0.0074x) | 9.6e-05 (0.01x) | 0.00012 (0.017x) | 5e-05 (0.035x) | 0.00015 (0.014x) | 6.4e-05 (0.013x) |
| tanh form, all nodes | 0.0012 (0.093x) | 0.00078 (0.083x) | 0.0011 (0.17x) | 0.00038 (0.27x) | 0.0019 (0.18x) | 0.00083 (0.17x) |
| exact erf form | 0.00025 (0.019x) | 0.00019 (0.02x) | 0.0004 (0.059x) | 8.2e-05 (0.058x) | 0.00034 (0.033x) | 0.00014 (0.028x) |
| x * sigmoid(1.702 x) | 0.055 (4.3x) | 0.032 (3.4x) | 0.086 (13x) | 0.032 (23x) | 0.08 (7.5x) | 0.041 (8.5x) |
| piecewise linear, 8 segments | 0.45 (35x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.097 (7.7x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.032 (2.5x) | 0.021 (2.2x) | 0.054 (8x) | 0.0068 (4.8x) | 0.051 (4.8x) | 0.029 (6x) |
| piecewise linear, 64 segments | 0.011 (0.89x) | 0.0074 (0.79x) | 0.016 (2.3x) | 0.003 (2.1x) | 0.019 (1.8x) | 0.011 (2.3x) |
| 8-bit linear, per output channel | 0.064 (5x) | 0.044 (4.7x) | 0.023 (3.4x) | 0.0088 (6.2x) | 0.043 (4.1x) | 0.023 (4.7x) |
| 8-bit linear, per output channel (by node type) | 0.062 (4.9x) | 0.042 (4.5x) | 0.02 (3x) | 0.0085 (6x) | 0.041 (3.9x) | 0.022 (4.5x) |
| 8-bit linear, per tensor | 0.25 (20x) | 0.84 (90x) | 0.37 (55x) | 0.058 (41x) | 0.92 (87x) | 0.29 (59x) |
| 8-bit lookup table (256 values per tensor) | 0.22 (18x) | 0.32 (34x) | 0.37 (55x) | 0.047 (33x) | 0.44 (42x) | 0.13 (27x) |

**curvature, plan formula (1/m): new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 1.2e-06 (0.033x) | 1.1e-06 (0.056x) | 7.8e-06 (0.05x) | 2.2e-07 (0.064x) | 3.8e-06 (0.037x) | 8.7e-07 (0.051x) |
| tanh form, all nodes | 2.2e-06 (0.061x) | 1.4e-06 (0.071x) | 2.4e-05 (0.15x) | 3.8e-07 (0.11x) | 6.4e-06 (0.061x) | 2.1e-06 (0.12x) |
| exact erf form | 8.3e-07 (0.023x) | 1.6e-06 (0.083x) | 4.5e-06 (0.029x) | 2.9e-07 (0.085x) | 2.1e-06 (0.02x) | 7.5e-07 (0.044x) |
| x * sigmoid(1.702 x) | 0.00011 (3.1x) | 8e-05 (4.2x) | 0.0032 (21x) | 2.6e-05 (7.7x) | 0.0012 (11x) | 0.00012 (7.3x) |
| piecewise linear, 8 segments | 0.0032 (89x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.00027 (7.6x) | - | - | - | - | - |
| piecewise linear, 32 segments | 5.4e-05 (1.5x) | 7.1e-05 (3.7x) | 0.0018 (11x) | 1.1e-05 (3.3x) | 0.00058 (5.6x) | 7.6e-05 (4.4x) |
| piecewise linear, 64 segments | 2.4e-05 (0.67x) | 2.6e-05 (1.4x) | 0.00036 (2.3x) | 4.8e-06 (1.4x) | 9.3e-05 (0.89x) | 2.6e-05 (1.5x) |
| 8-bit linear, per output channel | 0.00017 (4.7x) | 0.00057 (29x) | 0.00067 (4.3x) | 1.9e-05 (5.5x) | 0.00025 (2.4x) | 0.00023 (14x) |
| 8-bit linear, per output channel (by node type) | 0.00015 (4.1x) | 0.00054 (28x) | 0.00064 (4.1x) | 1.9e-05 (5.4x) | 0.00025 (2.4x) | 0.00021 (13x) |
| 8-bit linear, per tensor | 0.0017 (47x) | 0.0033 (1.7e+02x) | 0.016 (1e+02x) | 0.00049 (1.4e+02x) | 0.0043 (41x) | 0.0019 (1.1e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.00083 (23x) | 0.00022 (11x) | 0.012 (74x) | 6.1e-05 (18x) | 0.0033 (32x) | 0.0007 (41x) |

**accel, plan formula (m/s^2): new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.0038 (0.17x) | 0.0034 (0.37x) | 0.0018 (0.21x) | 0.006 (2.4x) | 0.0042 (0.19x) | 0.0025 (0.36x) |
| tanh form, all nodes | 0.0015 (0.069x) | 0.0011 (0.12x) | 0.0013 (0.15x) | 0.00041 (0.16x) | 0.0035 (0.16x) | 0.00094 (0.13x) |
| exact erf form | 0.00056 (0.025x) | 0.0003 (0.032x) | 0.00079 (0.093x) | 7.2e-05 (0.028x) | 0.00066 (0.03x) | 0.00045 (0.063x) |
| x * sigmoid(1.702 x) | 0.083 (3.8x) | 0.04 (4.3x) | 0.11 (13x) | 0.011 (4.4x) | 0.11 (5x) | 0.062 (8.7x) |
| piecewise linear, 8 segments | 0.62 (28x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.1 (4.6x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.039 (1.8x) | 0.032 (3.5x) | 0.062 (7.3x) | 0.011 (4.4x) | 0.075 (3.3x) | 0.039 (5.4x) |
| piecewise linear, 64 segments | 0.014 (0.63x) | 0.011 (1.2x) | 0.019 (2.3x) | 0.0042 (1.7x) | 0.033 (1.5x) | 0.014 (1.9x) |
| 8-bit linear, per output channel | 0.15 (6.9x) | 0.13 (14x) | 0.19 (23x) | 0.17 (68x) | 0.22 (9.7x) | 0.13 (19x) |
| 8-bit linear, per output channel (by node type) | 0.15 (6.7x) | 0.13 (14x) | 0.19 (22x) | 0.17 (68x) | 0.22 (9.7x) | 0.13 (18x) |
| 8-bit linear, per tensor | 0.51 (23x) | 0.67 (72x) | 1.2 (1.4e+02x) | 0.9 (3.6e+02x) | 0.81 (36x) | 0.7 (98x) |
| 8-bit lookup table (256 values per tensor) | 0.59 (27x) | 0.37 (40x) | 0.38 (44x) | 0.25 (1e+02x) | 0.29 (13x) | 0.56 (79x) |

**plan x @10s (m): new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.031 (0.024x) | 0.023 (0.023x) | 0.018 (0.041x) | 0.067 (0.12x) | 0.034 (0.014x) | 0.021 (0.041x) |
| tanh form, all nodes | 0.08 (0.061x) | 0.036 (0.036x) | 0.064 (0.15x) | 0.14 (0.24x) | 0.3 (0.12x) | 0.057 (0.11x) |
| exact erf form | 0.059 (0.045x) | 0.055 (0.055x) | 0.063 (0.15x) | 0.042 (0.074x) | 0.067 (0.027x) | 0.058 (0.11x) |
| x * sigmoid(1.702 x) | 7.9 (6.1x) | 3.8 (3.8x) | 5.4 (13x) | 1.3 (2.3x) | 7.4 (3x) | 4.1 (8x) |
| piecewise linear, 8 segments | 46 (35x) | - | - | - | - | - |
| piecewise linear, 16 segments | 14 (11x) | - | - | - | - | - |
| piecewise linear, 32 segments | 3 (2.3x) | 1.3 (1.3x) | 2.7 (6.3x) | 2 (3.6x) | 4.2 (1.7x) | 3 (5.8x) |
| piecewise linear, 64 segments | 0.85 (0.65x) | 0.48 (0.49x) | 0.79 (1.9x) | 1 (1.9x) | 2.3 (0.93x) | 0.96 (1.9x) |
| 8-bit linear, per output channel | 3.7 (2.9x) | 1.9 (1.9x) | 1.2 (2.8x) | 8.4 (15x) | 2.7 (1.1x) | 2.7 (5.1x) |
| 8-bit linear, per output channel (by node type) | 3.7 (2.8x) | 1.9 (1.9x) | 1.1 (2.6x) | 8.4 (15x) | 2.7 (1.1x) | 2.7 (5.1x) |
| 8-bit linear, per tensor | 20 (16x) | 68 (68x) | 21 (51x) | 71 (1.3e+02x) | 38 (15x) | 20 (39x) |
| 8-bit lookup table (256 values per tensor) | 35 (27x) | 23 (23x) | 14 (32x) | 13 (24x) | 26 (10x) | 23 (44x) |

**lane-line prob: new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00012 (0.01x) | 0.00014 (0.014x) | 5.2e-05 (0.03x) | 8e-05 (0.012x) | 9.7e-05 (0.025x) | 4.6e-05 (0.028x) |
| tanh form, all nodes | 0.00069 (0.058x) | 0.00041 (0.043x) | 0.00016 (0.094x) | 0.00033 (0.051x) | 0.00039 (0.099x) | 0.00026 (0.16x) |
| exact erf form | 0.00092 (0.077x) | 0.0013 (0.14x) | 0.00033 (0.19x) | 0.0014 (0.21x) | 0.0011 (0.28x) | 0.00026 (0.16x) |
| x * sigmoid(1.702 x) | 0.047 (3.9x) | 0.051 (5.4x) | 0.018 (11x) | 0.026 (4x) | 0.04 (10x) | 0.047 (28x) |
| piecewise linear, 8 segments | 0.21 (18x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.075 (6.3x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.024 (2x) | 0.028 (3x) | 0.012 (6.7x) | 0.021 (3.2x) | 0.014 (3.6x) | 0.011 (6.7x) |
| piecewise linear, 64 segments | 0.008 (0.67x) | 0.0071 (0.76x) | 0.0028 (1.6x) | 0.0052 (0.81x) | 0.0048 (1.2x) | 0.0028 (1.7x) |
| 8-bit linear, per output channel | 0.02 (1.7x) | 0.015 (1.6x) | 0.0072 (4.2x) | 0.01 (1.6x) | 0.0091 (2.3x) | 0.0033 (2x) |
| 8-bit linear, per output channel (by node type) | 0.02 (1.7x) | 0.015 (1.6x) | 0.0072 (4.2x) | 0.01 (1.6x) | 0.0091 (2.3x) | 0.0033 (2x) |
| 8-bit linear, per tensor | 0.13 (11x) | 0.11 (12x) | 0.13 (73x) | 0.19 (30x) | 0.15 (38x) | 0.14 (88x) |
| 8-bit lookup table (256 values per tensor) | 0.25 (21x) | 0.16 (17x) | 0.059 (34x) | 0.22 (34x) | 0.063 (16x) | 0.11 (67x) |

**lead prob: new model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 2.4e-05 (0.0085x) | 8.7e-05 (0.015x) | 3.1e-05 (0.014x) | 6.8e-06 (0.022x) | 6.3e-05 (0.012x) | 7.2e-06 (0.016x) |
| tanh form, all nodes | 0.0001 (0.037x) | 0.00044 (0.078x) | 0.00011 (0.053x) | 8.6e-05 (0.28x) | 0.00052 (0.097x) | 4.9e-05 (0.11x) |
| exact erf form | 4.1e-05 (0.015x) | 0.00018 (0.032x) | 8.9e-05 (0.041x) | 1.4e-05 (0.047x) | 0.00015 (0.027x) | 1.1e-05 (0.024x) |
| x * sigmoid(1.702 x) | 0.0076 (2.7x) | 0.035 (6.1x) | 0.0099 (4.6x) | 0.0012 (4x) | 0.017 (3.2x) | 0.0014 (3.1x) |
| piecewise linear, 8 segments | 0.56 (2e+02x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.02 (7.2x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.0054 (1.9x) | 0.026 (4.7x) | 0.0064 (3x) | 0.0015 (4.8x) | 0.013 (2.3x) | 0.0012 (2.7x) |
| piecewise linear, 64 segments | 0.0013 (0.47x) | 0.0071 (1.3x) | 0.0018 (0.85x) | 0.00079 (2.6x) | 0.0048 (0.9x) | 0.00045 (0.98x) |
| 8-bit linear, per output channel | 0.013 (4.6x) | 0.0085 (1.5x) | 0.0034 (1.6x) | 0.0033 (11x) | 0.0073 (1.4x) | 0.0015 (3.2x) |
| 8-bit linear, per output channel (by node type) | 0.013 (4.7x) | 0.0085 (1.5x) | 0.0039 (1.8x) | 0.0036 (12x) | 0.0078 (1.4x) | 0.0015 (3.3x) |
| 8-bit linear, per tensor | 0.29 (1e+02x) | 0.28 (50x) | 0.072 (33x) | 0.24 (7.8e+02x) | 0.11 (21x) | 0.38 (8.2e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.18 (66x) | 0.092 (16x) | 0.037 (17x) | 0.11 (3.5e+02x) | 0.064 (12x) | 0.17 (3.6e+02x) |

### Per clip, old model, same variants, same clips (absolute value and multiple of the old floor)
Curvature and acceleration here are the old model's plan-derived ones. These numbers equal the cross-clip tables of "More clips" above: all 624 cells of the mean and worst-step tables for raw outputs, curvature, acceleration, plan x and y at 10 s, lane and lead probability (old model, six clips, every variant both runs share) equal the printed two-digit values.

**raw output (all outputs): old model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00098 (0.016x) | 0.0008 (0.024x) | 0.0013 (0.019x) | 0.0011 (0.056x) | 0.001 (0.027x) | 0.00069 (0.032x) |
| exact erf form | 0.0044 (0.071x) | 0.0036 (0.11x) | 0.0067 (0.099x) | 0.0024 (0.12x) | 0.0046 (0.12x) | 0.0021 (0.096x) |
| x * sigmoid(1.702 x) | 0.26 (4.3x) | 0.23 (6.8x) | 0.5 (7.4x) | 0.14 (7.3x) | 0.31 (8.1x) | 0.15 (6.9x) |
| piecewise linear, 32 segments | 0.24 (3.9x) | 0.17 (5x) | 0.41 (6x) | 0.16 (8x) | 0.24 (6.1x) | 0.14 (6.4x) |
| piecewise linear, 64 segments | 0.07 (1.1x) | 0.051 (1.5x) | 0.11 (1.7x) | 0.039 (2x) | 0.066 (1.7x) | 0.046 (2.1x) |
| 8-bit linear, per output channel | 0.14 (2.2x) | 0.095 (2.8x) | 0.16 (2.3x) | 0.06 (3x) | 0.13 (3.4x) | 0.065 (3x) |
| 8-bit linear, per output channel (by node type) | 0.14 (2.2x) | 0.095 (2.8x) | 0.16 (2.3x) | 0.06 (3x) | 0.13 (3.4x) | 0.065 (2.9x) |
| 8-bit linear, per tensor | 2.1 (34x) | 2.1 (62x) | 3.1 (45x) | 2.1 (1.1e+02x) | 1.9 (51x) | 2.3 (1.1e+02x) |
| 8-bit lookup table (256 values per tensor) | 1.6 (25x) | 0.89 (26x) | 1.7 (26x) | 0.71 (35x) | 1.2 (32x) | 0.84 (38x) |

**curvature (1/m): old model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 1e-06 (0.021x) | 7.4e-07 (0.029x) | 8e-06 (0.042x) | 1.3e-07 (0.032x) | 4.1e-06 (0.061x) | 6.4e-07 (0.027x) |
| exact erf form | 2.3e-06 (0.048x) | 3.2e-06 (0.12x) | 2.6e-05 (0.14x) | 5.5e-07 (0.14x) | 1e-05 (0.15x) | 2.5e-06 (0.11x) |
| x * sigmoid(1.702 x) | 0.00014 (3x) | 0.0002 (7.9x) | 0.0028 (15x) | 2.4e-05 (5.9x) | 0.0011 (17x) | 0.00015 (6.1x) |
| piecewise linear, 32 segments | 0.00013 (2.8x) | 9.4e-05 (3.7x) | 0.0018 (9.4x) | 2.5e-05 (6.3x) | 0.00077 (12x) | 0.00011 (4.7x) |
| piecewise linear, 64 segments | 4e-05 (0.84x) | 3.4e-05 (1.3x) | 0.00042 (2.2x) | 8.9e-06 (2.2x) | 0.0002 (3.1x) | 3.7e-05 (1.6x) |
| 8-bit linear, per output channel | 6.8e-05 (1.4x) | 0.00013 (5.1x) | 0.00055 (2.9x) | 1.5e-05 (3.7x) | 0.00029 (4.4x) | 5.2e-05 (2.1x) |
| 8-bit linear, per output channel (by node type) | 6.9e-05 (1.5x) | 0.00014 (5.3x) | 0.00055 (2.9x) | 1.5e-05 (3.7x) | 0.00028 (4.3x) | 5.1e-05 (2.1x) |
| 8-bit linear, per tensor | 0.0022 (46x) | 0.0036 (1.4e+02x) | 0.023 (1.2e+02x) | 0.001 (2.5e+02x) | 0.0098 (1.5e+02x) | 0.002 (82x) |
| 8-bit lookup table (256 values per tensor) | 0.0014 (29x) | 0.00037 (14x) | 0.02 (1e+02x) | 7.8e-05 (20x) | 0.0071 (1.1e+02x) | 0.00076 (31x) |

**accel (m/s^2): old model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.0042 (0.29x) | 0.0029 (0.22x) | 0.0019 (0.23x) | 0.0055 (2.4x) | 0.0041 (0.27x) | 0.003 (0.3x) |
| exact erf form | 0.002 (0.14x) | 0.0024 (0.18x) | 0.0018 (0.23x) | 0.001 (0.43x) | 0.0026 (0.17x) | 0.00089 (0.089x) |
| x * sigmoid(1.702 x) | 0.094 (6.6x) | 0.16 (12x) | 0.12 (15x) | 0.023 (10x) | 0.17 (11x) | 0.044 (4.4x) |
| piecewise linear, 32 segments | 0.071 (5x) | 0.095 (7.1x) | 0.12 (15x) | 0.011 (4.6x) | 0.092 (6x) | 0.052 (5.2x) |
| piecewise linear, 64 segments | 0.024 (1.7x) | 0.028 (2.1x) | 0.031 (3.8x) | 0.0054 (2.3x) | 0.022 (1.4x) | 0.023 (2.3x) |
| 8-bit linear, per output channel | 0.15 (11x) | 0.2 (15x) | 0.23 (28x) | 0.27 (1.2e+02x) | 0.2 (13x) | 0.19 (19x) |
| 8-bit linear, per output channel (by node type) | 0.16 (11x) | 0.2 (15x) | 0.23 (29x) | 0.27 (1.2e+02x) | 0.2 (13x) | 0.19 (19x) |
| 8-bit linear, per tensor | 3.6 (2.5e+02x) | 3.3 (2.5e+02x) | 2.6 (3.2e+02x) | 2.7 (1.2e+03x) | 3.2 (2.1e+02x) | 3.2 (3.2e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.32 (22x) | 0.5 (37x) | 0.57 (70x) | 0.39 (1.7e+02x) | 0.53 (35x) | 0.3 (30x) |

**plan x @10s (m): old model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.026 (0.019x) | 0.018 (0.019x) | 0.014 (0.026x) | 0.062 (0.15x) | 0.025 (0.029x) | 0.017 (0.017x) |
| exact erf form | 0.12 (0.086x) | 0.091 (0.095x) | 0.067 (0.13x) | 0.062 (0.15x) | 0.092 (0.11x) | 0.078 (0.076x) |
| x * sigmoid(1.702 x) | 7.3 (5.5x) | 6.3 (6.6x) | 4.4 (8.6x) | 3.4 (8.3x) | 6.5 (7.5x) | 5.4 (5.2x) |
| piecewise linear, 32 segments | 5.2 (3.8x) | 4.4 (4.6x) | 4.2 (8.1x) | 4 (9.5x) | 4.4 (5.1x) | 3.3 (3.2x) |
| piecewise linear, 64 segments | 1.6 (1.2x) | 1.1 (1.2x) | 1.2 (2.2x) | 0.89 (2.1x) | 0.96 (1.1x) | 1.5 (1.4x) |
| 8-bit linear, per output channel | 4.6 (3.4x) | 2.1 (2.2x) | 0.97 (1.9x) | 0.68 (1.6x) | 2.3 (2.7x) | 3.1 (3x) |
| 8-bit linear, per output channel (by node type) | 4.5 (3.3x) | 2.1 (2.2x) | 0.94 (1.8x) | 0.7 (1.7x) | 2.3 (2.7x) | 3.1 (3x) |
| 8-bit linear, per tensor | 90 (67x) | 1.4e+02 (1.5e+02x) | 1.4e+02 (2.7e+02x) | 41 (99x) | 94 (1.1e+02x) | 1.5e+02 (1.4e+02x) |
| 8-bit lookup table (256 values per tensor) | 54 (41x) | 48 (50x) | 21 (42x) | 9 (22x) | 43 (50x) | 37 (36x) |

**lane-line prob: old model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00025 (0.023x) | 0.00017 (0.031x) | 8e-05 (0.029x) | 0.00011 (0.023x) | 0.00011 (0.034x) | 0.00017 (0.065x) |
| exact erf form | 0.00075 (0.07x) | 0.00065 (0.12x) | 0.00029 (0.1x) | 0.00073 (0.14x) | 0.00047 (0.14x) | 0.00038 (0.15x) |
| x * sigmoid(1.702 x) | 0.037 (3.5x) | 0.037 (6.7x) | 0.014 (5.1x) | 0.045 (8.9x) | 0.029 (8.5x) | 0.016 (6.4x) |
| piecewise linear, 32 segments | 0.035 (3.3x) | 0.031 (5.7x) | 0.022 (7.8x) | 0.038 (7.5x) | 0.032 (9.5x) | 0.027 (11x) |
| piecewise linear, 64 segments | 0.013 (1.2x) | 0.009 (1.6x) | 0.0076 (2.7x) | 0.0085 (1.7x) | 0.0084 (2.5x) | 0.0081 (3.1x) |
| 8-bit linear, per output channel | 0.02 (1.8x) | 0.016 (2.9x) | 0.0068 (2.4x) | 0.011 (2.1x) | 0.012 (3.5x) | 0.011 (4.3x) |
| 8-bit linear, per output channel (by node type) | 0.02 (1.8x) | 0.016 (2.9x) | 0.0068 (2.4x) | 0.011 (2.1x) | 0.012 (3.5x) | 0.011 (4.3x) |
| 8-bit linear, per tensor | 0.49 (46x) | 0.44 (80x) | 0.098 (35x) | 0.68 (1.3e+02x) | 0.41 (1.2e+02x) | 0.28 (1.1e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.22 (21x) | 0.18 (32x) | 0.12 (45x) | 0.23 (46x) | 0.099 (29x) | 0.28 (1.1e+02x) |

**lead prob: old model, mean over warm steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 3.8e-05 (0.012x) | 0.0001 (0.013x) | 9.1e-05 (0.021x) | 2.6e-05 (0.022x) | 0.00011 (0.018x) | 1.6e-05 (0.022x) |
| exact erf form | 0.00034 (0.11x) | 0.00067 (0.081x) | 0.00045 (0.1x) | 8.7e-05 (0.074x) | 0.00078 (0.13x) | 7.1e-05 (0.096x) |
| x * sigmoid(1.702 x) | 0.017 (5.5x) | 0.036 (4.4x) | 0.021 (4.8x) | 0.0044 (3.7x) | 0.04 (6.6x) | 0.0078 (11x) |
| piecewise linear, 32 segments | 0.019 (6x) | 0.029 (3.5x) | 0.042 (9.8x) | 0.0064 (5.5x) | 0.049 (8.1x) | 0.009 (12x) |
| piecewise linear, 64 segments | 0.0041 (1.3x) | 0.0088 (1.1x) | 0.011 (2.7x) | 0.0017 (1.5x) | 0.012 (2x) | 0.0016 (2.2x) |
| 8-bit linear, per output channel | 0.0092 (2.9x) | 0.035 (4.2x) | 0.013 (3.1x) | 0.0039 (3.3x) | 0.021 (3.5x) | 0.0026 (3.5x) |
| 8-bit linear, per output channel (by node type) | 0.0092 (2.9x) | 0.035 (4.2x) | 0.013 (3.1x) | 0.0039 (3.3x) | 0.021 (3.5x) | 0.0026 (3.5x) |
| 8-bit linear, per tensor | 0.16 (52x) | 0.22 (27x) | 0.61 (1.4e+02x) | 0.77 (6.6e+02x) | 0.46 (76x) | 0.09 (1.2e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.35 (1.1e+02x) | 0.17 (21x) | 0.12 (29x) | 0.08 (68x) | 0.14 (23x) | 0.29 (3.9e+02x) |

### Worst single step, new model (value over the 500 warm steps, and multiple of the worst-step change under +-1 grey level noise)
**curvature (1/m): new model, worst over warm steps; cell = value (multiple of the +-1 grey level noise worst of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 7e-06 (0.021x) | 8.8e-06 (0.022x) | 5.4e-05 (0.018x) | 9.1e-07 (0.034x) | 3.4e-05 (0.022x) | 3.9e-06 (0.021x) |
| tanh form, all nodes | 2e-05 (0.06x) | 2e-05 (0.05x) | 0.00051 (0.17x) | 1.9e-06 (0.071x) | 0.00014 (0.093x) | 1.7e-05 (0.09x) |
| exact erf form | 1.8e-06 (0.0054x) | 1.1e-05 (0.027x) | 8.4e-05 (0.028x) | 3.2e-07 (0.012x) | 1.6e-05 (0.011x) | 4.4e-06 (0.024x) |
| x * sigmoid(1.702 x) | 0.00073 (2.1x) | 0.0013 (3.2x) | 0.026 (8.6x) | 6.3e-05 (2.4x) | 0.014 (9.5x) | 0.0012 (6.2x) |
| piecewise linear, 8 segments | 0.011 (32x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.0026 (7.7x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.00062 (1.8x) | 0.00049 (1.2x) | 0.025 (8.4x) | 8.3e-05 (3.1x) | 0.013 (8.3x) | 0.00088 (4.7x) |
| piecewise linear, 64 segments | 0.00017 (0.51x) | 0.00013 (0.32x) | 0.0096 (3.2x) | 2.8e-05 (1x) | 0.0012 (0.76x) | 0.00028 (1.5x) |
| 8-bit linear, per output channel | 0.0007 (2x) | 0.0003 (0.74x) | 0.004 (1.3x) | 6.5e-05 (2.5x) | 0.0015 (0.96x) | 0.00073 (3.9x) |
| 8-bit linear, per output channel (by node type) | 0.00069 (2x) | 0.00029 (0.71x) | 0.0042 (1.4x) | 6.5e-05 (2.4x) | 0.0014 (0.93x) | 0.00071 (3.8x) |
| 8-bit linear, per tensor | 0.0031 (9x) | 0.017 (42x) | 0.15 (50x) | 0.00049 (18x) | 0.078 (51x) | 0.0052 (28x) |
| 8-bit lookup table (256 values per tensor) | 0.011 (32x) | 0.0023 (5.6x) | 0.11 (38x) | 0.00047 (18x) | 0.069 (46x) | 0.0054 (29x) |

**accel (m/s^2): new model, worst over warm steps; cell = value (multiple of the +-1 grey level noise worst of the same clip and model, same steps)**

| variant | original | tesla | gm | toyota3 | ram | hyundai2 |
|---|---|---|---|---|---|---|
| float16 model (original ONNX) | 0.00051 (0.0061x) | 0.00046 (0.012x) | 0.0006 (0.02x) | 0.00012 (0.025x) | 0.0008 (0.019x) | 0.00031 (0.019x) |
| tanh form, all nodes | 0.0034 (0.041x) | 0.0019 (0.05x) | 0.0062 (0.21x) | 0.0013 (0.26x) | 0.0065 (0.16x) | 0.0032 (0.2x) |
| exact erf form | 0.00086 (0.01x) | 0.00065 (0.017x) | 0.001 (0.035x) | 0.0002 (0.042x) | 0.00091 (0.022x) | 0.00036 (0.023x) |
| x * sigmoid(1.702 x) | 0.49 (5.9x) | 0.09 (2.4x) | 0.44 (15x) | 0.079 (16x) | 0.38 (9.1x) | 0.13 (8.5x) |
| piecewise linear, 8 segments | 1.3 (16x) | - | - | - | - | - |
| piecewise linear, 16 segments | 0.83 (10x) | - | - | - | - | - |
| piecewise linear, 32 segments | 0.17 (2x) | 0.062 (1.6x) | 0.22 (7.7x) | 0.025 (5.3x) | 0.23 (5.6x) | 0.13 (7.9x) |
| piecewise linear, 64 segments | 0.036 (0.43x) | 0.027 (0.7x) | 0.06 (2.1x) | 0.013 (2.8x) | 0.074 (1.8x) | 0.042 (2.7x) |
| 8-bit linear, per output channel | 0.42 (5x) | 0.15 (4x) | 0.086 (2.9x) | 0.022 (4.6x) | 0.16 (3.9x) | 0.084 (5.3x) |
| 8-bit linear, per output channel (by node type) | 0.41 (4.9x) | 0.15 (3.9x) | 0.075 (2.6x) | 0.025 (5.1x) | 0.16 (3.9x) | 0.084 (5.3x) |
| 8-bit linear, per tensor | 1.1 (13x) | 1.6 (43x) | 1.3 (45x) | 0.13 (26x) | 1.9 (45x) | 1 (64x) |
| 8-bit lookup table (256 values per tensor) | 1 (12x) | 0.87 (23x) | 1.2 (42x) | 0.1 (21x) | 1.7 (40x) | 0.44 (28x) |

## Result 4: turn steps (gm and ram)
Turn steps = warm steps with |reference curvature| > 0.01 1/m of that model: gm 239 (new) / 205 (old), ram 117 / 114 (original also has 73 / 77; it is in the noise-floor tables above). "Other steps" = the remaining warm steps. The floor in the brackets is the floor on the same steps (turn steps or other steps) of the same clip and model; turn-step floors are in the noise-floor tables above.

#### new model, turn steps


**curvature (1/m): new model, mean over turn steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 1.1e-05 (0.028x) | 7.8e-06 (0.021x) |
| tanh form, all nodes | 7.3e-05 (0.19x) | 4.1e-05 (0.11x) |
| exact erf form | 1.9e-05 (0.049x) | 7e-06 (0.019x) |
| x * sigmoid(1.702 x) | 0.0045 (12x) | 0.0027 (7.4x) |
| piecewise linear, 32 segments | 0.0034 (8.9x) | 0.0018 (4.8x) |
| piecewise linear, 64 segments | 0.0012 (3.1x) | 0.00035 (0.96x) |
| 8-bit linear, per output channel | 0.00079 (2x) | 0.00031 (0.86x) |
| 8-bit linear, per output channel (by node type) | 0.00082 (2.1x) | 0.0003 (0.83x) |
| 8-bit linear, per tensor | 0.037 (94x) | 0.023 (63x) |
| 8-bit lookup table (256 values per tensor) | 0.035 (89x) | 0.024 (66x) |

**accel (m/s^2): new model, mean over turn steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 0.00015 (0.019x) | 0.00016 (0.0096x) |
| tanh form, all nodes | 0.0014 (0.18x) | 0.002 (0.12x) |
| exact erf form | 0.00039 (0.05x) | 0.00033 (0.019x) |
| x * sigmoid(1.702 x) | 0.13 (17x) | 0.22 (13x) |
| piecewise linear, 32 segments | 0.076 (9.7x) | 0.14 (8.2x) |
| piecewise linear, 64 segments | 0.02 (2.6x) | 0.03 (1.8x) |
| 8-bit linear, per output channel | 0.023 (2.9x) | 0.024 (1.4x) |
| 8-bit linear, per output channel (by node type) | 0.021 (2.7x) | 0.022 (1.3x) |
| 8-bit linear, per tensor | 0.25 (32x) | 0.82 (49x) |
| 8-bit lookup table (256 values per tensor) | 0.31 (39x) | 0.38 (22x) |

**curvature, plan formula (1/m): new model, mean over turn steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 1.4e-05 (0.053x) | 1.4e-05 (0.036x) |
| tanh form, all nodes | 4.6e-05 (0.17x) | 2.1e-05 (0.053x) |
| exact erf form | 7.5e-06 (0.028x) | 7.4e-06 (0.019x) |
| x * sigmoid(1.702 x) | 0.0065 (24x) | 0.0047 (12x) |
| piecewise linear, 32 segments | 0.0036 (13x) | 0.0023 (6x) |
| piecewise linear, 64 segments | 0.0007 (2.6x) | 0.00034 (0.87x) |
| 8-bit linear, per output channel | 0.00088 (3.3x) | 0.00064 (1.6x) |
| 8-bit linear, per output channel (by node type) | 0.00083 (3.1x) | 0.00063 (1.6x) |
| 8-bit linear, per tensor | 0.03 (1.1e+02x) | 0.015 (39x) |
| 8-bit lookup table (256 values per tensor) | 0.023 (85x) | 0.013 (34x) |

**accel, plan formula (m/s^2): new model, mean over turn steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 0.0015 (0.13x) | 0.0021 (0.099x) |
| tanh form, all nodes | 0.0015 (0.13x) | 0.0028 (0.13x) |
| exact erf form | 0.00071 (0.062x) | 0.00057 (0.027x) |
| x * sigmoid(1.702 x) | 0.15 (13x) | 0.29 (14x) |
| piecewise linear, 32 segments | 0.091 (7.9x) | 0.19 (9x) |
| piecewise linear, 64 segments | 0.025 (2.2x) | 0.045 (2.1x) |
| 8-bit linear, per output channel | 0.19 (17x) | 0.28 (13x) |
| 8-bit linear, per output channel (by node type) | 0.19 (16x) | 0.27 (13x) |
| 8-bit linear, per tensor | 1.2 (1e+02x) | 0.83 (39x) |
| 8-bit lookup table (256 values per tensor) | 0.42 (37x) | 0.3 (14x) |

#### new model, other warm steps


**curvature (1/m): new model, mean over other steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 1.6e-06 (0.018x) | 4.1e-07 (0.017x) |
| tanh form, all nodes | 9.1e-06 (0.1x) | 2.8e-06 (0.12x) |
| exact erf form | 4.8e-06 (0.052x) | 6.3e-07 (0.026x) |
| x * sigmoid(1.702 x) | 0.00041 (4.5x) | 6.2e-05 (2.6x) |
| piecewise linear, 32 segments | 0.00053 (5.8x) | 5.2e-05 (2.2x) |
| piecewise linear, 64 segments | 0.00017 (1.9x) | 2.3e-05 (0.95x) |
| 8-bit linear, per output channel | 0.00024 (2.6x) | 5.1e-05 (2.1x) |
| 8-bit linear, per output channel (by node type) | 0.00026 (2.9x) | 5e-05 (2.1x) |
| 8-bit linear, per tensor | 0.0025 (28x) | 0.00042 (18x) |
| 8-bit lookup table (256 values per tensor) | 0.0032 (35x) | 0.00045 (19x) |

**accel (m/s^2): new model, mean over other steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 8.2e-05 (0.014x) | 0.00014 (0.016x) |
| tanh form, all nodes | 0.00083 (0.15x) | 0.0019 (0.22x) |
| exact erf form | 0.0004 (0.071x) | 0.00035 (0.04x) |
| x * sigmoid(1.702 x) | 0.045 (8x) | 0.038 (4.4x) |
| piecewise linear, 32 segments | 0.033 (5.9x) | 0.024 (2.8x) |
| piecewise linear, 64 segments | 0.012 (2x) | 0.016 (1.8x) |
| 8-bit linear, per output channel | 0.023 (4x) | 0.049 (5.6x) |
| 8-bit linear, per output channel (by node type) | 0.02 (3.5x) | 0.047 (5.5x) |
| 8-bit linear, per tensor | 0.47 (84x) | 0.94 (1.1e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.43 (77x) | 0.46 (53x) |

**curvature, plan formula (1/m): new model, mean over other steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 1.8e-06 (0.035x) | 7.5e-07 (0.045x) |
| tanh form, all nodes | 4.1e-06 (0.081x) | 2e-06 (0.12x) |
| exact erf form | 1.7e-06 (0.033x) | 4.9e-07 (0.03x) |
| x * sigmoid(1.702 x) | 0.0002 (3.9x) | 6.3e-05 (3.8x) |
| piecewise linear, 32 segments | 0.00015 (3x) | 4.8e-05 (2.9x) |
| piecewise linear, 64 segments | 5.3e-05 (1x) | 1.7e-05 (1x) |
| 8-bit linear, per output channel | 0.00048 (9.4x) | 0.00013 (8x) |
| 8-bit linear, per output channel (by node type) | 0.00046 (9.1x) | 0.00013 (7.9x) |
| 8-bit linear, per tensor | 0.0026 (51x) | 0.00096 (58x) |
| 8-bit lookup table (256 values per tensor) | 0.0011 (22x) | 0.00028 (17x) |

**accel, plan formula (m/s^2): new model, mean over other steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 0.002 (0.35x) | 0.0049 (0.21x) |
| tanh form, all nodes | 0.00099 (0.17x) | 0.0037 (0.16x) |
| exact erf form | 0.00085 (0.15x) | 0.00069 (0.03x) |
| x * sigmoid(1.702 x) | 0.079 (14x) | 0.058 (2.6x) |
| piecewise linear, 32 segments | 0.036 (6.2x) | 0.04 (1.7x) |
| piecewise linear, 64 segments | 0.015 (2.5x) | 0.029 (1.3x) |
| 8-bit linear, per output channel | 0.2 (34x) | 0.2 (8.7x) |
| 8-bit linear, per output channel (by node type) | 0.19 (33x) | 0.2 (8.7x) |
| 8-bit linear, per tensor | 1.3 (2.2e+02x) | 0.8 (35x) |
| 8-bit lookup table (256 values per tensor) | 0.33 (57x) | 0.29 (13x) |

#### old model, turn steps


**curvature (1/m): old model, mean over turn steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 1.7e-05 (0.055x) | 1.6e-05 (0.068x) |
| exact erf form | 4.4e-05 (0.15x) | 3.7e-05 (0.16x) |
| x * sigmoid(1.702 x) | 0.0058 (19x) | 0.0045 (19x) |
| piecewise linear, 32 segments | 0.0035 (12x) | 0.003 (12x) |
| piecewise linear, 64 segments | 0.00072 (2.4x) | 0.00078 (3.3x) |
| 8-bit linear, per output channel | 0.00093 (3.1x) | 0.001 (4.3x) |
| 8-bit linear, per output channel (by node type) | 0.00091 (3x) | 0.001 (4.2x) |
| 8-bit linear, per tensor | 0.051 (1.7e+02x) | 0.039 (1.6e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.045 (1.5e+02x) | 0.03 (1.3e+02x) |

**accel (m/s^2): old model, mean over turn steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 0.0016 (0.15x) | 0.0024 (0.14x) |
| exact erf form | 0.0028 (0.27x) | 0.002 (0.12x) |
| x * sigmoid(1.702 x) | 0.15 (15x) | 0.19 (11x) |
| piecewise linear, 32 segments | 0.15 (15x) | 0.13 (7.7x) |
| piecewise linear, 64 segments | 0.032 (3x) | 0.023 (1.4x) |
| 8-bit linear, per output channel | 0.25 (24x) | 0.16 (9.8x) |
| 8-bit linear, per output channel (by node type) | 0.25 (24x) | 0.16 (9.6x) |
| 8-bit linear, per tensor | 2.8 (2.7e+02x) | 3.7 (2.2e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.74 (71x) | 0.84 (50x) |

#### old model, other warm steps


**curvature (1/m): old model, mean over other steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 2.1e-06 (0.018x) | 5.2e-07 (0.033x) |
| exact erf form | 1.3e-05 (0.12x) | 2e-06 (0.13x) |
| x * sigmoid(1.702 x) | 0.00075 (6.7x) | 0.00011 (7.1x) |
| piecewise linear, 32 segments | 0.00061 (5.5x) | 0.00013 (7.9x) |
| piecewise linear, 64 segments | 0.00021 (1.9x) | 3.4e-05 (2.1x) |
| 8-bit linear, per output channel | 0.0003 (2.6x) | 7.6e-05 (4.8x) |
| 8-bit linear, per output channel (by node type) | 0.0003 (2.7x) | 7.4e-05 (4.7x) |
| 8-bit linear, per tensor | 0.0034 (30x) | 0.0013 (81x) |
| 8-bit lookup table (256 values per tensor) | 0.0017 (15x) | 0.00031 (20x) |

**accel (m/s^2): old model, mean over other steps; cell = value (multiple of the +-1 grey level noise mean of the same clip and model, same steps)**

| variant | gm | ram |
|---|---|---|
| float16 model (original ONNX) | 0.002 (0.31x) | 0.0046 (0.31x) |
| exact erf form | 0.0012 (0.18x) | 0.0028 (0.19x) |
| x * sigmoid(1.702 x) | 0.092 (14x) | 0.16 (11x) |
| piecewise linear, 32 segments | 0.094 (15x) | 0.081 (5.4x) |
| piecewise linear, 64 segments | 0.03 (4.6x) | 0.021 (1.4x) |
| 8-bit linear, per output channel | 0.22 (34x) | 0.21 (14x) |
| 8-bit linear, per output channel (by node type) | 0.22 (34x) | 0.21 (14x) |
| 8-bit linear, per tensor | 2.5 (3.8e+02x) | 3.1 (2.1e+02x) |
| 8-bit lookup table (256 values per tensor) | 0.45 (69x) | 0.44 (29x) |

Observations: on turn steps the curvature multiples of the floor for the new model by the `action` branch are: sigmoid 12 x (gm), 7.4 x (ram); PWL-64 3.1 x, 0.96 x; 8-bit per channel 2.0 x, 0.86 x; per tensor 94 x, 63 x; lookup table 89 x, 66 x. Old model: sigmoid 19 x, 19 x; PWL-64 2.4 x, 3.3 x; 8-bit per channel 3.1 x, 4.3 x; per tensor 170 x, 160 x; lookup table 150 x, 130 x. Through the plan formula the new model gives sigmoid 24 x and 12 x; PWL-64 2.6 x and 0.87 x; 8-bit per channel 3.3 x and 1.6 x. In absolute terms the turn-step curvature change of the new model with 8-bit per channel is 7.9e-4 (gm) and 3.1e-4 (ram) 1/m; at the mean turn-step speeds of 5.7 m/s (gm) and 8.2 m/s (ram) that is about 0.026 and 0.022 m/s^2 of lateral acceleration (mean v^2 x mean change). Sigmoid GELU: 4.5e-3 and 2.7e-3 1/m, about 0.15 and 0.19 m/s^2.

## Result 5: action-derived against plan-derived outputs of the new model
Same outputs of the new model, run through both formulas. Warm steps; "turn" and "other" as above. Both branches are smoothed with the same 0.3 s acceleration filter, each with its own state. The action branch is what modeld 1.0 uses.

| clip | steps | n | curvature: mean abs diff / worst (1/m) | corr | mean abs value action / plan (1/m) | accel: mean abs diff / worst (m/s^2) | corr | mean signed action - plan (m/s^2) | mean abs value action / plan |
|---|---|---|---|---|---|---|---|---|---|
| original | warm | 500 | 0.00061 / 0.0035 | 0.988 | 0.0033 / 0.0031 | 0.147 / 0.516 | 0.847 | -0.071 | 0.28 / 0.31 |
| original | turn | 73 | 0.0014 / 0.0035 | 0.657 | 0.012 / 0.011 | 0.347 / 0.516 | 0.948 | -0.347 | 0.09 / 0.37 |
| original | other | 427 | 0.00047 / 0.0028 | 0.979 | 0.0018 / 0.0017 | 0.112 / 0.456 | 0.869 | -0.024 | 0.32 / 0.30 |
| tesla | warm | 500 | 0.00054 / 0.0032 | 0.741 | 0.00089 / 0.00072 | 0.143 / 0.293 | 0.973 | -0.089 | 0.89 / 0.83 |
| tesla | other | 500 | 0.00054 / 0.0032 | 0.741 | 0.00089 / 0.00072 | 0.143 / 0.293 | 0.973 | -0.089 | 0.89 / 0.83 |
| gm | warm | 500 | 0.0067 / 0.03 | 0.972 | 0.025 / 0.023 | 0.241 / 0.702 | 0.977 | -0.241 | 0.57 / 0.61 |
| gm | turn | 239 | 0.011 / 0.03 | 0.974 | 0.05 / 0.046 | 0.243 / 0.702 | 0.974 | -0.243 | 0.57 / 0.67 |
| gm | other | 261 | 0.0024 / 0.019 | 0.395 | 0.0029 / 0.0017 | 0.240 / 0.660 | 0.982 | -0.239 | 0.56 / 0.56 |
| toyota3 | warm | 500 | 4.4e-05 / 0.00019 | 0.992 | 0.00033 / 0.00032 | 0.078 / 0.238 | 0.331 | -0.076 | 0.05 / 0.13 |
| toyota3 | other | 500 | 4.4e-05 / 0.00019 | 0.992 | 0.00033 / 0.00032 | 0.078 / 0.238 | 0.331 | -0.076 | 0.05 / 0.13 |
| ram | warm | 500 | 0.002 / 0.028 | 0.977 | 0.01 / 0.011 | 0.255 / 0.622 | 0.989 | -0.123 | 1.14 / 1.26 |
| ram | turn | 117 | 0.0066 / 0.028 | 0.940 | 0.039 / 0.043 | 0.337 / 0.622 | 0.996 | -0.281 | 1.24 / 1.34 |
| ram | other | 383 | 0.00058 / 0.0039 | 0.933 | 0.0013 / 0.0011 | 0.230 / 0.543 | 0.991 | -0.075 | 1.12 / 1.24 |
| hyundai2 | warm | 500 | 0.0012 / 0.0078 | 0.554 | 0.0015 / 0.0011 | 0.104 / 0.311 | 0.967 | -0.057 | 0.32 / 0.30 |
| hyundai2 | other | 500 | 0.0012 / 0.0078 | 0.554 | 0.0015 / 0.0011 | 0.104 / 0.311 | 0.967 | -0.057 | 0.32 / 0.30 |

- Curvature: the two agree with mean abs difference 0.0006 (original), 0.00054 (tesla), 0.0067 (gm), 4.4e-5 (toyota3), 0.002 (ram), 0.0012 (hyundai2) 1/m, which is 18 (original), 27 (gm), 20 (ram) and 13 (toyota3) percent of the mean |curvature| of the action branch, and 61 (tesla) and 80 (hyundai2) percent on the two nearly straight clips (mean |curvature| 0.0009 and 0.0015). Correlation 0.55 (hyundai2) to 0.99. In units of the new model's +-1 grey level floor for curvature, the difference is 13 x (original), 11 x (tesla), 29 x (gm), 10 x (toyota3), 19 x (ram), 57 x (hyundai2).
- Acceleration: mean abs difference 0.078 to 0.26 m/s^2; correlation 0.85 to 0.99, except toyota3 0.33 where both are close to 0 (mean abs 0.05 action, 0.13 plan formula). The action-derived acceleration is lower on average than the plan-derived one on all six clips: mean signed difference -0.057 to -0.24 m/s^2 (gm -0.24, ram -0.12, original -0.07, tesla -0.09). On gm the offset is the same on turn and other steps (-0.24) while the correlation is 0.98. In units of the new model's acceleration floor (0.0014 to 0.013 m/s^2 across clips), the differences are 12 (original), 15 (tesla), 36 (gm), 55 (toyota3), 24 (ram) and 22 (hyundai2) x.
- On turn steps of original, action and plan acceleration differ most in size: mean abs value 0.09 (action) against 0.37 (plan formula) m/s^2, mean signed -0.35.
- Against the device on original and tesla the two branches are close to each other (table in Result 1): curvature mean abs difference to device 0.00042 vs 0.00050 (original), 0.00046 vs 0.00033 (tesla).
- I have no rule that says how closely two heads of the same network should agree, so these numbers are given without a threshold.

## Result 6: do the new model's outputs look like driving outputs?
Plots were made for original (device type mici), toyota3 (tizi), ram and gm (tici); I looked at all four (PNG in the scratch directory, not in the repo). The block means below carry the same information. Each row is a 100-step (5 s) mean; "device" = logged modelV2; n/a = not in the log.

```
### original: device mici/mici, device log has action: True; mean over 100-step blocks (5 s); vEgo | curvature 1/m: device, new action, new plan, old | accel m/s^2: device, new action, new plan, old | inner lane probs L/R: device, new, old | lead prob: device, new, old
 steps   0- 99: v  21.6 | curv -0.00099 -0.00076 -0.00098 -0.00085 | acc  -0.07  -0.05   0.34  -0.02 | lane L/R dev 0.85/0.95 new 0.78/0.93 old 0.58/0.90 | lead dev 1.00 new 0.97 old 0.96
 steps 100-199: v  21.0 | curv -0.00056 -0.00061 -0.00063 -0.00056 | acc  -0.28  -0.26  -0.20  -0.26 | lane L/R dev 0.84/0.96 new 0.91/0.98 old 0.88/0.96 | lead dev 1.00 new 1.00 old 1.00
 steps 200-299: v  18.5 | curv -0.00243 -0.00274 -0.00235 -0.00252 | acc  -0.14  -0.05  -0.13  -0.13 | lane L/R dev 0.88/0.94 new 0.91/0.96 old 0.85/0.95 | lead dev 1.00 new 1.00 old 1.00
 steps 300-399: v  16.0 | curv  0.00017 -0.00024  0.00004  0.00017 | acc  -0.41  -0.29  -0.33  -0.47 | lane L/R dev 0.98/0.97 new 0.96/0.98 old 0.95/0.98 | lead dev 1.00 new 1.00 old 1.00
 steps 400-499: v  12.5 | curv  0.00581  0.00538  0.00482  0.00547 | acc  -0.35  -0.24  -0.16  -0.16 | lane L/R dev 0.94/0.92 new 0.92/0.97 old 0.91/0.93 | lead dev 0.98 new 0.99 old 0.94
 steps 500-599: v  13.9 | curv  0.00751  0.00686  0.00708  0.00739 | acc  -0.25  -0.45  -0.10  -0.43 | lane L/R dev 0.59/0.85 new 0.63/0.94 old 0.67/0.89 | lead dev 0.64 new 0.71 old 0.54
### toyota3: device tizi/tizi, device log has action: True; mean over 100-step blocks (5 s); vEgo | curvature 1/m: device, new action, new plan, old | accel m/s^2: device, new action, new plan, old | inner lane probs L/R: device, new, old | lead prob: device, new, old
 steps   0- 99: v  30.3 | curv -0.00100 -0.00099 -0.00096 -0.00097 | acc   0.00   0.07   0.41   0.16 | lane L/R dev 0.99/0.98 new 0.94/0.93 old 0.94/0.93 | lead dev 0.04 new 0.03 old 0.03
 steps 100-199: v  30.5 | curv -0.00110 -0.00108 -0.00110 -0.00108 | acc   0.00   0.07   0.16   0.10 | lane L/R dev 0.99/0.98 new 0.99/0.98 old 0.99/0.98 | lead dev 0.04 new 0.01 old 0.02
 steps 200-299: v  30.4 | curv -0.00032 -0.00036 -0.00031 -0.00029 | acc   0.00   0.09   0.16   0.14 | lane L/R dev 0.97/0.80 new 0.99/0.74 old 0.97/0.82 | lead dev 0.01 new 0.01 old 0.01
 steps 300-399: v  30.3 | curv  0.00000 -0.00002 -0.00001  0.00002 | acc   0.00   0.05   0.11   0.09 | lane L/R dev 0.98/0.77 new 0.99/0.84 old 0.98/0.84 | lead dev 0.00 new 0.00 old 0.00
 steps 400-499: v  30.3 | curv  0.00001 -0.00001 -0.00001  0.00001 | acc   0.00   0.04   0.12   0.12 | lane L/R dev 0.99/0.99 new 0.99/0.99 old 0.98/0.99 | lead dev 0.02 new 0.00 old 0.01
 steps 500-599: v  30.3 | curv -0.00001 -0.00006 -0.00003 -0.00003 | acc   0.00   0.02   0.10   0.12 | lane L/R dev 0.97/0.97 new 0.98/0.98 old 0.96/0.96 | lead dev 0.06 new 0.01 old 0.02
### ram: device unknown/tici, device log has action: False; mean over 100-step blocks (5 s); vEgo | curvature 1/m: device, new action, new plan, old | accel m/s^2: device, new action, new plan, old | inner lane probs L/R: device, new, old | lead prob: device, new, old
 steps   0- 99: v  24.2 | curv    n/a    0.00018  0.00025  0.00020 | acc  n/a    -0.16  -0.01  -0.13 | lane L/R dev 0.51/0.92 new 0.52/0.96 old 0.52/0.91 | lead dev 0.97 new 0.96 old 0.95
 steps 100-199: v  22.7 | curv    n/a   -0.00067 -0.00101 -0.00052 | acc  n/a    -0.57  -0.69  -0.81 | lane L/R dev 0.85/0.92 new 0.67/0.90 old 0.79/0.85 | lead dev 0.70 new 0.69 old 0.63
 steps 200-299: v  21.0 | curv    n/a    0.00053  0.00037  0.00042 | acc  n/a    -0.88  -0.68  -0.89 | lane L/R dev 0.98/0.97 new 0.97/0.98 old 0.98/0.98 | lead dev 0.04 new 0.06 old 0.07
 steps 300-399: v  14.4 | curv    n/a    0.00713  0.00564  0.00527 | acc  n/a    -2.00  -2.19  -2.05 | lane L/R dev 0.60/0.65 new 0.62/0.62 old 0.60/0.60 | lead dev 0.11 new 0.03 old 0.11
 steps 400-499: v   7.4 | curv    n/a    0.04154  0.04674  0.05213 | acc  n/a     0.23   0.62   0.49 | lane L/R dev 0.13/0.08 new 0.22/0.10 old 0.13/0.09 | lead dev 0.12 new 0.06 old 0.12
 steps 500-599: v  15.2 | curv    n/a    0.00101  0.00056  0.00084 | acc  n/a     1.29   1.63   1.09 | lane L/R dev 0.93/0.87 new 0.93/0.87 old 0.80/0.86 | lead dev 0.54 new 0.47 old 0.71
### gm: device unknown/tici, device log has action: False; mean over 100-step blocks (5 s); vEgo | curvature 1/m: device, new action, new plan, old | accel m/s^2: device, new action, new plan, old | inner lane probs L/R: device, new, old | lead prob: device, new, old
 steps   0- 99: v   4.6 | curv    n/a   -0.01038 -0.00807 -0.00507 | acc  n/a     0.05   0.12   0.10 | lane L/R dev 0.74/0.08 new 0.58/0.03 old 0.49/0.12 | lead dev 0.09 new 0.05 old 0.16
 steps 100-199: v   8.9 | curv    n/a    0.00040  0.00038  0.00020 | acc  n/a     0.46   0.78   0.37 | lane L/R dev 0.68/0.15 new 0.50/0.02 old 0.43/0.14 | lead dev 0.01 new 0.02 old 0.01
 steps 200-299: v   7.8 | curv    n/a    0.00414  0.00316  0.00289 | acc  n/a    -1.10  -0.83  -1.01 | lane L/R dev 0.33/0.02 new 0.35/0.02 old 0.37/0.06 | lead dev 0.05 new 0.05 old 0.10
 steps 300-399: v   5.2 | curv    n/a   -0.06131 -0.06069 -0.06266 | acc  n/a     0.24   0.48   0.50 | lane L/R dev 0.02/0.02 new 0.01/0.01 old 0.01/0.02 | lead dev 0.02 new 0.05 old 0.08
 steps 400-499: v   5.9 | curv    n/a    0.05084  0.04544  0.04951 | acc  n/a     0.31   0.58   0.65 | lane L/R dev 0.09/0.01 new 0.10/0.02 old 0.07/0.02 | lead dev 0.03 new 0.03 old 0.07
 steps 500-599: v   6.2 | curv    n/a    0.00196  0.00196  0.00226 | acc  n/a     0.00   0.11  -0.20 | lane L/R dev 0.61/0.02 new 0.61/0.01 old 0.50/0.06 | lead dev 0.03 new 0.03 old 0.11
```

What I see: the new model's plan speed at t=0 follows vEgo (warm steps, mean abs difference 0.22 to 0.61 m/s over the six clips, correlation 0.977 to 1.000 on the five clips with changing speed; toyota3 has constant speed, correlation 0.37 is meaningless there; per clip in `yardstick.json`, key `plan_v_minus_vego`), curvature tracks the device's logged curvature on original and toyota3 (correlations 0.997 and 0.994) and the turn shapes of gm (curvature -0.061 then +0.051 1/m) and ram (+0.042 1/m at 7 m/s) are the same as the old model's. Lane-line and lead probabilities move with the device's on all four clips and fall and rise at the same times (original: inner lines drop after 27 s with the lead; ram: lines vanish in the turn at 19 to 24 s; toyota3: the right inner line dips at 12 to 18 s in the device log and in both models). Differences I can see by eye: in the first 0.3 to 2 s (cold state) all plots show a transient (new model plan speed at step 0: about 18 m/s on gm where vEgo is 7, about 14 on toyota3 where vEgo is 30; the old model has similar transients), which the warm steps exclude; the plan-formula acceleration of the new model on toyota3 has a transient of about 1 m/s^2 in the first 3 s. The logged device acceleration of toyota3 is 0.

## Not checked, limits, numbers I would not rely on
- Everything is open loop on 30 s of each of six clips (the first half of 60 s segments), one noise draw per perturbation. The noise floor itself is a random quantity; see the seed check above.
- The yardstick compares the new model with a device that ran another model; it cannot separate model change from error. Tesla is the one clip where the old model is much closer to the device; I did not find out why.
- Multiples of the floor are inflated where the floor is tiny: toyota3 (constant speed, straight road; curvature floor 4.2e-6 1/m, acceleration floor 0.0014 m/s^2) and hyundai2 give the largest ratios for curvature and acceleration. Read the absolute columns next to the ratios.
- Turn-step statistics rest on 239 (gm) and 117 (ram) steps from two clips, and consecutive steps are strongly correlated; they are not 239 or 117 independent samples.
- 8 and 16 segment piecewise-linear GELU exist for the original clip only (not run on the others, not run on the old model). 6-bit and 4-bit lookup tables were not run in this section (they exist in the standalone synthetic runs).
- The new float16 row is the onnxruntime float16 model on this machine. An earlier note in this file reports that float16 CPU results were not reproducible between environments; I did not repeat that check.
- All quantisation and GELU rows are weight-only or node-level emulations in float32 as before (no activation quantisation, no Core ML or ANE kernels, no fine-tuning); nothing here is a measurement on an iPhone.
- `action[2]` and `action[3]` are not used by `modeld` and not examined.
- The device-type check: the clips come from mici (original, tesla), tici (gm, ram, hyundai2; from `initData`) and tizi (toyota3). None is an iPhone camera.
- The synthetic reference `reference/driving_reference_fp32.npz` is a new-model reference since the migration commit; the old-model synthetic numbers use the copy from before it (sha256 `8e52ae2c...`).

## Files (this section)
- `rf_common.py`: model path from `RF_MODEL` / `RF_MODEL_FP16`, file suffix `RF_TAG`; `load_layout` (slices from the ONNX metadata with a restricted unpickler, state shapes, output length), `run_model`, `driving_quantities(outputs, v_ego, layout)` (action branch when the model has `action`, plan branch otherwise, plus `curv_plan` / `acc_plan` for models with `action`), `load_ref` (a tagged reference may hold outputs only).
- `build_reference.py`: `RF_MODEL`, `RF_TAG`, `RF_FRAMES_FROM` (reuse the frames of another reference and only run the model), `RF_NO_SAVE`, `RF_SYNTH_REF`; writes `yardstick[_tag].json`. `run_clip.sh`: `RF_ALSO_MODEL` / `RF_ALSO_TAG` builds a second model's reference from the same frames.
- `sensitivity.py`: model from the environment, writes `sens_{f16,gelu,quant}[_tag].json` with slices warm / all / turn / other; `RF_SKIP`. `report_1_0.py`: the tables of this section from the json files.
- `../gelu_sensitivity/gelu_variants.py`: reads each node's `approximate` attribute, new "tanh form, all nodes" variant, piecewise-linear base = the node's own form, state shapes from the model, `ORT_THREADS`. `../weight_compression/quantize_study.py`: state shapes from the model, new "per output channel (by node type)" variant, `ORT_THREADS`.
- `../phone_errors/noise_floor_check.py`: model from the environment, per-clip `floor[_tag].json` (warm / turn / other), `RF_NOISE_SEED`.
- How the old model was run: `RF_MODEL=<old float32> RF_MODEL_FP16=<old float16> RF_TAG=old`. The float32 copy of the old model: `scripts/make_fp32.py` on the v0.11.2 file.
