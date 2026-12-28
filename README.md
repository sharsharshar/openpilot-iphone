# openpilot on an iPhone (prototype)

A small iOS app that runs comma.ai's openpilot driving model (converted to Core ML) on an iPhone.
It feeds camera frames through a C port of the preprocessing (`core/opcore.c`), runs the model
with its recurrent state carried from step to step, parses the 2580 outputs, and draws a top-down
view of the predicted path, lane lines and road edges, with timing numbers.

The model is the openpilot 1.0 small driving model ("Scarab"). The port was migrated to it from the v0.11.2 small model on
2026-12-16.

## The model

`models/driving_supercombo.onnx`: openpilot commit `64dce15d2592b306701995c1ab32ed09e2802be0` (2026-12-14, "Scarab Model
(model rename) (#39636)"), sha256 `586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c`, 69,699,274 bytes. Its
graph, weights, inputs, outputs and metadata are identical to the file tag `v1.0` ships (`c162fdc`, LFS oid `962396e7...`,
69,699,272 bytes; the two files differ only in serialisation). 440 nodes, float16 weights. Inputs: `new_img` u8 [2,6,128,256],
`desire` [8], `traffic_convention` [1,2], `action_t` [1,2], `state_img_q` u8 [2,5,6,128,256], `state_desire_q` [132,1,8],
`state_feat_q` [128,1,512]. Output `outputs` [1,2580] plus the three `next_state_*`. The output layout (ONNX metadata
`output_slices`; `core/opcore.c` names the offsets it reads): lane_lines 0:528, lane_lines_prob 528:536, road_edges 536:800,
meta 800:855, desire_pred 855:887, pose 887:899, wide_from_device_euler 899:905, road_transform 905:917, plan 917:1907,
lead 1907:2051, lead_prob 2051:2054, desire_state 2054:2062, **action 2062:2066**, hidden_state 2066:2578, pad 2578:2580.

The previous model (openpilot `64f9b47`, shipped in v0.11.2, sha256 `65a08adc31d5c456219687d99b7bf5e44d61dae2d49ea67850e76105c7248cce`,
output length 2576, queues 100 / 96) is in this repository's git history at commit 771449a and earlier.

Driving outputs: this model has an `action` output, so openpilot 1.0's `modeld.get_action_from_model` takes its `action` branch.
`core/opcore.c` does the same: acceleration is `action[1]`, curvature is `action[0] / max(2.5, v_ego)^2`, `should_stop` is
`v_ego < 0.3 and accel < 0.1` on the unsmoothed acceleration, acceleration is smoothed with a 0.3 s filter, curvature is not smoothed
above 0.3 m/s and held below it. The plan is still parsed (for the plot); it no longer feeds curvature or acceleration, and the action
times (`action_t`) are only a model input now. The upstream sources the tests compare against are in `core/tests/oracle/upstream/`
(openpilot v1.0; `compile_warp.py` from tinygrad at the commit v1.0 pins).

## Layout

- `coreml/` Core ML package of the model, `reference/` reference outputs, `fixtures/` 40 recorded steps.
- `core/` C preprocessing and output parsing. `ios/` the SwiftUI app and `project.yml` (XcodeGen).
- `core/opcalib.c` openpilot's camera calibration in C. The app uses it, and can record a drive
  ([docs/DRIVE_RECORDING.md](docs/DRIVE_RECORDING.md)); `experiments/drive_check/` reads a recording and compares what the model
  wanted with what the driver did.
- `experiments/ane_direct/` runs the model on the Neural Engine through Apple's private classes, without Core ML. In the app:
  "Run ANE ladder" and the "ANE direct" backend.
- `control/` turns the model's curvature into VW MQB steering messages, `link/` is the protocol between phone and ESP32,
  `firmware/` the ESP32 side with openpilot's own safety limits and a simulator. No car or hardware has been involved.
- `docs/` car interface facts, demo safety and the phone session; `hardware/` requirements for the windscreen mount.
- `.github/workflows/ios.yml` builds the app in an iPhone simulator and runs a self-test
  (`-selftest` launch argument: replays the fixtures and compares against the expected outputs).

## Status

**With the openpilot 1.0 model (current).** Checked on Linux (onnxruntime 1.32, torch 2.15, coremltools 9.0, numpy 2.5):

- float16 versus float32 onnxruntime on the 40 reference steps: max abs difference 0.168, mean 0.0011 (previous model: 0.351 / 0.0032).
  On the real-frame fixture: 0.116 / 0.00094.
- The lean model (frame queue removed, see below) is bit-identical to the original float32 model over all 40 steps, including the first
  steps with a zero-filled history (max abs difference 0.0); the check fails as it should (41.9) if the wrong frame is selected.
- The torch module that coremltools converts, rebuilt from the ONNX graph by onnx2torch, matches onnxruntime float32 on the 40 steps:
  max abs difference 1.5e-4, mean 1.4e-6 (previous model: 5.4e-4 max).
- The Core ML package converts and saves (lean, float16 compute, inputs float32, outputs float16, `img_stack` [1,24,128,256]). Core ML cannot
  predict on Linux, so the package has **not been run**.
- `core/run_tests.sh` passes: the C output parser (including curvature and acceleration from the `action` slice) matches the Python oracle built
  on the v1.0 upstream sources to 1.5e-7 relative; mutation checks (a changed offset or constant in `opcore.c`) fail the comparison.

**With the openpilot 1.0 model, on GitHub's hosted Macs** (run of 2026-12-16; the self-test's pass limits are unchanged: mean abs
difference < 0.05 and max < 3.0 against the float32 fixtures):

| Core ML build | synthetic frames: worst / mean | real frames: worst / mean | self-test |
|---|---|---|---|
| macOS 15 (Python and native) | 0.98 / 0.0086 | 0.79 / 0.010 | pass |
| iOS 18.6 simulator | 0.98 / 0.0086 | 0.72 / 0.0098 | pass |
| iOS 26.2 simulator | 3.39 / 0.021 | 3.95 / 0.026 | **fail** (max above 3.0) |

- The app builds and runs with the new constants. Worst change in the driving outputs, any build, either fixture set: curvature 0.00004 1/m,
  acceleration 0.006 m/s^2, plan distance at 10 s 0.85 m, lane-line probability 0.037.
- **Known open issue, iOS 26.2 simulator:** as with the previous model, this build gives systematically different numbers. With this model the
  worst outputs are always the predicted lead distance at 10 s (indices 1927, 1951, 1975: about 204 m against a reference of about 200 m), on
  the real frames too. The cause is not known. The CI job for iOS 26 reports this without failing the workflow.
- Core ML's float16 is about eight times further from the float32 reference than onnxruntime's float16 on the same frames (0.0086 against 0.0011).

Everything below this line in this section was measured with the previous model.

Previous model (v0.11.2), verified on GitHub's hosted Macs (see the Actions tab):

- The Core ML package matches the reference outputs on macOS 15 (40 steps, worst difference 2.39, mean 0.017).
- The app builds with Xcode 16.4 and runs in an iPhone simulator. On iOS 18.6 the self-test passes and the
  live path (model with state, C output parsing, plot) produces the expected curvature and acceleration.
- **Known open issue:** on the iOS 26.2 simulator the same model gives systematically different numbers
  (worst difference 5.9, mean 0.057, far end of the plan consistently low) and the self-test fails. The cause
  is not known. The CI job for iOS 26 reports this without failing the workflow.
- **Real road frames:** the self-test also runs 40 frames of real driving video (`REALTEST` lines). On these the
  three Core ML builds agree with each other: average output difference from the float32 reference is 0.011
  (macOS 15), 0.011 (iOS 18.6 simulator) and 0.013 (iOS 26.2 simulator), and all three pass. So the iOS 26 offset
  is mostly specific to the synthetic frames. Worst change in the driving outputs on real frames, any build:
  curvature 0.0001 1/m, acceleration 0.04 m/s^2, plan distance at 10 s 1.4 m. Core ML's float16 is still about
  ten times further from the reference than onnxruntime's float16 on the same frames (0.001).

Not verified anywhere yet, with either model: a real iPhone, the camera path (frame rate, intrinsics, orientation), the warp on
real camera frames, and anything on the Neural Engine or GPU.

## Lean model

The original model carries its last five camera images as an input and an output (`state_img_q` / `next_state_img_q`,
[2,5,6,128,256]) and only uses two of them: per camera, the image from 4 steps ago and the newest, stacked as channels
(cam 0 old 0-5, cam 0 new 6-11, cam 1 old 12-17, cam 1 new 18-23), then `(x - 127.5) / 63.75`. `scripts/make_lean.py` derives
that from the graph's constants and removes the queue by ONNX surgery: the model now takes `img_stack` [1,24,128,256]
float32 (raw 0..255; the cast and the normalisation stay inside the model, which is exact because the values are integers)
and carries only `state_desire_q` and `state_feat_q`. The history lives in C (`op_hist_*` in `core/opcore.c`, caller-owned
memory, uint8, ring buffer) and is filled into the model's input array each step. `coreml/driving_supercombo.mlpackage` is now
the lean package (same name); the 1.0 version of it has not been run anywhere yet (Core ML runs only on a Mac).
`make_lean.py` finds the frame selection in the graph itself (the queue update, the per-camera gather / slice with start, end and
step, the reshape, the concat, the cast and the mean / std) and asserts each constant instead of assuming it; for the 1.0 model it
derives the same frames 0 and 4 of 5 and the same cameras and channel order as for v0.11.2.

Equivalence, measured on Linux with the 1.0 model (`scripts/verify_lean.py`, onnxruntime float32, 40 reference steps including the first
steps with a zero-filled history): max abs difference to `reference/driving_reference_fp32.npz` is 0.0 (bit-identical), also
against the original model run side by side; the float16 lean model equals the float16 original too; the C history reproduces the numpy
history bitwise (`core/tests`). Wrong frame selection (`verify_lean.py --wrong-frame`: frame 1 instead of 0) gives a difference of 41.9,
so the check has teeth.

Bytes per frame in the app (not counting what Core ML does internally): before, 1,572,864 B copied into `new_img`, 7,864,320 B
written converting `next_state_img_q` float16 to float32 (3,932,160 B read), and Core ML took a 7,864,320 B `state_img_q` input:
9.4 MB written by the app per frame. After, 393,216 B pushed into the ring (from fixtures; from the warp's floats it reads 1.57 MB
and writes 0.39 MB) plus 3,145,728 B written building `img_stack` (786,432 B read): 3.5 MB written, no image state output.
Per-stage timings (`build_ms`, `predict_ms`, `carry_ms`, `parse_ms`, and `warp_ms` with the camera) are appended to the
`SELFTEST step` and `LIVE frames` lines.

## Experiments

The experiments were first measured on the v0.11.2 model. Repeated on the 1.0 model so far (each RESULTS.md has an
"openpilot 1.0 model" section next to the old results, and those scripts take the model as a parameter): `real_footage`
(with `gelu_sensitivity` and `weight_compression`), `ane_variants`, `aneforge`, `phone_errors` and `calibration`. On the 1.0 model the noise floor is about the same
size as before, float16 and the exact GELU forms are far below it, the 64-segment GELU is at or near it, 8-bit per-channel weights are
near it for curvature and above it for acceleration, and per-tensor or lookup-table weights are far above it; all the graph rewrites
carry over and run in Core ML on a Mac at the shipped package's accuracy. Still measured only on the v0.11.2 model, with scripts that
expect it (2576 outputs, old slice layout, queues 100 / 96): `kernel_fusion`, `tinygrad_metal`, `big_model`. The old model is in the git history (commit 771449a and earlier).

- `experiments/ane_probe/`: drives the Neural Engine through Apple's private classes, bypassing Core ML. Also built
  into the app ("Run ANE probe" button, or the `-aneprobe` launch flag). Results so far: on a GitHub Mac (a virtual
  machine) the classes exist but the ANE compiler refuses to start ("Host too old, ANE hardware not available");
  in the iOS simulators the framework does not exist at all. It has not yet run on a real iPhone, which is the
  only place it can give an answer. Private API: for your own device only, never the App Store.
- `experiments/tinygrad_metal/`: the driving model through tinygrad (see `RESULTS.md`). On a GitHub Mac's virtual
  GPU via Metal: matches the reference, 161 kernel launches per inference from 78 distinct kernels, 51 ms per run
  with the time spread evenly across kernels. Timings on a virtual GPU do not predict a phone.

- `experiments/real_footage/`: the accuracy experiments repeated on 30 s of real road video (openpilot's own
  model-replay segment, both cameras, logged calibration and speed). The warp matches openpilot's on real frames,
  and the model's curvature output correlates 0.998 with what the comma device computed on that drive. float16 and
  the exact GELU change driving outputs negligibly; 8-bit weights and cruder GELU forms do not. The video and
  frames are downloaded at run time; only a 2-second, model-input-sized excerpt is committed, as the
  self-test's second fixture set (`fixtures/README.md`). See `RESULTS.md`.
  Repeated on five more clips (daylight, residential streets, freeway, turns, three other comma devices): the
  conclusions hold on all six, and errors from crude GELU forms and 8-bit weights are 5 to 20 times larger in turns.

- `experiments/car_link/RESEARCH.md`: how an iPhone app could exchange data with a panda. Per Apple's own
  engineers, an iPhone app cannot talk to a vendor-specific USB device such as the panda directly; the wired
  route Apple supports is a bridge that presents itself as a USB Ethernet (NCM) adapter. Nothing here is tested.

- `experiments/kernel_fusion/`: where the small model's compute goes and what fused or hand-written kernels
  buy, measured on a Linux CPU (no phone speeds). Launch overhead is under 2% of a step and tinygrad already
  fuses elementwise work, so fusion is not the lever; the gap is kernel quality (tinygrad's generated CPU code is
  about 5x slower than a hand-written or onnxruntime kernel on the hottest block). Also sizes the big model.

- `experiments/phone_errors/`: how much the driving outputs move under errors an iPhone would introduce,
  replayed on real footage: calibration and focal-length errors, one camera feeding both inputs, dropped or
  out-of-sync frames, image quality. Yaw and pitch calibration matter most; lag or focal error on the
  wide input does nothing. Also measures the model's noise floor: one grey level of input noise already moves
  the plan by about a metre at 10 s. Repeated on five more clips, two with real turns: removing the wide input
  costs 2 to 9 times the noise floor in curvature, about 30 times less than removing the narrow input.
  On the 1.0 model the wide-input and one-camera findings hold; a 1 degree yaw error moves curvature 1.3 to 6 times
  more than on the old model and is now symmetric in sign, and the old model's large reaction of acceleration and
  plan distance to positive pitch is gone (plus and minus 1 degree now give about the same size, opposite sign).
- `experiments/calibration/`: openpilot's own calibration estimator (a port of `calibrationd`) replayed on the six
  clips from zero and from wrong starting angles. It gets to within about 0.05 to 0.3 degrees of the device's
  logged calibration after 5 s of valid driving; one night clip does not recover from a negative yaw start.
  On the 1.0 model it recovers to about the same accuracy (0.04 to 0.26 degrees), and the night clip now gets
  to 0.24 degrees from a 2 degree negative yaw start and 0.63 from 5 (old model 0.63 and 3.5). The port was run step by
  step next to the v1.0 `calibrationd.py` and is identical.
- `experiments/ane_training_iphone/`: notes from reading ANE-Training-iPhone, a third-party project that drives the
  Neural Engine of an iPhone 15 Pro through the same private classes as this repo's probe. Source read only, nothing run.
- `experiments/openpilot_1_0/`: what openpilot 1.0 (2026-12-15) changed relative to this port, written before the port was
  migrated (its "out of date" list describes the v0.11.2 state; the migration is described under "The model" above).
- `experiments/coyote/`: notes on the coyote / mil_spec projects, which drive the Neural Engine on Macs through
  private interfaces. Source read only; nothing run.
- `experiments/ane_variants/`: graph rewrites of the small model aimed at the Neural Engine, each checked against
  the reference. Speed is not measured anywhere yet.

## Simulator caveat

The simulator has no Neural Engine and no camera. It runs the model on the Mac CPU (and maybe GPU)
and plays the fixture frames instead of camera input, so the speed it reports says nothing about a
real phone. Use it only for correctness.

## On a real iPhone

[docs/DEVICE_DAY.md](docs/DEVICE_DAY.md) has the steps, from an empty Mac to a finished measurement, and then the first recorded
drive. A free Apple ID is enough.

## Order of work

1. The driving model on the iPhone's Neural Engine through the private classes ([docs/DEVICE_DAY.md](docs/DEVICE_DAY.md)).
2. A real car demo with a comma red panda for control. The panda runs comma's own firmware: CAN, the harness relay and
   openpilot's safety limits.

The ESP32 replacement for a panda (`firmware/gate`, `firmware/esp32`) is parked since 2026-12-28.

Open: an iPhone app cannot open the panda's USB interface, so something has to carry the data between the two. The facts are in
`experiments/car_link/RESEARCH.md`; nothing has been chosen.

## What this does not do yet

- Nothing here has run on a real iPhone, a real ESP32 or in a car.
- One camera: the same frame feeds both the narrow and wide model inputs.
- Constant desire, traffic convention and action times. Speed comes from GPS (15 m/s is shown when there is none).
- The app sends nothing to a car. `control/`, `link/` and `firmware/` are not joined up.
- No driver monitoring.
