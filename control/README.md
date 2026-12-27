# control: from model output to CAN frames, VW MQB

The step between the driving model and the car. It reads the car's CAN frames, decides whether to steer, turns the
model's desired curvature into steering torque as openpilot 1.0 does, and returns the frames to send.

**It has never been connected to a car.** Everything below was checked against openpilot's code, a made up car and
recorded CAN from 2019 to 2022 Jettas. Nothing was run on an ESP32 or a phone.

## Speed: what openpilot allows on this car

- With stock ACC, the car's own radar cruise controls speed. openpilot only steers, and can press cancel or resume.
- openpilot longitudinal on MQB is alpha. Its safety flag works only in a safety build with `ALLOW_DEBUG`.
  A release build ignores the flag.
- This code implements stock ACC mode only. `desired_accel` from the model is not used.

What longitudinal would take (not done):

- A J533 (gateway) harness, and safety firmware built with `ALLOW_DEBUG`, which is a debug build.
- Sending `ACC_06`, `ACC_07` and `ACC_02` in place of the radar, which must then be blocked from the car side.
- openpilot's `longcontrol.py`, the longitudinal planner and its MPC, driver gap settings and lead tracking.
- Stop and go logic (`ESP_21` hold confirmation), and handling of the set and resume buttons.
- Checking that factory emergency braking (`ACC_10`) still reaches the car. None of this was analysed here.

## Layout

| path | content |
|---|---|
| `include/op_types.h` | car independent types and the small car interface (`op_car_if_t`) |
| `include/op_lateral.h`, `src/op_lateral.c` | vehicle model, curvature limit, PID, saturation |
| `include/op_control.h`, `src/op_control.c` | events, engagement state machine, controlsd, the whole step |
| `cars/vw_mqb.h`, `cars/vw_mqb.c` | CarState, CarController, checksums, Jetta MK7 numbers |
| `tests/` | `run_tests.sh` and its parts |

Portable C11, no allocation, no OS calls. It does not decide where it runs (phone or ESP32).

Use:

    vw_mqb_init(&car, &cfg);  op_pipeline_init(&pipe, &vw_mqb_if, &car);
    for every received frame:  vw_mqb_if.rx(&car, &frame, now_ns);
    every 10 ms:               n = op_pipeline_step(&pipe, now_ns, &inputs, tx, 4, &out, &cs);
    send tx[0..n-1] through the safety gate, never directly.

`op_real` is float by default. `-DOP_DOUBLE` gives double, which reproduces openpilot's numbers exactly.

## What is implemented

- **CarState**: speed with openpilot's Kalman filter, steering angle and rate, driver torque, brake, gas, cruise state,
  EPS lane assist status, doors, belt, gear, ESP, parking brake, blinkers, blind spot, stock FCW and AEB flags.
  Checksum, counter and timeout checks as opendbc's `CANParser`.
- **Lateral**: openpilot selects **PID on steering angle** for MQB (not the torque controller).
  kp 0.6, ki 0.2, kf 0.00006, steer limit timer 0.4 s. Curvature is limited to 3 m/s^2 lateral acceleration,
  5 m/s^3 jerk and 0.2 1/m. The integrator is kept across disengagements, as upstream does.
- **latActive**: state machine active, no temporary or permanent steering fault, not standing still
  (above 0.4 m/s).
- **CarController**: `HCA_01` torque with driver torque limits and the stuck torque mitigation, `LH_EPS_03` rewrite for
  the factory camera, `LDW_02` cluster display, `GRA_ACC_01` cancel and resume, counters and CRCs.

## Messages

Bus 0 is the car side of the relay, bus 2 the camera side. "ACC side" is bus 2 with a J533 gateway harness and bus 0
with a camera harness.

Received (rates as opendbc and the made up car use them; the parser learns the real rate):

| message | id | bus | rate Hz | used for |
|---|---|---|---|---|
| `LH_EPS_03` | 0x09F | 0 | 100 | driver torque, EPS status, rewrite source |
| `LWI_01` | 0x086 | 0 | 100 | steering angle and rate |
| `ESP_19` | 0x0B2 | 0 | 100 | wheel speeds |
| `ESP_05` | 0x106 | 0 | 50 | brake pressure |
| `ESP_21` | 0x0FD | 0 | 50 | ESP state, hold at standstill |
| `TSK_06` | 0x120 | 0 | 50 | cruise state |
| `Motor_20` | 0x121 | 0 | 50 | gas pedal |
| `GRA_ACC_01` | 0x12B | 0 | 33 | cruise buttons, copy source |
| `Gateway_73` | 0x3DC | 0 | 20 | gear (automatic) |
| `Motor_14` | 0x3BE | 0 | 10 | brake switch |
| `Gateway_72` | 0x3DB | 0 | 10 | doors, reverse light (manual) |
| `Kombi_01` | 0x30B | 0 | 10 | parking brake |
| `Airbag_02` | 0x520 | 0 | 5 | driver belt |
| `Blinkmodi_02` | 0x366 | 0 | 1 or more | blinkers |
| `ACC_02` | 0x30C | ACC side | about 16 | set speed, gap |
| `ACC_06` | 0x122 | ACC side | 50 | only checked to be alive |
| `ACC_10` | 0x117 | ACC side | 50 | stock FCW and AEB |
| `SWA_01` | 0x30F | ACC side | 20 | blind spot (if fitted) |
| `HCA_01` | 0x126 | 2 | 1 to 50 | factory Emergency Assist flags (if camera) |
| `LDW_02` | 0x397 | 2 | 10 | passthrough (camera harness only) |

Sent:

| message | id | bus | rate Hz | when |
|---|---|---|---|---|
| `HCA_01` | 0x126 | 0 | 50 | always; torque 0 and request off when not steering |
| `LH_EPS_03` | 0x09F | 2 | 50 | only with a factory lane assist camera |
| `LDW_02` | 0x397 | 0 | 10 | always |
| `GRA_ACC_01` | 0x12B | ACC side | once per received one | only while cancelling or resuming |

## Inputs the phone does not produce yet

`op_inputs_t`: every "ok" flag starts false, so nothing engages until the caller sets it for a real reason.

| input | openpilot source | used for |
|---|---|---|
| `desired_curvature`, `model_ok` | modeld `action.desiredCurvature` | the steering target. Pass it unchanged |
| `model_should_stop`, `allow_auto_resume` | longitudinal plan | pressing resume from a stop. This makes the car move |
| `steer_ratio`, `stiffness_factor` | paramsd (learned) | curvature to steering angle |
| `angle_offset_deg` | paramsd (learned) | where straight ahead is. A wrong offset pulls to one side |
| `roll` | paramsd and locationd | banked road compensation and acceleration limit |
| `vehicle_params_ok` | paramsd validity | blocks engagement |
| `calibration_ok` | calibrationd | blocks engagement until the camera mounting is calibrated |
| `localizer_ok` | locationd `posenetOK` | blocks engagement |
| `driver_monitoring_ok`, `take_over_requested` | dmonitoringd | no entry, and the take over display |
| `imu_yaw_rate`, `imu_accel_x`, `imu_ok` | locationd pose | excessive actuation check (disengages and latches) |
| `gate_controls_allowed`, `gate_rx_invalid`, `relay_malfunction` | panda or gate health | disagreement disengages |
| `left_lane_depart`, `right_lane_depart` | plannerd lane departure | cluster warning |

Without paramsd, fixed values (15.6, 1.0, 0, 0) are a guess, and setting `vehicle_params_ok` for them is a decision to
drive on a guess. Without driver monitoring, nothing checks that the driver is watching. openpilot requires it.

The model itself also needs the car's speed and the steering delay (0.1 s for this car until learned) from the caller.
modeld keeps the previous curvature below 0.3 m/s. That belongs in the model step, not here.

## Before this is connected to a car

1. **The car is identified.** opendbc lists the Jetta MK7 platform for 2019-23. A 2024 car is unverified. Log its
   buses passively first and check every message above, its bus, rate, checksum and counter.
2. **A relay and a safety gate sit between this code and the car**, running openpilot's safety model for MQB.
   The factory camera sends `HCA_01` too, so tapping a bus without a relay makes two senders. With a camera fitted,
   the car's `LH_EPS_03` must not be forwarded to it and this code's copy must be sent. opendbc's safety code does both.
   Put the 4 frame output through it. Never add `ALLOW_DEBUG` to get a blocked frame through.
3. **The physical stop works with everything else broken**, and unpowered hardware leaves the car stock.
4. **The link meets the timeouts.** A 100 Hz message that stays away for 100 ms makes CAN invalid and disengages at once.
   If frames reach the phone over Wi-Fi, measure the gaps. This was not tested with real transport jitter.
5. The missing inputs above exist, or the test is limited so that their absence cannot hurt.
6. First tests on a closed private area, at low speed, with a driver whose hands are on the wheel.

### Driver override

- Turning the wheel does **not** disengage. Above 0.8 Nm of driver torque the state is "overriding", the integrator
  freezes, and steering stays active.
- Opposing driver torque lowers the torque allowed: `300 + (80 - driver) * 3`, in 0.01 Nm. Above 0.8 Nm it falls below
  the 3 Nm maximum, and at 1.8 Nm it is zero. It ramps down at most 10 units per 20 ms (3 Nm to 0 in 0.6 s).
- Releasing the wheel lets openpilot steer again.
- Brake disengages. Cancel disengages. Gas does not, unless `disengage_on_accelerator` is set.
- When lateral control stops, the torque goes to 0 in one frame, not along the ramp.

### What the EPS itself does (as far as opendbc's comments and code say)

- At most 3.00 Nm, documented rate 5.00 Nm/s. The safety code allows 2.0 Nm/s upwards.
- It faults if the same torque is held for 6 s. The controller changes it by 1 unit after 1.9 s.
- Status "rejected" or "preempted" is a temporary fault, "fault" and "disabled" are permanent. Lateral control stops.
- Newer racks fault below 0.4 m/s.
- Other time limits of a 2024 rack are not known from these sources.

## Simplifications against openpilot 1.0

- Only the Jetta MK7 numbers, only the PID controller, only classic CAN MQB. Torque and angle controllers not ported.
- No fingerprinting, VIN or firmware query. Harness, camera, blind spot and gearbox are set by hand in `vw_mqb_config_t`.
- One thread. By default frames are made from the current period's decision. openpilot's processes use the previous
  one. `upstream_timing = true` does the same.
- Events that are not about the car or the listed inputs are missing: device health (heat, memory, storage, fan,
  process and camera checks, sensor data), GPS, lane change, model FCW, locationd input errors, commIssueAvgFreq,
  startup alerts, resume blocked, and the 6 s initialisation wait.
- Driver monitoring is reduced to two flags. No lockout timer, no forced deceleration, no escalation.
- No alert manager and no sounds. The "take over" display is an approximation: saturation (held 2 s), soft disable,
  immediate disable, lane departure and `take_over_requested`. **The caller has to make the audible alerts.**
- CarState leaves out the cluster speed, buttons other than cancel, and `Kombi_03`.
- Stricter than upstream: received frames that are not 8 bytes are dropped. Non finite inputs are replaced and marked
  not ok. A non finite curvature does not enter the state.
- The excessive actuation latch is lost on restart. openpilot keeps it until the car is switched off.

## Tests

`event_table_test.py` compares every enable and disable rule with openpilot's own event table (252 entries, 0 differences).
It was added because breaking the rule "a brake press disengages" on purpose went unnoticed: the made up car always
dropped its own cruise when braking. The made up car now also brakes with cruise staying on.

    control/tests/run_tests.sh                 # compile, diff, safety, sanitize
    control/tests/run_tests.sh replay          # downloads recordings from Hugging Face

The script's header lists the environment variables. It takes opendbc at the commit openpilot v1.0 pins (66b4002) and
openpilot at tag v1.0.

The reference in the differential tests is openpilot's own `CarState`, `CarController`, `SelfdriveD.update_events`,
`StateMachine`, `Controls.state_control` and `publish`, with stand-ins for messaging, parameters, hardware, the pose
calibrator, the longitudinal controller and the alert manager. The HUD alert is taken from the code under test, so
`LDW_Texte` is not independently checked in the whole-loop test. The controller test checks it with given commands.

### Ran

- **Double build, against openpilot**: lateral path 80,000 random steps, controller 24,000 steps, whole loop 48,000
  steps over four configurations, with and without faults, both timings. All differences 0, all frames byte identical.
- **Float build**: all discrete results and frames identical in the whole loop. Largest differences: speed 1.1e-5 m/s,
  acceleration 2.3e-4 m/s^2, torque 1.4e-5 (of 1.0), curvature 4.5e-8 1/m. In the wider lateral test: torque 6.2e-5,
  desired steering angle 5.4e-4 deg.
- **Safety code** (opendbc, VW MQB, release build), 120,000 steps per run. Ordinary driving: 0 blocked of 141,670 frames.
  With `upstream_timing`: 1 blocked, in the period where control is dropped. With injected faults: 56 and 59 blocked.
  These are `HCA_01` while this code (and upstream, identically) is still engaged and the safety code, which is stricter
  about bad frames, has already dropped control. A frame with 3 Nm while not allowed is blocked (checks the harness).
- **ASan and UBSan**: hostile input fuzz, 400,000 steps each with gcc and clang, float and double. Also the whole loop
  differential test (16,000 steps).
- **Recorded CAN**: 26 segments, 2 from each of the 13 devices that have `VOLKSWAGEN_JETTA_MK7` segments in
  commaai/commaCarSegments (399 segments in all). Model years from the VIN: 2019 (6 devices), 2020 (3), 2021 (3),
  2022 (1). **No 2023 or 2024 car was in the sample.** 903,826 checksums matched. CarState, events and frames were
  identical to openpilot in the double build. Lateral control was active in only 725 steps, because a segment that
  starts with cruise already on never sees the engaging edge (same in openpilot), so this mainly checks parsing.
  `run_tests.sh replay` now takes 1 segment per device; `replay_test.py --per-device 2` repeats the run above.

### Compiled only

- ESP32 and ESP32-S3 (`xtensa-*-gcc -Wall -Wextra -Werror`). Not linked into firmware, not run, not timed.

### Not tested

- Any car, any hardware, any real transport delay.
- The connection to `firmware/gate` and `link/`. The safety test uses opendbc's safety code directly.
- A manual gearbox on recorded data (the sample's gearboxes were not listed). Camera harness data came from 1 device.
