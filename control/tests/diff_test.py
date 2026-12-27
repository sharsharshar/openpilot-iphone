"""Differential tests of the C code against openpilot v1.0's Python: same inputs, state carried over.

  diff_test.py loop [--steps N]        CAN frames in, CAN frames out, everything in between
  diff_test.py controller [--steps N]  CarController alone with random commands
  diff_test.py lateral [--steps N]     vehicle model, curvature limit and PID alone, random states
"""
import argparse
import ctypes as C
import math
import random
import sys
from types import SimpleNamespace as NS

import cbind
import upstream as up  # noqa: I001  (sets the path for opendbc)
import sim

lib = cbind.load()

CFGS = [
  dict(gateway_harness=True, stock_hca_present=True, has_bsm=False, transmission=0),
  dict(gateway_harness=True, stock_hca_present=False, has_bsm=True, transmission=0),
  dict(gateway_harness=False, stock_hca_present=True, has_bsm=True, transmission=0),
  dict(gateway_harness=True, stock_hca_present=True, has_bsm=False, transmission=1),
]

CS_MAP = {
  "v_ego_raw": lambda s: s.vEgoRaw, "v_ego": lambda s: s.vEgo, "a_ego": lambda s: s.aEgo,
  "steering_angle_deg": lambda s: s.steeringAngleDeg, "steering_rate_deg": lambda s: s.steeringRateDeg,
  "steering_torque": lambda s: s.steeringTorque, "cruise_speed": lambda s: s.cruiseState.speed,
  "standstill": lambda s: s.standstill, "steering_pressed": lambda s: s.steeringPressed,
  "steer_fault_temporary": lambda s: s.steerFaultTemporary, "steer_fault_permanent": lambda s: s.steerFaultPermanent,
  "gas_pressed": lambda s: s.gasPressed, "brake_pressed": lambda s: s.brakePressed, "parking_brake": lambda s: s.parkingBrake,
  "door_open": lambda s: s.doorOpen, "seatbelt_unlatched": lambda s: s.seatbeltUnlatched, "esp_active": lambda s: s.espActive,
  "esp_disabled": lambda s: s.espDisabled, "stock_fcw": lambda s: s.stockFcw, "stock_aeb": lambda s: s.stockAeb,
  "car_faulted_non_critical": lambda s: s.carFaultedNonCritical, "cruise_available": lambda s: s.cruiseState.available,
  "cruise_enabled": lambda s: s.cruiseState.enabled, "cruise_standstill": lambda s: s.cruiseState.standstill,
  "cruise_non_adaptive": lambda s: s.cruiseState.nonAdaptive, "acc_faulted": lambda s: s.accFaulted,
  "left_blinker": lambda s: s.leftBlinker, "right_blinker": lambda s: s.rightBlinker,
  "left_blindspot": lambda s: s.leftBlindspot, "right_blindspot": lambda s: s.rightBlindspot,
  "can_valid": lambda s: s.canValid, "can_timeout": lambda s: s.canTimeout,
}


class Stats:
  def __init__(self):
    self.max = {}
    self.mismatch = {}
    self.first = {}
    self.n = {}

  def num(self, key, a, b):
    d = abs(a - b) if not (math.isnan(a) and math.isnan(b)) else 0.0
    self.max[key] = max(self.max.get(key, 0.0), d)

  def eq(self, key, a, b, where):
    self.n[key] = self.n.get(key, 0) + 1
    if a != b:
      self.mismatch[key] = self.mismatch.get(key, 0) + 1
      self.first.setdefault(key, f"{where}: C={a!r} upstream={b!r}")

  def report(self, floats_must_match):
    print("  max |C - upstream|: " + ", ".join(f"{k}={v:.3g}" for k, v in self.max.items()))
    print("  compared exactly:   " + ", ".join(f"{k} {v}" for k, v in self.n.items()))
    for k, v in self.mismatch.items():
      print(f"  MISMATCH {k}: {v} times, first {self.first[k]}")
    bad = bool(self.mismatch)
    if floats_must_match:
      bad = bad or any(v != 0 for v in self.max.values())
    return bad


def compare_cs(st, mine, ref, where):
  for name, get in CS_MAP.items():
    a, b = getattr(mine, name), get(ref)
    if name in cbind.CS_FLOATS:
      st.num(name, a, b)
    else:
      st.eq(name, bool(a), bool(b), where)
  st.eq("gear", cbind.GEARS[mine.gear], str(ref.gearShifter), where)
  cancel = any(e.type == "cancel" for e in ref.buttonEvents)
  st.eq("cancel_button_event", bool(mine.cancel_button_event), cancel, where)


def compare_frames(st, mine, ref, where):
  st.eq("frame_list", [(a, b) for a, _, b in mine], [(a, b) for a, _, b in ref], where)
  for (a, d, _), (_, e, _) in zip(mine, ref):
    st.eq(f"0x{a:03X}", d.hex(), e.hex(), where)


def loop(steps, seed, cfg_i, faults, upstream_timing, st, counts):
  cfg = CFGS[cfg_i]
  me = cbind.Ctl(lib, cfg, upstream_timing)
  ref = up.Upstream(cfg, upstream_timing)
  assert type(ref.ctl.LaC).__name__ == "LatControlPID", type(ref.ctl.LaC).__name__
  car, model = sim.Car(seed, cfg, faults), sim.Model(seed, faults)
  inp = cbind.Inputs()
  lib.t_inputs_default(C.byref(inp))
  allowed = False
  for k in range(steps):
    t = (k + 1) * 10_000_000
    frames = car.frames() if k else []
    model.step(inp, car, allowed)
    # stand in for the gate's controls_allowed: the car's cruise state
    allowed = car.s["tsk"] in (3, 4, 5) and not car.s["brake"]
    me.rx(frames, t)
    cs, out, tx = me.step(t, inp)
    rcs, events, rcc, rtx = ref.step(t, frames, inp, out.cc.steer_required)
    where = f"seed {seed} cfg {cfg_i} step {k}"
    compare_cs(st, cs, rcs, where)
    mine_ev = {n for i, n in enumerate(cbind.EVENTS) if out.events >> i & 1}
    st.eq("events", sorted(mine_ev), sorted(events - {"driverDistracted2"}), where)
    st.eq("state", out.state, int(ref.sd.state_machine.state), where)
    cc = out.cc
    for name, a, b in [("enabled", cc.enabled, rcc.enabled), ("lat_active", cc.lat_active, rcc.latActive),
                       ("cancel", cc.cancel, rcc.cruiseControl.cancel), ("resume", cc.resume, rcc.cruiseControl.resume)]:
      st.eq(name, bool(a), bool(b), where)
    st.num("cc.torque", cc.torque, rcc.actuators.torque)
    st.num("cc.curvature", cc.curvature, rcc.actuators.curvature)
    st.num("cc.angle_des_deg", cc.steering_angle_desired_deg, rcc.actuators.steeringAngleDeg)
    st.eq("saturated", bool(out.saturated), bool(ref.controls_state.lateralControlState.pidState.saturated), where)
    compare_frames(st, tx, rtx, where)

    counts["steps"] += 1
    counts["enabled"] += out.enabled
    counts["lat_active"] += cc.lat_active
    counts["saturated"] += out.saturated
    counts["curvature_limited"] += out.curvature_limited
    counts["override"] += out.enabled and cs.steering_pressed
    counts["torque_at_max"] += abs(cc.torque) >= 0.999
    for e in mine_ev:
      counts.setdefault("events_seen", set()).add(e)
  me.close()


def controller(steps, seed, cfg_i, st, counts):
  cfg = CFGS[cfg_i]
  me = cbind.Ctl(lib, cfg)
  ref = up.Upstream(cfg)
  car, r = sim.Car(seed, cfg, faults=False), random.Random(seed)
  torque, hold = 0.0, 0
  cc = cbind.CarControl()
  for k in range(steps):
    t = (k + 1) * 10_000_000
    frames = car.frames() if k else []
    me.rx(frames, t)
    cs, rcs = me.state(t), ref.update_state(t, frames)
    if hold == 0:
      hold = r.choice([1, 5, 50, 1000])                     # long holds exercise the stuck torque mitigation
      torque = r.choice([0.0, 1.0, -1.0, r.uniform(-1.3, 1.3), r.randint(-600, 600) / 600])  # includes rounding ties
      cc.lat_active = r.random() < 0.9
      cc.cancel = r.random() < 0.15
      cc.resume = not cc.cancel and r.random() < 0.15
      cc.steer_required = r.random() < 0.2
      cc.left_lane_visible, cc.right_lane_visible = r.random() < 0.5, r.random() < 0.5
      cc.left_lane_depart, cc.right_lane_depart = r.random() < 0.2, r.random() < 0.2
    hold -= 1
    cc.torque = torque

    CC = up.car.CarControl.new_message()
    CC.latActive = cc.lat_active
    CC.actuators.torque = cc.torque
    CC.cruiseControl.cancel, CC.cruiseControl.resume = cc.cancel, cc.resume
    h = CC.hudControl
    h.visualAlert = "steerRequired" if cc.steer_required else "none"
    h.leftLaneVisible, h.rightLaneVisible = cc.left_lane_visible, cc.right_lane_visible
    h.leftLaneDepart, h.rightLaneDepart = cc.left_lane_depart, cc.right_lane_depart

    tx, tq = me.control(cc)
    act, rtx = ref.apply(CC, t)
    where = f"seed {seed} cfg {cfg_i} step {k}"
    compare_frames(st, tx, rtx, where)
    st.num("torque_out", tq, act.torque)
    counts["steps"] += 1
    counts["mitigation_frames"] += ref.CI.CC.hca_mitigation._same_torque_frames == 0 and abs(act.torqueOutputCan) in (299, 1)
  me.close()


def lateral(steps, seed, st, counts):
  """Calls upstream's clip_curvature, VehicleModel and LatControlPID directly, over a much wider state space
  than the loop test reaches. The C side is the pipeline with every input forced, so desired_curvature and the
  integrator carry over in both."""
  from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
  from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
  from opendbc.car.vehicle_model import VehicleModel
  r = random.Random(seed)
  cfg = CFGS[0]
  CP = up.car_params(cfg)
  VM, lac = VehicleModel(CP), LatControlPID(CP, up.CarInterface(CP), 0.01)
  lib.t_lat_new.restype = C.c_void_p
  lib.t_lat_step.argtypes = [C.c_void_p, C.c_int] + [C.c_float] * 8 + [C.c_int, C.c_int, C.POINTER(C.c_double)]
  h = C.c_void_p(lib.t_lat_new())
  out = (C.c_double * 6)()
  prev = 0.0
  v = angle = curv = roll = 0.0
  f32 = lambda x: C.c_float(x).value
  for k in range(steps):
    if k % 200 == 0:
      v = r.choice([0.0, 0.05, 0.11, r.uniform(0, 1), r.uniform(1, 15), r.uniform(10, 45), 60.0])
      angle = r.choice([0.0, r.uniform(-5, 5), r.uniform(-90, 90), r.uniform(-700, 700)])
      curv = r.choice([0.0, r.uniform(-0.002, 0.002), r.uniform(-0.05, 0.05), r.uniform(-1, 1)])
      roll = r.uniform(-0.15, 0.15)
      sr, stiff, off = r.uniform(5, 25), r.uniform(0.0, 3.0), r.uniform(-10, 10)
      active, limited_by_safety, pressed = r.random() < 0.9, r.random() < 0.15, r.random() < 0.1
    a, c = f32(angle + r.uniform(-1, 1)), f32(curv + r.gauss(0, 0.0003))
    vf, rf, srf, stf, of = f32(v), f32(roll), f32(sr), f32(stiff), f32(off)
    lib.t_lat_step(h, active, vf, a, c, rf, srf, stf, of, 0.0, limited_by_safety, pressed, out)

    VM.update_params(max(stf, 0.1), max(srf, 0.1))
    CS = NS(vEgo=vf, steeringAngleDeg=a, steeringRateDeg=0.0, steeringPressed=pressed)
    meas = -VM.calc_curvature(math.radians(a - of), vf, rf)
    if not active:
      lac.reset()
    prev, limited = clip_curvature(vf, prev, c if active else meas, rf)
    torque, angle_des, plog = lac.update(active, CS, VM, NS(roll=rf, angleOffsetDeg=of), limited_by_safety, prev, limited, 0.1)
    for name, a_, b_ in [("measured_curvature", out[0], meas), ("desired_curvature", out[1], prev),
                         ("torque", out[2], float(torque)), ("angle_des_deg", out[3], float(angle_des)),
                         ("integrator", out[4], float(lac.pid.i))]:
      st.num(name, a_, b_)
      if abs(b_) > 1e-6 and abs(a_ - b_) / abs(b_) > st.max.get("rel_" + name, 0.0):
        st.max["rel_" + name] = abs(a_ - b_) / abs(b_)
    st.eq("saturated", bool(out[5]), bool(active and plog.saturated), f"seed {seed} step {k}")
    counts["steps"] += 1
    counts["saturated"] += bool(out[5])
    counts["curvature_limited"] += limited


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("what", choices=["loop", "controller", "lateral"])
  ap.add_argument("--steps", type=int, default=6000, help="per configuration")
  args = ap.parse_args()
  double = bool(lib.t_is_double())
  st = Stats()
  counts = dict.fromkeys(["steps", "enabled", "lat_active", "saturated", "curvature_limited", "override", "torque_at_max",
                          "mitigation_frames"], 0)
  if args.what == "loop":
    seed = 1
    for cfg_i in range(len(CFGS)):
      for faults in (False, True):
        for timing in (False, True):
          loop(args.steps, seed, cfg_i, faults, timing, st, counts)
          seed += 1
  elif args.what == "controller":
    for cfg_i in range(len(CFGS)):
      controller(args.steps, 100 + cfg_i, cfg_i, st, counts)
  else:
    for seed in range(4):
      lateral(args.steps, 200 + seed, st, counts)
  events = counts.pop("events_seen", set())
  print(f"{args.what} ({'double' if double else 'float'} build): " + ", ".join(f"{k}={v}" for k, v in counts.items() if v))
  if events:
    missing = [e for e in cbind.EVENTS if e not in events]
    print(f"  events exercised: {len(events)} of {len(cbind.EVENTS)}; never seen: {missing}")
  bad = st.report(floats_must_match=double and args.what != "lateral_")
  # the float build is allowed to differ: the numbers above are the result, not a pass criterion
  if not double:
    print("  float build: differences reported, not failed")
    return 0
  print("  RESULT: " + ("FAIL" if bad else "identical"))
  return int(bad)


if __name__ == "__main__":
  sys.exit(main())
