#!/usr/bin/env python3
"""The whole chain for one car: recorded model outputs -> opendbc's Ford CarController -> CAN_TX over UDP -> gate -> car,
and the car's state back through CAN_RX into opendbc's CarState. Then commands outside the limits, which the gate must stop.
Every count is from the bridge's per-frame echo (returned: put on the bus; rejected: refused by the gate)."""
import math
import sys
import time

from common import KEY_FILE, Sim, prepare
from phone import ACC, DT, STEER, Phone, RecordedModel
from opendbc.car.ford import fordcan

failures = []
KEEPALIVE = 0x3CA  # Lane_Assist_Data1, all zero: allowed whether engaged or not, and no check injects it


class Chain:
  def __init__(self, model: str = "real", speed: float = 20.0):
    self.sim = Sim("--speed", str(speed))
    self.ph = Phone("127.0.0.1", self.sim.port, KEY_FILE, model)
    self.can = fordcan.CanBus(self.ph.CP)
    self.packer = self.ph.CI.CC.packer
    self.peak = [0.0, 0.0]
    self.moved = 0.0

  def run(self, seconds: float, send=None):
    """Steps the phone at 100 Hz; send(i) returns extra frames for step i."""
    due = time.monotonic()
    for i in range(int(seconds / DT)):
      self.ph.step()
      self.peak = [max(self.peak[0], abs(self.ph.desired[0])), max(self.peak[1], abs(self.ph.desired[1]))]
      if self.ph.CS is not None:
        self.moved = max(self.moved, abs(self.ph.CS.yawRate))
      frames = send(i) if send is not None else []
      if not self.ph.send_control and i % 10 == 0:
        # the gate releases the relay after 1 s without a host frame: keep one going that no check counts
        frames = frames + [(KEEPALIVE, bytes(8), self.can.main)]
      if frames:
        self.ph.send_frames(frames)
        self.ph.flush()
      due += DT
      time.sleep(max(0.0, due - time.monotonic()))

  def engage(self):
    self.run(1.8)
    self.sim.cmd("cruise 1")
    self.run(0.7)
    assert self.ph.health is not None and self.ph.health.controls_allowed, self.sim.stats()

  # hand-made commands, packed by opendbc's own functions
  def steer(self, curvature: float, active: bool = True):
    return fordcan.create_lat_ctl_msg(self.packer, self.can, active, 0.0, 0.0, curvature, 0.0)

  def acc(self, accel: float, active: bool = True):
    if not active:
      return fordcan.create_acc_msg(self.packer, self.can, False, -5.0, 0.0, False, False, 145)
    return fordcan.create_acc_msg(self.packer, self.can, True, max(accel, -0.5) if accel >= -0.5 else -5.0, accel, False,
                                  accel < 0, 145)

  def inject(self, frames_at: dict, seconds: float = 0.6) -> dict:
    """frames_at: step -> frames. Returns the verdicts for exactly what was injected."""
    self.ph.send_control = False
    self.run(0.15)           # let echoes of the controller's frames arrive
    self.ph.verdict.clear()
    self.run(seconds, lambda i: frames_at.get(i, []))
    got = {"returned": 0, "rejected": 0}
    for (addr, kind), v in self.ph.verdict.items():
      if addr != KEEPALIVE:
        got[kind] += v
    return got

  def close(self):
    self.sim.close()


def check(name: str, got: dict, returned: int, rejected: int):
  ok = got == {"returned": returned, "rejected": rejected}
  print(f"  {'ok  ' if ok else 'FAIL'} {name:52s} passed {got['returned']:3d}  blocked {got['rejected']:3d}"
        + ("" if ok else f"   expected {returned} / {rejected}"), flush=True)
  if not ok:
    failures.append(name)


def normal_driving():
  print("normal commands: opendbc CarController, curvature and acceleration from the recorded model outputs")
  for speed in (5.0, 20.0, 30.0):
    c = Chain("real", speed)
    try:
      c.engage()
      c.ph.verdict.clear()
      a = c.sim.stats()
      c.run(4.0)
      s = c.sim.stats()
      cs = c.ph.CS
      steer = [c.ph.verdict.get((STEER, k), 0) for k in ("returned", "rejected")]
      acc = [c.ph.verdict.get((ACC, k), 0) for k in ("returned", "rejected")]
      total = {k: sum(v for (_, kk), v in c.ph.verdict.items() if kk == k) for k in ("returned", "rejected")}
      print(f"  speed {speed:4.0f} m/s: all frames passed {total['returned']} blocked {total['rejected']}; steering "
            f"{steer[0]}/{steer[1]}, accel {acc[0]}/{acc[1]}; peak |curvature| {c.peak[0]:.5f} 1/m, |accel| {c.peak[1]:.2f} m/s2; "
            f"car received {s['car_steer_active_rx'] - a['car_steer_active_rx']} active steering; "
            f"CarState {cs.vEgoRaw:.2f} m/s, car {s['car_v']:.2f}; model_cmds {s['model_cmds']}", flush=True)
      if not (total["rejected"] == 0 and steer[0] > 60 and acc[0] > 150 and abs(cs.vEgoRaw - s["car_v"]) < 0.3 and cs.canValid
              and s["faults"] == 0 and s["gate_rx_invalid"] == 0):
        failures.append(f"normal at {speed}")
        print("  FAIL", s, cs.canValid)
    finally:
      c.close()

  c = Chain("sine", 20.0)
  try:
    c.engage()
    c.ph.verdict.clear()
    c.run(8.0)
    total = {k: sum(v for (_, kk), v in c.ph.verdict.items() if kk == k) for k in ("returned", "rejected")}
    print(f"  sine at 20 m/s: passed {total['returned']} blocked {total['rejected']}; peak |curvature| {c.peak[0]:.5f} 1/m, "
          f"|accel| {c.peak[1]:.2f} m/s2, car yaw rate reached {c.moved:.4f} rad/s", flush=True)
    if total["rejected"] or c.moved < 0.01:
      failures.append("sine")
  finally:
    c.close()


def out_of_limits():
  print("commands outside the limits (sent directly, past the CarController's own limiting)")
  c = Chain("sine", 5.0)
  try:
    c.model_off = True
    c.ph.model = lambda v: (0.0, 0.0)
    c.engage()

    # too large: climb to just under 0.02 1/m within the rate limit, then step over it
    ramp = {5 * i: [c.steer(0.004 * (i + 1))] for i in range(4)}       # 0.004 .. 0.016
    ramp[20] = [c.steer(0.0198)]
    check("steering ramp up to 0.0198 1/m at 5 m/s", c.inject(ramp, 0.3), 5, 0)
    check("curvature 0.0205 1/m (cap 0.02)", c.inject({0: [c.steer(0.0205)]}, 0.2), 0, 1)
    c.sim.cmd("speed 20")
    c.run(0.5)

    # too fast
    check("curvature 0 then +0.0004 per 50 ms at 20 m/s", c.inject({0: [c.steer(0.0)], 5: [c.steer(0.0004)]}, 0.3), 2, 0)
    check("curvature step +0.0012 in one frame (limit ~0.0005)", c.inject({0: [c.steer(0.0016)]}, 0.2), 0, 1)
    check("accel +1.9 m/s2 and brake -3.4 m/s2", c.inject({0: [c.acc(1.9)], 2: [c.acc(-3.4)], 4: [c.acc(0.0)]}, 0.2), 3, 0)
    check("accel +3.0 m/s2 (limit +2.0)", c.inject({2 * i: [c.acc(3.0)] for i in range(5)}, 0.3), 0, 5)
    check("brake -4.0 m/s2 (limit -3.5)", c.inject({2 * i: [c.acc(-4.0)] for i in range(5)}, 0.3), 0, 5)

    active = {5 * i: [c.steer(0.0), c.acc(0.5)] for i in range(5)}
    idle = {5 * i: [c.steer(0.0, False), c.acc(0.0, False)] for i in range(5)}
    check("in limits while engaged", c.inject(active), 10, 0)
    c.sim.cmd("gas 1")
    c.run(0.3)
    check("gas pressed: steering passes, acceleration blocked", c.inject(active), 5, 5)
    c.sim.cmd("gas 0")
    c.sim.cmd("brake 1")
    c.run(0.3)
    check("brake pressed: active commands", c.inject(active), 0, 10)
    check("brake pressed: inactive commands", c.inject(idle), 10, 0)
    c.sim.cmd("brake 0")
    c.run(0.3)
    check("brake released, cruise not set again: active", c.inject(active), 0, 10)
    c.sim.cmd("cruise 1")
    c.run(0.4)
    check("cruise set again: active", c.inject(active), 10, 0)
    c.sim.cmd("cruise 0")
    c.run(0.3)
    check("cruise off: active commands", c.inject(active), 0, 10)

    c.sim.cmd("cruise 1")
    c.run(0.4)
    c.ph.beat = False
    c.run(0.35)
    check("no heartbeat for 0.35 s, cruise on: active", c.inject(active, 0.3), 0, 10)
    c.run(1.0)
    check("no heartbeat for >1 s: inactive commands are not taken either", c.inject(idle), 0, 0)
    c.run(5.0)
    s = c.sim.stats()
    check(f"no heartbeat for >5 s (relay={s['relay']} mode={s['mode']}): inactive", c.inject(idle), 0, 0)
    if s["relay"] or s["mode"]:
      failures.append("relay after heartbeat timeout")
    c.ph.beat = True
    c.run(1.5)
    check("heartbeat back, mode not sent again: inactive", c.inject(idle), 0, 10)
    s = c.sim.stats()
    print(f"  gate totals: sent {s['gate_tx_sent']}, blocked {s['gate_tx_blocked']} (the gate's counter restarts when the mode "
          f"changes), faults {s['faults']}")
  finally:
    c.close()


def main():
  prepare()
  m = RecordedModel()
  vals = [m(20.0) for _ in range(40)]
  print(f"recorded outputs at 20 m/s: curvature {min(v[0] for v in vals):+.5f}..{max(v[0] for v in vals):+.5f} 1/m, "
        f"accel {min(v[1] for v in vals):+.2f}..{max(v[1] for v in vals):+.2f} m/s2")
  normal_driving()
  out_of_limits()
  if failures:
    print("FAILED: " + ", ".join(failures))
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())
