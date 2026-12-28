#!/usr/bin/env python3
"""The gate against upstream's library called directly, with panda's main.c tick logic written again here in Python.

Three runs side by side on the same traffic and clock:
  gate    gate.c
  panda   upstream safety library + panda's mode, heartbeat and tick rules
  spec    panda, plus exactly the gate's extra rules (stale link, e-stop, faults, releases), stated independently of gate.c

identity: fresh heartbeat throughout, release rules built out. gate == panda on every decision.
strict:   heartbeat gaps, e-stop, stalls, relay faults, bad frames, silent buses, failing sends, a silent host, hardware that
          cannot intercept, joined wires. gate == spec, and controls in gate imply controls in panda.
"""
import collections
import random
import shutil
import subprocess
import tempfile
import unittest
import os

import common as c
import cars
from opendbc.safety.tests.libsafety import libsafety_py

libsafety_py.ffi.cdef("extern bool ignition_can;")

GATE_LIB = None
IDENTITY_LIB = None
REF_LIB = None
TOTALS = collections.Counter()


def setUpModule():
  global GATE_LIB, IDENTITY_LIB, REF_LIB
  GATE_LIB = c.build(car_tx=True)
  IDENTITY_LIB = c.build(car_tx=True, defines=c.NO_RELEASE)
  # upstream's own tree, not vendor/, release build (no ALLOW_DEBUG), the gate's host flags
  REF_LIB = c.BUILD / "libsafety_reference.so"
  flags = [f for f in c.host_flags() if f not in ("-Werror", "-Wstrict-prototypes")]
  subprocess.check_call(["cc", *flags, "-shared", "-Wl,-Bsymbolic", "-Wno-pointer-to-int-cast", f"-I{c.OPENDBC}",
                         str(c.OPENDBC / "opendbc/safety/tests/libsafety/safety.c"), "-o", str(REF_LIB)])


class Panda:
  def __init__(self, restart_count=True):
    self.restart_count = restart_count   # panda restarts the heartbeat count on a car mode, the gate does not
    self.relay = False
    self.reason = c.REL_NONE
    fd, path = tempfile.mkstemp(suffix=".so", dir=c.BUILD)
    os.close(fd)
    shutil.copyfile(REF_LIB, path)
    self.lib = libsafety_py.ffi.dlopen(path)
    os.unlink(path)
    self.mode = c.SILENT
    self.counter = 0
    self.ignition_line = False
    self.next_1hz = None
    self.lib.set_safety_hooks(c.SILENT, 0)

  def at(self, t):
    self.lib.set_timer(t & 0xFFFFFFFF)

  def set_mode(self, mode, param, reason=c.REL_HOST):
    self.lib.set_safety_hooks(mode, param)
    self.mode = mode
    car = mode not in (c.SILENT, c.NOOUTPUT, c.ELM327, c.ALLOUTPUT)
    if self.relay and not car:
      self.reason = reason
    self.relay = car
    if car and self.restart_count:
      self.counter = 0

  def heartbeat(self, engaged):
    self.counter = 0
    self.lib.safety_heartbeat(engaged)

  def forced_silent(self, reason):
    self.lib.safety_heartbeat(False)
    self.set_mode(c.SILENT, 0, reason)

  def tick(self, t):
    self.at(t)
    if t < self.next_1hz:
      return
    self.next_1hz += c.SEC
    started = self.ignition_line or self.lib.get_ignition_can()
    self.counter += 1
    self.lib.safety_heartbeat_check()
    if self.counter >= (5 if started else 2):
      self.lib.safety_heartbeat(False)
      if self.mode != c.SILENT:
        self.set_mode(c.SILENT, 0, c.REL_HEARTBEAT)
    if self.lib.ignition_can_cnt > 2:
      self.lib.ignition_can = False
    self.lib.ignition_can_cnt += 1
    self.lib.safety_tick()

  def rx(self, msg, t):
    self.at(t)
    dst = self.lib.safety_fwd_hook(msg[0].bus, msg[0].addr)
    self.lib.safety_rx_hook(msg)
    self.lib.ignition_can_hook(msg)
    return None if dst < 0 else dst

  def tx(self, msg, t):
    self.at(t)
    return bool(self.lib.safety_tx_hook(msg))

  @property
  def controls(self):
    return bool(self.lib.get_controls_allowed())

  def whitelist(self):
    cfg = self.lib.safety_a.setup.current_safety_config
    m = cfg.tx_msgs
    return [(m[i].addr, m[i].bus, m[i].len, bool(m[i].check_relay)) for i in range(cfg.tx_msgs_len)]


class Run:
  def __init__(self, test, car_cls, seed, strict):
    self.test, self.strict, self.seed = test, strict, seed
    self.rng = random.Random(f"{car_cls.name}/{seed}/{strict}")
    self.car = car_cls()
    self.step_size = {"toyota": 15, "honda_nidec": 500, "hyundai_canfd": 2, "tesla": 0.25, "vw_mqb": 4}[car_cls.name]
    self.g = c.Gate(GATE_LIB if strict else IDENTITY_LIB, start_us=c.SEC * (100 + seed))
    self.panda, self.spec = Panda(), Panda(restart_count=False)
    # what the release rules look at, while the relay intercepts
    self.rx_at, self.host_at, self.fail_run = [0, 0], 0, [0, 0, 0]
    self.refused_at = None
    self.quiet_until = {0: 0, 2: 0}   # nothing arrives on that bus
    self.host_off_until = 0
    self.refused_only_until = 0   # the host sends only what the mode refuses
    self.cannot_until = 0
    self.fail_mask, self.fail_until = 0, 0
    for p in (self.panda, self.spec):
      p.next_1hz = self.g.t
    self.s = cars.new_state()
    self.last_heartbeat = None
    self.last_cmd = 0.0
    self.diverged = False          # the spec or the gate has dropped something panda has not, in this mode session
    self.faulted = False
    self.estop = False
    self.was_engaged = False
    self.heartbeat_off_until = 0
    self.refuse_until = 0          # the host reports "not engaged" for a while, as when openpilot refuses
    self.can_ignition_until = 0
    self.stats = collections.Counter()
    self.log = collections.deque(maxlen=12)
    self.tick()
    self.alternative_experience([0, 8, 16, 24][seed % 4])   # openpilot's ALTERNATIVE_EXPERIENCE bits
    self.ignition(True)
    self.heartbeat(False)
    self.set_mode()

  # ***** events *****
  def release_rules(self):
    if not (self.strict and self.spec.relay):
      return
    t = self.g.t
    if t - self.rx_at[0] >= c.BUS_QUIET_US or t - self.rx_at[1] >= c.BUS_QUIET_US:
      self.release(c.REL_BUS_QUIET)
    else:
      if self.refused_at is not None and t - self.refused_at >= c.HOST_QUIET_US:
        self.refused_at = None
      if t - self.host_at >= c.HOST_QUIET_US and (self.refused_at is None or t - self.host_at >= c.HOST_REFUSED_US):
        self.release(c.REL_HOST_QUIET)

  def release(self, reason):
    self.spec.forced_silent(reason)
    self.diverged = True
    self.stats[f"released, reason {reason}"] += 1

  def stale_rule(self):
    self.release_rules()
    if self.last_heartbeat is None or self.g.t - self.last_heartbeat >= c.STALE_US:
      if self.spec.controls:
        self.spec.lib.set_controls_allowed(False)
        self.diverged = True
        self.stats["stale drops"] += 1

  def check(self, what):
    self.log.append((self.g.t, what))
    st = self.g.status
    ctx = f"{self.car.name} seed={self.seed} strict={self.strict} recent={list(self.log)}"
    ref = self.spec if self.strict else self.panda
    if self.was_engaged and not st.controls_allowed:
      self.stats["disengaged by " + what.split()[0]] += 1
    self.was_engaged = st.controls_allowed
    self.test.assertEqual(st.controls_allowed, ref.controls, f"controls_allowed {ctx}")
    self.test.assertEqual(st.mode, ref.mode, f"mode {ctx}")
    self.test.assertEqual(st.release_reason, ref.reason, f"release reason {ctx}")
    self.test.assertEqual(st.relay_intercept, ref.relay, f"relay {ctx}")
    if st.controls_allowed:
      self.test.assertTrue(self.panda.controls, f"gate engaged, panda not: {ctx}")
    else:
      self.stats["checks without controls"] += 1
    self.stats["checks with controls" if st.controls_allowed else "checks"] += 1
    if not self.faulted:                      # after a stall the 1 Hz counts differ, and the gate is SILENT for good anyway
      self.test.assertEqual(st.ignition, self.panda.ignition_line or bool(ref.lib.get_ignition_can()), f"ignition {ctx}")
    if self.panda.mode != c.SILENT and st.mode == c.SILENT:
      self.test.assertTrue(self.strict and (self.faulted or self.spec.mode == c.SILENT), f"gate dropped to SILENT alone: {ctx}")

  def set_mode(self):
    self.stale_rule()
    err = self.g.lib.gate_set_mode(self.car.mode, self.car.param)
    if self.faulted:
      self.test.assertEqual(err, c.ERR_FAULT)
      return
    if self.estop:
      self.test.assertEqual(err, c.ERR_ESTOP)
      return
    if self.cannot_until:             # the platform answers no until platform_trouble says otherwise
      self.test.assertEqual(err, c.ERR_HARDWARE)
      self.release(c.REL_HARDWARE)
      return
    if self.strict and (self.last_heartbeat is None or self.g.t - self.last_heartbeat >= c.STALE_US):
      self.test.assertEqual(err, c.ERR_HEARTBEAT)
      self.release(c.REL_HEARTBEAT)
      self.stats["refused without heartbeat"] += 1
      return
    self.test.assertEqual(err, c.OK)
    if not self.spec.relay:
      self.rx_at, self.host_at, self.fail_run = [self.g.t, self.g.t], self.g.t, [0, 0, 0]
      self.refused_at = None
      self.closed_at = self.g.t
    for p in (self.panda, self.spec):
      p.at(self.g.t)
      p.set_mode(self.car.mode, self.car.param)
    self.diverged = False
    self.last_cmd = 0.0
    self.stale_rule()
    self.check("set_mode")

  def alternative_experience(self, v):
    self.test.assertEqual(self.g.lib.gate_set_alternative_experience(v), c.OK)
    for p in (self.panda, self.spec):
      p.lib.set_alternative_experience(v)

  def ignition(self, on):
    self.g.lib.gate_set_ignition_line(on)
    self.panda.ignition_line = self.spec.ignition_line = on

  def tick(self):
    self.stale_rule()
    self.g.tick()
    if self.spec.relay and self.cannot_until:
      self.release(c.REL_HARDWARE)
    if self.panda.next_1hz is not None:
      self.panda.tick(self.g.t)
      self.spec.tick(self.g.t)
      self.stale_rule()
      self.check("tick")
      self.test.assertEqual(self.g.status.rx_checks_invalid, bool((self.spec if self.strict else self.panda).lib.safety_a.state.safety_rx_checks_invalid))

  def heartbeat(self, engaged):
    self.stale_rule()                       # a gap that ends now still counts
    self.g.hb(engaged)
    for p in (self.panda, self.spec):
      p.at(self.g.t)
      p.heartbeat(engaged)
    self.last_heartbeat = self.g.t
    self.check(f"heartbeat {engaged}")

  def rx(self, msg):
    bus = msg[0].bus
    if self.g.t < self.quiet_until.get(bus, 0):
      return
    self.stale_rule()
    if bus != 1:
      self.rx_at[bus // 2] = self.g.t
    self.g.sent()
    self.g.rx(msg)
    out = self.g.sent()
    panda_dst = self.panda.rx(msg, self.g.t)
    spec_dst = self.spec.rx(msg, self.g.t)
    if spec_dst is not None and (self.fail_mask >> spec_dst) & 1:
      self.fail_run[spec_dst] += 1
      self.stats["forwards failed"] += 1
      if self.spec.relay and self.fail_run[spec_dst] >= c.FWD_FAIL_MAX:
        self.release(c.REL_FWD_FAIL)
      spec_dst = panda_dst = None
    elif spec_dst is not None:
      self.fail_run[spec_dst] = 0
    self.stale_rule()
    dst = out[0][1] if out else None
    self.test.assertEqual(dst, spec_dst if self.strict else panda_dst, f"forwarding {hex(msg[0].addr)} bus {msg[0].bus}")
    if dst is not None:
      self.test.assertEqual(dst, panda_dst)
      f = c.from_packet(msg)
      self.test.assertEqual(out, [(f.addr, dst, bytes(f.data[0:f.len]), bool(f.fd), bool(f.extended))])
      self.stats["forwarded"] += 1
    elif panda_dst is not None:
      self.stats["not forwarded where panda would"] += 1
    self.check(f"rx {hex(msg[0].addr)}/{msg[0].bus}")

  def tx(self, msg) -> bool:
    self.stale_rule()
    self.g.sent()
    code = self.g.tx(msg)
    self.test.assertIn(code, (c.SENT, c.BLOCKED, c.TX_SILENT, c.QUEUE_FULL))
    sent = code == c.SENT
    panda_ok = self.panda.tx(msg, self.g.t)
    spec_ok = self.spec.tx(msg, self.g.t)
    if code == c.QUEUE_FULL:          # the safety code passed it, the platform could not queue it
      self.test.assertTrue(spec_ok and (self.fail_mask >> msg[0].bus) & 1)
      spec_ok = panda_ok = False
    self.test.assertEqual(sent, spec_ok if self.strict else panda_ok,
                          f"tx {hex(msg[0].addr)} {self.car.name} seed={self.seed} strict={self.strict} recent={list(self.log)}")
    if sent:
      self.host_at = self.g.t
    elif code == c.BLOCKED and self.spec.relay:
      f = c.from_packet(msg)
      listed = [(a, b, n, replaced) for a, b, n, replaced in self.spec.whitelist() if (a, b, n) == (f.addr, f.bus, f.len)]
      if listed:
        a, b, _, replaced = listed[0]
        if replaced and b == 0 and self.spec.lib.safety_fwd_hook(2, a) == 0:
          self.host_at = self.g.t
          self.stats["refused, camera has it"] += 1
        else:
          self.refused_at = self.g.t
          self.stats["refused, put off"] += 1
    self.test.assertEqual(len(self.g.sent()), int(sent))
    nonzero = any(msg[0].data[0:8])
    self.stats["tx allowed" if sent else "tx blocked"] += 1
    if sent and nonzero and self.g.status.controls_allowed:
      self.stats["tx allowed while engaged"] += 1
    if sent and not panda_ok:
      # only possible through rate limit state after a drop: the gate ramps from zero, panda from its last command
      self.test.assertTrue(self.diverged, "gate allowed what panda blocked without any extra rule having acted")
      self.stats["allowed after a drop, panda would block"] += 1
    if panda_ok and not sent:
      self.stats["blocked where panda would allow"] += 1
    self.check("tx")
    return sent

  # ***** traffic *****
  def command(self):
    r = self.rng
    jump = r.random()
    if jump < 0.04:
      value = r.uniform(-1.5, 1.5) * self.car.cmd_range
    elif jump < 0.10:
      value = 0.0
    else:
      value = self.last_cmd + r.uniform(-1, 1) * self.step_size
    value = max(-self.car.cmd_range, min(self.car.cmd_range, value))
    if self.car.name != "tesla":
      value = round(value)
    req = 0 if (value == 0 and r.random() < 0.5) else int(r.random() > 0.02)
    sent = self.tx(self.car.command(value, req))
    self.last_cmd = value if sent and req else 0.0
    s = self.s
    s["torque_meas"] = int(self.last_cmd) if self.car.name == "toyota" else 0
    s["angle"] = float(self.last_cmd) if self.car.name == "tesla" else 0.0

  def raw(self):
    r = self.rng
    white = self.spec.whitelist() or self.panda.whitelist()
    lengths = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64)
    if white and r.random() < 0.6:
      addr, bus, length, _ = r.choice(white)
    else:
      addr, bus, length = r.choice([r.randrange(0x800), r.randrange(0x800, 0x20000000)]), r.randrange(3), r.choice(lengths)
    data = bytes(r.getrandbits(8) if r.random() < 0.5 else 0 for _ in range(length))
    msg = libsafety_py.make_CANPacket(addr, bus, data)
    if r.random() < 0.5:
      if self.g.t >= self.host_off_until:   # a silent host is silent here too
        self.tx(msg)
    elif not any(relay and addr == a and bus == b for a, b, _, relay in white):
      self.rx(msg)

  def passthrough(self):
    """Traffic that belongs to neither side's logic, so that forwarding is exercised on every car."""
    r = self.rng
    addr = r.choice([0x100, 0x3F0, 0x5A5, 0x18DAF110])
    msg = libsafety_py.make_CANPacket(addr, r.choice([0, 1, 2]), bytes(r.getrandbits(8) for _ in range(r.choice([1, 8, 8, 24]))))
    self.rx(msg)

  def driver(self, k):
    r, s = self.rng, self.s
    if k % 100 == 50 or r.random() < 0.004 or (not self.panda.controls and r.random() < 0.03):
      on = not s["cruise"] if r.random() < 0.3 else True
      if on and not s["cruise"]:
        for msg in self.car.engage():
          self.rx(msg)
      elif on and r.random() < 0.6:           # driver presses again: off, then on
        s["cruise"] = False
        for msg in self.car.background(s):
          self.rx(msg)
        for msg in self.car.engage():
          self.rx(msg)
      s["cruise"] = on
    if self.car.name == "tesla" and r.random() < 0.003:   # Autopark: the camera drives and every host frame is refused
      s["autopark"] = 0 if s.get("autopark") else 3
      if s["autopark"]:
        s["cruise"] = False
    if r.random() < 0.004:
      s["brake"] = True
    elif s["brake"] and r.random() < 0.2:
      s["brake"] = False
    if r.random() < 0.004:
      s["gas"] = True
    elif s["gas"] and r.random() < 0.2:
      s["gas"] = False
    if r.random() < 0.01:
      s["speed"] = r.choice([0.0, 3.0, 10.0, 20.0, 35.0])
    s["torque_driver"] = r.choice([0] * 30 + [50, -50, 400])

  def faults_and_gaps(self, k):
    r = self.rng
    if r.random() < 0.006:
      self.heartbeat_off_until = self.g.t + r.choice([50_000, 280_000, 320_000, 900_000, 2_500_000, 6_000_000])
    if self.faulted:
      return
    if r.random() < 0.0015:
      self.estop = True
      self.stale_rule()
      self.g.lib.gate_set_estop(True)
      self.spec.forced_silent(c.REL_ESTOP)
      self.last_heartbeat = None
      self.diverged = True
      self.stats["e-stops"] += 1
      self.check("estop")
    elif self.estop and r.random() < 0.05:
      self.estop = False
      self.g.lib.gate_set_estop(False)
    if not self.estop and self.g.status.mode == c.SILENT and r.random() < 0.05:
      self.set_mode()
    if r.random() < 0.003:
      for f in (c.frame(0x123, length=33), c.frame(0x123, bus=5)):
        self.test.assertEqual(self.g.tx(f), c.BAD_FRAME)
        self.g.rx(f)
      self.stale_rule()
      self.check("bad frames")
    if k > 1500 and r.random() < 0.0008:
      if r.random() < 0.5:
        self.g.advance(c.LATE_US + 1 + r.randrange(c.SEC))
        self.spec.forced_silent(c.REL_FAULT)
        self.stale_rule()
        self.faulted = True
        self.stats["late ticks"] += 1
        self.g.tick()
        for p in (self.panda, self.spec):     # panda keeps running, only its 1 Hz schedule is brought up to date
          while p.next_1hz <= self.g.t:
            p.tick(p.next_1hz)
        self.stale_rule()
        self.check("stall")
      else:
        relay = [(a, b) for a, b, _, chk in self.spec.whitelist() if chk and b == 0]
        if relay and self.spec.lib.safety_a.state.safety_mode_cnt > 1:
          msg = libsafety_py.make_CANPacket(relay[0][0], 0, bytes(8))
          self.stale_rule()
          self.g.sent()
          self.g.rx(msg)
          self.test.assertEqual(self.g.sent(), [])
          self.panda.rx(msg, self.g.t)
          self.spec.forced_silent(c.REL_FAULT)
          self.faulted = True
          self.diverged = True
          self.stats["relay faults"] += 1
          self.check("relay fault")

  def platform_trouble(self, k):
    r, t = self.rng, self.g.t
    lib = self.g.lib
    if self.fail_mask and t >= self.fail_until:
      self.fail_mask = 0
      lib.th_set_fail_mask(0)
    if self.cannot_until and t >= self.cannot_until:
      self.cannot_until = 0
      lib.th_set_intercept(1)
    if self.faulted:
      return
    if r.random() < 0.003:
      self.quiet_until[r.choice([0, 2])] = t + r.choice([300_000, 700_000])
    if r.random() < 0.006:
      self.host_off_until = t + r.choice([600_000, 1_500_000, 3_000_000])
    if r.random() < 0.0006:
      self.refused_only_until = t + r.choice([900_000, 3_000_000, 7_000_000])
    if r.random() < 0.003:
      self.fail_mask, self.fail_until = r.choice([1, 4]), t + r.choice([60_000, 600_000])
      lib.th_set_fail_mask(self.fail_mask)
    if r.random() < 0.0015:
      self.cannot_until = t + 200_000
      lib.th_set_intercept(0)
    # both sides busy: the car's other traffic and the camera's
    for bus in (0, 2):
      self.rx(libsafety_py.make_CANPacket(0x6A0 + bus, bus, k.to_bytes(4, "little") + bytes([bus, 0, 0, 0])))
    if k > 1000 and self.spec.relay and r.random() < 0.001 and t >= max(self.quiet_until[0], self.quiet_until[2]) and not self.fail_mask:
      self.joined_wires(k)

  def joined_wires(self, k):
    self.stale_rule()
    if not self.spec.relay or self.g.t - self.closed_at < c.GRACE_US:
      return
    for i in range(c.ECHO_COUNT):
      data = k.to_bytes(4, "little") + bytes([i, 0x5A])
      for bus in (0, 2):
        msg = libsafety_py.make_CANPacket(0x6B0 + i % 3, bus, data)
        if i == c.ECHO_COUNT - 1 and bus == 2:
          self.g.sent()
          self.g.rx(msg)
          self.test.assertEqual(self.g.sent(), [])
          self.panda.rx(msg, self.g.t)
          self.spec.rx(msg, self.g.t)
          self.spec.forced_silent(c.REL_FAULT)
          self.faulted = self.diverged = True
          self.stats["joined wires"] += 1
          self.check("joined")
        else:
          self.rx(msg)

  def go(self, steps):
    for k in range(steps):
      self.g.advance(10_000)
      self.tick()
      if self.strict:
        self.faults_and_gaps(k)
        self.platform_trouble(k)
      if k % 3 == 0 and self.g.t >= self.heartbeat_off_until:
        if self.rng.random() < 0.0015:
          self.refuse_until = self.g.t + self.rng.choice([1, 4, 6]) * c.SEC
        engaged = self.panda.controls and self.g.t >= self.refuse_until and self.rng.random() > 0.03
        self.heartbeat(engaged)
      if self.rng.random() < 0.0008:
        self.ignition(self.rng.random() < 0.7)
      # ignition seen on CAN only (GM's message), which decides between the 2 s and 5 s timeouts when there is no line
      if self.rng.random() < 0.002:
        self.can_ignition_until = self.g.t + 8 * c.SEC
        self.ignition(False)
        if self.strict:                       # a gap, to meet the timeout while only CAN says ignition is on
          self.heartbeat_off_until = self.g.t + self.rng.choice([1, 3, 6]) * c.SEC
      if k % 20 == 5 and self.g.t < self.can_ignition_until:
        self.rx(libsafety_py.make_CANPacket(0x1F1, 0, bytes([2, 0, 0, 0, 0, 0, 0, 0])))
      self.driver(k)
      if k % 10 == 0:
        for msg in self.car.background(self.s):
          self.rx(msg)
      if k % 7 == 0:
        for msg in self.car.extra(self.rng, self.s):
          self.rx(msg)
      if k % 4 == 1:
        self.passthrough()
      if self.strict and self.g.t < self.refused_only_until:
        self.tx(self.car.command(self.car.cmd_range, 1))   # full deflection at once: refused
      elif self.g.t >= self.host_off_until:
        self.command()
      if self.rng.random() < 0.08:
        self.raw()
      # a car that dropped out of the mode (heartbeat timeout) is brought back, as the host would
      if not self.strict and self.g.status.mode == c.SILENT:
        self.ignition(True)
        self.set_mode()
    TOTALS.update({(self.car.name, "strict" if self.strict else "identity", key): v for key, v in self.stats.items()})
    return self.stats


class TestDifferential(unittest.TestCase):
  SEEDS = range(int(os.environ.get("DIFF_SEEDS", "8")))
  STEPS = int(os.environ.get("DIFF_STEPS", "4000"))

  def run_car(self, car_cls, strict):
    total = collections.Counter()
    for seed in self.SEEDS:
      total += Run(self, car_cls, seed, strict).go(self.STEPS)
    print(f"\n  {car_cls.name:14s} {'strict  ' if strict else 'identity'} " +
          ", ".join(f"{k}={total[k]}" for k in sorted(total) if k not in ("checks", "checks without controls")), flush=True)
    # the comparison means nothing unless both outcomes happened often, with controls on
    self.assertGreater(total["tx allowed while engaged"], 100)
    self.assertGreater(total["tx blocked"], 500)
    self.assertGreater(total["checks with controls"], 1000)
    self.assertGreater(total["forwarded"], 100)
    if strict:
      for key in ("stale drops", "e-stops", "blocked where panda would allow", "forwards failed", "refused without heartbeat"):
        self.assertGreater(total[key], 0, key)
      self.assertGreater(total["refused, put off"], 0)
      if car_cls.name == "tesla":
        self.assertGreater(total["refused, camera has it"], 0)
      for reason in (c.REL_HEARTBEAT, c.REL_HARDWARE, c.REL_BUS_QUIET, c.REL_FWD_FAIL, c.REL_HOST_QUIET):
        self.assertGreater(total[f"released, reason {reason}"], 0, f"reason {reason}")


def _add(car_cls):
  setattr(TestDifferential, f"test_{car_cls.name}_identity", lambda self: self.run_car(car_cls, False))
  setattr(TestDifferential, f"test_{car_cls.name}_strict", lambda self: self.run_car(car_cls, True))


for _car in cars.CARS:
  _add(_car)

if __name__ == "__main__":
  unittest.main()
