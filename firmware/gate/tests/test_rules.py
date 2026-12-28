#!/usr/bin/env python3
"""The panda behaviour gate.c rebuilds and the extra rules that only tighten it, one test per rule or edge."""
import unittest

import common as c
import cars
from common import ffi, frame

LIB = None          # GATE_CAR_TX_ENABLED=1
LIB_LOCKED = None   # built without the define, so the header's default applies


def setUpModule():
  global LIB, LIB_LOCKED
  LIB = c.build(car_tx=True, defines=c.NO_RELEASE)   # test_release.py has the release rules
  LIB_LOCKED = c.build(car_tx=None)


class Base(unittest.TestCase):
  def make(self, start_us=10 * c.SEC, lib=None, missing=0):
    g = c.Gate(lib or LIB, start_us, missing)
    g.tick()
    return g

  def assertSilent(self, g):
    st = g.status
    self.assertEqual((st.mode, st.silent, st.relay_intercept, st.controls_allowed), (c.SILENT, True, False, False))
    self.assertEqual((g.lib.th_silent(), g.lib.th_relay()), (True, False))

  def toyota(self, start_us=10 * c.SEC):
    """Engaged Toyota with a fresh heartbeat."""
    g = self.make(start_us)
    car, s = cars.Toyota(), cars.new_state()
    cars.engaged(g, car, s)
    self.assertTrue(g.status.controls_allowed)
    g.sent()
    g.events()
    return g, car, s


class TestBoot(Base):
  def test_init_is_silent(self):
    g = c.Gate(LIB)
    self.assertEqual(g.events(), "rS")  # relay released first, then listen-only
    self.assertSilent(g)
    st = g.status
    self.assertEqual((st.faults, st.link_stale, st.estop, st.locked, st.heartbeat_lost), (0, True, False, False, False))
    self.assertFalse(g.lib.th_bad_ctx())

  def test_incomplete_hal_refuses_everything(self):
    for missing in range(1, 7):
      with self.subTest(missing=missing):
        g = c.Gate(LIB, missing=missing)
        st = g.status
        self.assertEqual((st.faults, st.silent, st.relay_intercept), (c.F_INTERNAL, True, False))
        self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_FAULT)
        self.assertEqual(g.lib.gate_set_alternative_experience(1), c.ERR_FAULT)
        self.assertEqual(g.tx(frame(0x2E4, data=bytes(5))), c.TX_SILENT)
        g.hb(True)
        g.lib.gate_set_estop(True)
        g.rx(frame(0x100))
        g.tick()
        self.assertEqual(g.sent(), [])
        if missing not in (3, 5):
          self.assertFalse(g.lib.th_relay())
        if missing not in (4, 5):
          self.assertTrue(g.lib.th_silent())

  def test_calls_before_init(self):
    lib = c.load_fresh(LIB)
    self.assertEqual(lib.gate_set_mode(c.TOYOTA, 73), c.ERR_FAULT)
    self.assertEqual(lib.gate_can_tx(frame(0x2E4, data=bytes(5))), c.TX_SILENT)
    lib.gate_heartbeat(True, 0)
    lib.gate_on_can_rx(frame(0x100))
    lib.gate_tick()
    s = ffi.new("gate_status_t *")
    lib.gate_get_status(s)
    self.assertEqual((s.silent, s.controls_allowed, s.relay_intercept), (True, False, False))

  def test_init_clears_everything(self):
    g, _, _ = self.toyota()
    g.lib.th_corrupt_controls(0)
    g.lib.gate_set_estop(True)
    self.assertNotEqual(g.status.faults, 0)
    g.lib.th_init(20 * c.SEC, 0)
    g.at(20 * c.SEC)
    st = g.status
    self.assertEqual((st.faults, st.estop, st.mode, st.controls_allowed, st.uptime_s, st.tx_sent, st.ignition), (0, False, c.SILENT, False, 0, 0, False))


class TestLocked(Base):
  def test_car_modes_refused(self):
    for mode in (c.HONDA_NIDEC, c.TOYOTA, 4, 6, 8, 9, c.TESLA, 11, 13, 14, c.VW_MQB, 20, 23, c.HYUNDAI_CANFD, 33, 34):
      with self.subTest(mode=mode):
        g = self.make(lib=LIB_LOCKED)
        g.events()
        self.assertEqual(g.lib.gate_set_mode(mode, 0), c.ERR_LOCKED)
        self.assertSilent(g)
        self.assertNotIn("R", g.events())

  def test_locked_never_transmits_or_intercepts(self):
    g = self.make(lib=LIB_LOCKED)
    self.assertTrue(g.status.locked)
    for mode in list(range(0, 64)) + [255, 0xFFFF]:
      err = g.lib.gate_set_mode(mode, 0)
      self.assertEqual(err == c.OK, mode in (c.SILENT, c.NOOUTPUT), mode)
      g.hb(True)
      self.assertNotEqual(g.tx(frame(0x2E4, data=bytes(5))), c.SENT)
      g.rx(frame(0x100, bus=2))
      self.assertEqual(g.sent(), [])
      self.assertFalse(g.lib.th_relay())
    self.assertNotIn("R", g.events())

  def test_from_nooutput_to_car_mode_goes_silent(self):
    g = self.make(lib=LIB_LOCKED)
    self.assertEqual(g.lib.gate_set_mode(c.NOOUTPUT, 0), c.OK)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_LOCKED)
    self.assertSilent(g)


class TestModes(Base):
  def test_elm327_alloutput_and_unknown_never_selectable(self):
    for mode in (c.ELM327, c.ALLOUTPUT, c.BODY, 5, 99, c.MG, 21, 0xFFFF):
      for lib in (LIB, LIB_LOCKED):
        with self.subTest(mode=mode, locked=lib is LIB_LOCKED):
          g = self.make(lib=lib)
          err = g.set_mode(mode)
          if lib is LIB:
            self.assertEqual(err, c.ERR_MODE)
          else:
            self.assertIn(err, (c.ERR_MODE, c.ERR_LOCKED))
          if mode in (c.ELM327, c.ALLOUTPUT, c.BODY):
            self.assertEqual(err, c.ERR_MODE)
          self.assertSilent(g)
          self.assertEqual(g.tx(frame(0x7DF)), c.TX_SILENT)

  def test_refused_mode_leaves_car_mode_for_silent(self):
    for mode in (c.ELM327, c.ALLOUTPUT, 99):
      g, _, _ = self.toyota()
      self.assertEqual(g.lib.gate_set_mode(mode, 0), c.ERR_MODE)
      self.assertSilent(g)

  def test_car_and_nooutput_wiring(self):
    g = self.make()
    g.events()
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    self.assertEqual(g.events(), "SsR")     # controllers live before the relay takes over
    st = g.status
    self.assertEqual((st.mode, st.param, st.silent, st.relay_intercept, st.controls_allowed), (c.TOYOTA, 73, False, True, False))
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    self.assertEqual(g.events(), "SsR")     # queue flushed, relay never released
    self.assertEqual(g.lib.gate_set_mode(c.NOOUTPUT, 0), c.OK)
    self.assertEqual(g.events(), "rSs")     # relay released first
    st = g.status
    self.assertEqual((st.silent, st.relay_intercept), (False, False))
    self.assertEqual(g.tx(frame(0x2E4, data=bytes(5))), c.BLOCKED)
    g.rx(frame(0x100, bus=2))
    self.assertEqual(g.sent(), [])
    g.set_mode(c.TOYOTA, 73)
    g.events()
    self.assertEqual(g.lib.gate_set_mode(c.SILENT, 0), c.OK)
    self.assertEqual(g.events(), "rS")
    self.assertSilent(g)

  def test_mode_change_resets_state(self):
    g, car, s = self.toyota()
    g.rx(frame(0x100, bus=7))
    g.tx(frame(0x123))
    st = g.status
    self.assertEqual((st.rx_invalid, st.tx_blocked), (1, 1))
    g.lib.gate_set_mode(c.TOYOTA, 73)
    st = g.status
    self.assertEqual((st.controls_allowed, st.rx_invalid, st.tx_blocked), (False, 0, 0))
    self.assertEqual(g.tx(car.command(5, 1)), c.BLOCKED)

  def test_alternative_experience(self):
    g = self.make()
    self.assertEqual(g.lib.gate_set_alternative_experience(1), c.OK)
    for bad in (-1, 0x10000):
      self.assertEqual(g.lib.gate_set_alternative_experience(bad), c.ERR_MODE)
    g.set_mode(c.TOYOTA, 73)
    self.assertEqual(g.lib.gate_set_alternative_experience(16), c.ERR_MODE)
    self.assertEqual(g.status.alternative_experience, 1)   # persists into the car mode, as panda
    g.lib.gate_set_mode(c.NOOUTPUT, 0)
    self.assertEqual(g.lib.gate_set_alternative_experience(0), c.OK)
    self.assertEqual(g.status.alternative_experience, 0)


class TestHeartbeat(Base):
  def car_mode_after_one_hz(self, ignition: bool):
    """A car mode entered just after a 1 Hz pass, with one heartbeat to get it. Passes are at start + n seconds."""
    g = self.make()
    g.lib.gate_set_ignition_line(ignition)
    g.run(c.SEC + 10_000)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    return g

  def seconds_until_silent(self, g, limit=10):
    start = g.status.uptime_s
    while g.status.mode != c.SILENT and g.status.uptime_s - start < limit:
      g.run(10_000)
    return g.status.uptime_s - start

  def test_timeout_2s_without_ignition_5s_with(self):
    for ignition, seconds in ((False, 2), (True, 5)):
      with self.subTest(ignition=ignition):
        g = self.car_mode_after_one_hz(ignition)
        self.assertEqual(self.seconds_until_silent(g), seconds)
        self.assertSilent(g)
        self.assertTrue(g.status.heartbeat_lost)

  def test_heartbeat_restarts_the_count(self):
    g = self.car_mode_after_one_hz(True)
    for _ in range(20):
      g.run(c.SEC, heartbeat=None)
      g.hb(False)
      self.assertEqual(g.status.mode, c.TOYOTA)
    self.assertEqual(self.seconds_until_silent(g), 5)
    g.hb(False)
    self.assertFalse(g.status.heartbeat_lost)

  def test_can_ignition_gives_5s_and_expires(self):
    g = self.make()
    g.run(c.SEC + 10_000)
    g.set_mode(c.TOYOTA, 73)
    ign = frame(0x1F1, data=bytes([2, 0, 0, 0, 0, 0, 0, 0]))  # GM run
    for _ in range(8):
      g.rx(ign)
      g.run(c.SEC, heartbeat=False)
      self.assertTrue(g.status.ignition)
    start = g.status.uptime_s
    while g.status.mode != c.SILENT and g.status.uptime_s - start < 10:
      g.rx(ign)
      g.run(c.SEC)
    self.assertEqual(g.status.uptime_s - start, 5)
    g.run(4 * c.SEC)
    self.assertFalse(g.status.ignition)

  def test_nooutput_needs_heartbeat_too(self):
    g = self.make()
    g.run(c.SEC + 10_000)
    g.hb(False)
    g.lib.gate_set_mode(c.NOOUTPUT, 0)
    g.run(c.SEC, heartbeat=False)
    self.assertEqual(g.status.mode, c.NOOUTPUT)
    g.run(3 * c.SEC)
    self.assertSilent(g)
    self.assertFalse(g.status.heartbeat_lost)  # only a car mode reports it

  def test_entering_a_car_mode_does_not_restart_the_count(self):
    """panda restarts it. Here the timeout runs from the last heartbeat, not from the mode request."""
    g = self.make()
    g.run(20 * c.SEC + 800_000)
    g.hb()
    g.run(250_000)                      # a 1 Hz pass falls in between
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.OK)
    self.assertEqual(self.seconds_until_silent(g), 1)

  def test_not_engaged_heartbeat_ends_controls_after_3_passes(self):
    g, car, s = self.toyota()
    passes = []
    last = g.status.uptime_s

    def watch():
      nonlocal last
      if g.status.uptime_s != last:
        last = g.status.uptime_s
        passes.append(g.status.controls_allowed)
    for _ in range(40):
      for m in car.background(s):
        g.rx(m)
      g.run(100_000, heartbeat=False, every=watch)
    self.assertEqual(passes[:3], [True, True, False])
    self.assertEqual(g.status.mode, c.TOYOTA)

  def test_engaged_heartbeat_keeps_controls(self):
    g, car, s = self.toyota()
    cars.drive(g, car, s, 100, True)
    self.assertTrue(g.status.controls_allowed)


class TestStaleLink(Base):
  def engaged_at_last_heartbeat(self):
    g, car, s = self.toyota()
    g.hb(True)
    g.tick()
    return g, car, s, g.t

  def test_edge_for_every_entry_point(self):
    probes = {
      "status": lambda g, car: g.status,
      "tick": lambda g, car: g.tick(),
      "tx": lambda g, car: g.tx(car.command(0, 0)),
      "rx": lambda g, car: g.rx(frame(0x100)),
      "mode_query": lambda g, car: g.lib.gate_set_alternative_experience(0),
      "estop_release": lambda g, car: g.lib.gate_set_estop(False),
    }
    for name, probe in probes.items():
      for gap, allowed in ((c.STALE_US - 1, True), (c.STALE_US, False)):
        with self.subTest(entry=name, gap=gap):
          g, car, s, t = self.engaged_at_last_heartbeat()
          g.at(t + gap)
          probe(g, car)
          self.assertEqual(g.status.controls_allowed, allowed)
          self.assertEqual(g.status.link_stale, not allowed)

  def test_late_heartbeat_does_not_hide_the_gap(self):
    g, _, _, t = self.engaged_at_last_heartbeat()
    g.at(t + c.STALE_US + 1000)
    g.hb(True)
    self.assertFalse(g.status.controls_allowed)
    self.assertFalse(g.status.link_stale)

  def test_after_drop_relay_stays_and_only_inactive_commands_pass(self):
    g, car, s, _ = self.engaged_at_last_heartbeat()
    g.run(c.STALE_US + 10_000)
    st = g.status
    self.assertEqual((st.mode, st.relay_intercept, st.controls_allowed, st.faults), (c.TOYOTA, True, False, 0))
    g.sent()
    g.rx(frame(0x123, bus=2, data=b"\x01\x02"))
    self.assertEqual(g.sent(), [(0x123, 0, b"\x01\x02", False, False)])
    g.rx(frame(0x2E4, bus=2, data=bytes(5)))   # the stock camera's steering stays blocked
    self.assertEqual(g.sent(), [])
    self.assertEqual(g.tx(car.command(5, 1)), c.BLOCKED)
    self.assertEqual(g.tx(car.command(0, 0)), c.SENT)

  def test_new_heartbeat_does_not_reengage(self):
    g, car, s, _ = self.engaged_at_last_heartbeat()
    g.run(c.STALE_US + 10_000)
    cars.drive(g, car, s, 10, True)           # car still says cruise engaged
    self.assertFalse(g.status.controls_allowed)
    cars.drive(g, car, s, 2, False)
    cars.drive(g, car, s, 2, True)            # driver engages again
    self.assertTrue(g.status.controls_allowed)

  def test_engaging_without_a_fresh_heartbeat_is_undone(self):
    g = self.make()
    car, s = cars.Toyota(), cars.new_state()
    g.lib.gate_set_ignition_line(True)
    g.set_mode(car.mode, car.param)
    g.run(c.STALE_US)
    for cruise in (False, True):
      s["cruise"] = cruise
      for m in car.background(s):
        g.rx(m)
        self.assertFalse(g.status.controls_allowed)
      g.run(100_000)
    self.assertEqual(g.tx(car.command(5, 1)), c.BLOCKED)


class TestLateTick(Base):
  CALLS = {
    "tick": lambda g: g.tick(),
    "tx": lambda g: g.tx(frame(0x2E4, data=bytes(5))),
    "rx": lambda g: g.rx(frame(0x123, bus=2)),
    "heartbeat": lambda g: g.hb(True),
    "set_mode": lambda g: g.lib.gate_set_mode(c.NOOUTPUT, 0),
    "status": lambda g: g.status,
  }

  def test_edge(self):
    for name, call in self.CALLS.items():
      for gap, faults in ((c.LATE_US, 0), (c.LATE_US + 1, c.F_TICK)):
        with self.subTest(entry=name, gap=gap):
          g, _, _ = self.toyota()
          g.tick()
          g.advance(gap)
          call(g)
          self.assertEqual(g.status.faults, faults)
          if faults:
            self.assertSilent(g)
            self.assertEqual(g.sent(), [])

  def test_stalled_call_is_not_carried_out(self):
    g, car, _ = self.toyota()
    g.tick()
    g.advance(c.LATE_US + 1)
    self.assertEqual(g.tx(car.command(0, 0)), c.TX_SILENT)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_FAULT)

  def test_fault_latches_until_init(self):
    g = self.make()
    g.advance(c.LATE_US + 1)
    g.tick()
    g.run(5 * c.SEC, heartbeat=True)
    self.assertEqual(g.status.faults, c.F_TICK)
    for mode in (c.TOYOTA, c.NOOUTPUT, c.ELM327):
      self.assertEqual(g.lib.gate_set_mode(mode, 0), c.ERR_FAULT)
      self.assertSilent(g)
    self.assertEqual(g.lib.gate_set_mode(c.SILENT, 0), c.OK)
    g.lib.th_init(0, 0)
    g.at(0)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)


class TestWraparound(Base):
  WRAP = 1 << 32

  def test_everything_across_the_wrap(self):
    g = self.make(self.WRAP - 5 * c.SEC)
    car, s = cars.Toyota(), cars.new_state()
    cars.engaged(g, car, s)
    before = g.status.uptime_s
    cars.drive(g, car, s, 100, True)     # 10 s, well past the wrap
    self.assertGreater(g.t, self.WRAP)
    st = g.status
    self.assertEqual((st.faults, st.controls_allowed, st.link_stale, st.mode), (0, True, False, c.TOYOTA))
    self.assertEqual(st.uptime_s - before, 10)

  def test_edges_straddling_the_wrap(self):
    for gap, allowed in ((c.STALE_US - 1, True), (c.STALE_US, False)):
      g = self.make(self.WRAP - 5 * c.SEC)
      car, s = cars.Toyota(), cars.new_state()
      cars.engaged(g, car, s)
      cars.drive(g, car, s, (self.WRAP - 100_000 - g.t) // 100_000, True)   # RX checks must stay fresh on the way
      g.run(self.WRAP - 100_000 - g.t, heartbeat=True)
      self.assertTrue(g.status.controls_allowed)
      g.at(g.t + gap)
      self.assertGreater(g.t, self.WRAP)
      self.assertEqual((g.status.controls_allowed, g.status.faults), (allowed, 0))
    for gap, faults in ((c.LATE_US, 0), (c.LATE_US + 1, c.F_TICK)):
      g = self.make(self.WRAP - 100_000)
      g.advance(gap)
      g.tick()
      self.assertEqual(g.status.faults, faults)

  def test_heartbeat_timeout_across_the_wrap(self):
    g = self.make(self.WRAP - 2 * c.SEC)
    g.lib.gate_set_ignition_line(True)
    g.run(c.SEC + 10_000)
    g.set_mode(c.TOYOTA, 73)
    g.run(4 * c.SEC + 900_000)
    self.assertEqual(g.status.mode, c.TOYOTA)
    g.run(200_000)
    self.assertEqual(g.status.mode, c.SILENT)

  def test_stale_stays_stale_after_a_whole_period(self):
    g = self.make(0)
    g.hb(True)
    g.run(self.WRAP + 10_000, step=300_000)
    self.assertTrue(g.status.link_stale)
    self.assertEqual(g.status.faults, 0)


class TestEstop(Base):
  def test_press_release_reset(self):
    g, car, s = self.toyota()
    g.lib.gate_set_estop(True)
    self.assertEqual(g.events(), "rS")
    self.assertSilent(g)
    self.assertTrue(g.status.estop)
    self.assertEqual(g.tx(car.command(0, 0)), c.TX_SILENT)
    g.rx(frame(0x123, bus=2))
    self.assertEqual(g.sent(), [])
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_ESTOP)
    self.assertEqual(g.lib.gate_set_mode(c.NOOUTPUT, 0), c.ERR_ESTOP)
    self.assertEqual(g.lib.gate_set_mode(c.SILENT, 0), c.OK)
    self.assertTrue(g.status.estop)
    g.run(c.SEC, heartbeat=True)
    g.lib.gate_set_estop(False)
    self.assertTrue(g.status.estop)       # released is not enough
    self.assertSilent(g)
    self.assertEqual(g.lib.gate_set_mode(c.ELM327, 0), c.ERR_MODE)
    self.assertTrue(g.status.estop)       # nor is a refused mode
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.OK)
    st = g.status
    self.assertEqual((st.estop, st.mode, st.controls_allowed), (False, c.TOYOTA, False))

  def test_pressed_while_silent_latches(self):
    g = self.make()
    g.lib.gate_set_estop(True)
    g.lib.gate_set_estop(False)
    self.assertTrue(g.status.estop)
    g.lib.gate_set_mode(c.SILENT, 0)
    self.assertFalse(g.status.estop)


class TestFaults(Base):
  def test_relay_malfunction(self):
    g, car, s = self.toyota()
    g.rx(frame(0x2E4, bus=0, data=bytes(5)))   # the stock steering message on the car side: the relay is not open
    self.assertEqual(g.status.faults, c.F_RELAY)
    self.assertSilent(g)
    self.assertEqual(g.sent(), [])
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_FAULT)

  def test_no_relay_malfunction_during_switch_over(self):
    g = self.make()
    g.set_mode(c.TOYOTA, 73)
    g.rx(frame(0x2E4, bus=0, data=bytes(5)))
    self.assertEqual(g.status.faults, 0)

  def test_relay_malfunction_frame_is_not_forwarded(self):
    g, _, _ = self.toyota()
    g.rx(frame(0x2E4, bus=0, data=bytes(5)))
    self.assertEqual(g.sent(), [])

  def test_safety_redundancy(self):
    g, _, _ = self.toyota()
    g.lib.th_corrupt_redundant()
    g.run(c.SEC, heartbeat=True)
    self.assertEqual(g.status.faults, c.F_REDUNDANCY)
    self.assertSilent(g)

  def test_outside_writes_to_safety_state(self):
    corruptions = [lambda g: g.lib.th_corrupt_controls(0), lambda g: g.lib.th_corrupt_controls(1),
                   lambda g: g.lib.th_corrupt_mode(0, c.ALLOUTPUT), lambda g: g.lib.th_corrupt_mode(1, c.ELM327)]
    for i, corrupt in enumerate(corruptions):
      with self.subTest(corruption=i):
        g, car, _ = self.toyota()
        corrupt(g)
        self.assertEqual(g.tx(car.command(5, 1)), c.TX_SILENT)
        self.assertEqual(g.status.faults, c.F_INTERNAL)
        self.assertSilent(g)

  def test_controls_forged_while_disengaged(self):
    g = self.make()
    g.set_mode(c.TOYOTA, 73)
    g.hb(True)
    g.lib.th_corrupt_controls(0)
    g.lib.th_corrupt_controls(1)
    g.tick()
    self.assertEqual(g.status.faults, c.F_INTERNAL)
    self.assertFalse(g.status.controls_allowed)

  def test_faults_accumulate(self):
    g, _, _ = self.toyota()
    g.lib.th_corrupt_controls(0)
    g.tick()
    g.advance(c.LATE_US + 1)
    g.tick()
    self.assertEqual(g.status.faults, c.F_INTERNAL | c.F_TICK)


class TestFrames(Base):
  FD_LENGTHS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)

  def bad_frames(self):
    out = [frame(0x123, length=n) for n in (9, 12, 64, 65, 255)]
    out += [frame(0x123, fd=True, length=n) for n in range(256) if n not in self.FD_LENGTHS]
    out += [frame(0x123, bus=b) for b in (3, 4, 8, 255)]
    out += [frame(0x800, extended=False), frame(0x20000000, extended=True), frame(0xFFFFFFFF, extended=True)]
    return out

  def test_bad_frames_rejected(self):
    g, _, _ = self.toyota()
    before = g.status
    tx_blocked, rx_invalid = before.tx_blocked, before.rx_invalid
    bad = self.bad_frames()
    for f in bad:
      self.assertEqual(g.tx(f), c.BAD_FRAME, (f.addr, f.bus, f.len, f.fd))
      g.rx(f)
    self.assertEqual(g.lib.gate_can_tx(ffi.NULL), c.BAD_FRAME)
    g.lib.gate_on_can_rx(ffi.NULL)
    st = g.status
    self.assertEqual((st.tx_blocked - tx_blocked, st.rx_invalid - rx_invalid), (len(bad) + 1, len(bad) + 1))
    self.assertEqual((st.faults, st.controls_allowed), (0, True))
    self.assertEqual(g.sent(), [])

  def test_every_valid_length_is_forwarded_intact(self):
    g, _, _ = self.toyota()
    for n in self.FD_LENGTHS:
      data = bytes(range(n))
      g.rx(frame(0x123, bus=0, data=data, fd=True))
      self.assertEqual(g.sent(), [(0x123, 2, data, True, False)])
      self.assertNotEqual(g.tx(frame(0x123, data=data, fd=True)), c.BAD_FRAME)
    for f, expect in ((frame(0x1FFFFFFF, bus=2), (0x1FFFFFFF, 0, bytes(8), False, True)),
                      (frame(0x7FF, bus=2, extended=True), (0x7FF, 0, bytes(8), False, True))):
      g.rx(f)
      self.assertEqual(g.sent(), [expect])

  def test_tx_reaches_the_bus_unchanged(self):
    g, car, _ = self.toyota()
    msg = car.command(7, 1)
    self.assertEqual(g.tx(msg), c.SENT)
    f = c.from_packet(msg)
    self.assertEqual(g.sent(), [(f.addr, f.bus, bytes(f.data[0:f.len]), False, False)])
    self.assertEqual(g.status.tx_sent, 1)

  def test_queue_full(self):
    g, car, _ = self.toyota()
    g.lib.th_set_send_ok(False)
    self.assertEqual(g.tx(car.command(0, 0)), c.QUEUE_FULL)
    g.rx(frame(0x123, bus=2))
    self.assertEqual((g.status.tx_sent, g.status.faults), (0, 0))


class TestForwarding(Base):
  STOCK = (0x2E4, 0x191, 0x412, 0x343)   # Toyota's camera messages that openpilot replaces
  PROBES = [(0, 0x123), (2, 0x123), (1, 0x123)] + [(2, a) for a in (0x2E4, 0x191, 0x412, 0x343)] + [(0, 0x260)]

  def table(self, g):
    out = {}
    for bus, addr in self.PROBES:
      g.sent()
      g.rx(frame(addr, bus=bus))
      got = g.sent()
      self.assertLessEqual(len(got), 1)
      out[(bus, addr)] = got[0][1] if got else None
    return out

  def test_table(self):
    intercepting = {(0, 0x123): 2, (2, 0x123): 0, (1, 0x123): None, (0, 0x260): 2, **{(2, a): None for a in self.STOCK}}
    released = {k: None for k in self.PROBES}

    g, car, s = self.toyota()
    self.assertEqual(self.table(g), intercepting, "engaged")
    cars.drive(g, car, s, 2, False)
    self.assertEqual(self.table(g), intercepting, "disengaged")
    g.run(c.STALE_US + 10_000)
    self.assertTrue(g.status.link_stale)
    self.assertEqual(self.table(g), intercepting, "stale link")
    g.run(6 * c.SEC)
    self.assertEqual(self.table(g), released, "heartbeat lost")

    for mode in (c.SILENT, c.NOOUTPUT):
      g = self.make()
      g.lib.gate_set_mode(mode, 0)
      self.assertEqual(self.table(g), released, mode)

    g, _, _ = self.toyota()
    g.lib.gate_set_estop(True)
    self.assertEqual(self.table(g), released, "estop")
    g, _, _ = self.toyota()
    g.lib.th_corrupt_controls(0)
    self.assertEqual(self.table(g), released, "fault")


if __name__ == "__main__":
  unittest.main()
