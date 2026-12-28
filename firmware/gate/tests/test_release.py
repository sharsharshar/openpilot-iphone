#!/usr/bin/env python3
"""The rules that release the relay, one test per rule or edge: the platform's can_intercept, silent buses, failed
forwards, a silent host, joined wires, the age of a heartbeat, and the reason that is recorded."""
import unittest

import cars
import common as c
from common import frame

LIB = None


def setUpModule():
  global LIB
  LIB = c.build(car_tx=True)


class Base(unittest.TestCase):
  def make(self, start_us=10 * c.SEC, lib=None, missing=0):
    g = c.Gate(lib or LIB, start_us, missing)
    g.tick()
    return g

  def closed(self, start_us=10 * c.SEC, lib=None):
    """Toyota mode, relay closed at g.t, nothing received and nothing sent yet."""
    g = self.make(start_us, lib)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    g.events()
    g.car, g.n = cars.Toyota(), 0
    return g

  def step(self, g, us=10_000, bus0=True, bus2=True, host=True, heartbeat=True):
    """Time passes, then whatever is alive speaks: different traffic on the two sides, an inactive command, a tick."""
    g.advance(us)
    g.n += 1
    if heartbeat:
      g.hb()
    for bus, alive in ((0, bus0), (2, bus2)):
      if alive:
        g.rx(frame(0x100 + bus, bus, bytes([g.n & 0xFF] * 8)))
    if host:
      g.tx(g.car.command(0, 0))
    g.tick()

  def alive(self, g, us, **kw):
    for _ in range(us // 10_000):
      self.step(g, **kw)

  def assertIntercepting(self, g):
    st = g.status
    self.assertEqual((st.mode, st.silent, st.relay_intercept, st.faults), (c.TOYOTA, False, True, 0))
    self.assertTrue(g.lib.th_relay())

  def assertReleased(self, g, reason, faults=0):
    st = g.status
    self.assertEqual((st.mode, st.silent, st.relay_intercept, st.controls_allowed, st.faults), (c.SILENT, True, False, False, faults))
    self.assertEqual((g.lib.th_silent(), g.lib.th_relay(), st.release_reason), (True, False, reason))


class TestCanIntercept(Base):
  def test_missing_callback_is_an_internal_fault(self):
    g = c.Gate(LIB, missing=6)
    self.assertEqual(g.status.faults, c.F_INTERNAL)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.ERR_FAULT)
    self.assertFalse(g.lib.th_relay())

  def test_refused_at_once_without_a_fault(self):
    g = self.make()
    g.lib.th_set_intercept(0)
    g.events()
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.ERR_HARDWARE)
    st = g.status
    self.assertEqual((st.mode, st.silent, st.relay_intercept, st.faults, st.release_reason), (c.SILENT, True, False, 0, c.REL_NONE))
    events = g.events()
    self.assertNotIn("R", events)
    self.assertNotIn("s", events)   # never left listen-only
    self.assertEqual(g.lib.gate_set_mode(c.NOOUTPUT, 0), c.OK)
    g.lib.th_set_intercept(1)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)

  def test_asked_again_before_the_relay_closes(self):
    g = self.make()
    g.lib.th_set_intercept(2)   # yes while silent, no once the controllers were opened
    g.events()
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.ERR_HARDWARE)
    events = g.events()
    self.assertNotIn("R", events)
    self.assertIn("s", events)
    st = g.status
    self.assertEqual((st.mode, st.silent, st.relay_intercept, st.faults), (c.SILENT, True, False, 0))

  def test_no_at_a_new_mode_request_releases(self):
    for answer in (0, 2):
      g = self.closed()
      g.lib.th_set_intercept(answer)
      self.assertEqual(g.set_mode(c.TOYOTA, 73), c.ERR_HARDWARE)
      self.assertReleased(g, c.REL_HARDWARE)

  def test_no_on_a_tick_releases_at_once(self):
    g = self.closed()
    self.alive(g, 100_000)
    g.lib.th_set_intercept(0)
    g.advance(1000)
    g.tick()
    self.assertReleased(g, c.REL_HARDWARE)
    g.lib.th_set_intercept(1)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)   # not latched


class TestBusQuiet(Base):
  def test_each_side_and_the_edge(self):
    for quiet in ("bus0", "bus2"):
      with self.subTest(quiet=quiet):
        g = self.closed()
        self.alive(g, 2 * c.SEC)
        last = g.t                  # the quiet side spoke here for the last time
        self.alive(g, c.BUS_QUIET_US - 10_000, **{quiet: False})
        g.at(last + c.BUS_QUIET_US - 1)
        self.assertIntercepting(g)
        g.advance(1)
        self.assertReleased(g, c.REL_BUS_QUIET)

  def test_clock_starts_when_the_relay_closes(self):
    g = self.make()
    g.rx(frame(0x100, 0))
    g.run(5 * c.SEC)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    t = g.t
    g.run(c.BUS_QUIET_US - 10_000, heartbeat=False)
    g.at(t + c.BUS_QUIET_US - 1)
    self.assertTrue(g.status.relay_intercept)
    g.advance(1)
    self.assertReleased(g, c.REL_BUS_QUIET)

  def test_bus_1_and_bad_frames_do_not_count(self):
    g = self.closed()
    t = g.t
    for _ in range(49):
      g.advance(10_000)
      g.hb()
      g.rx(frame(0x100, 0))
      g.rx(frame(0x100, 1))
      g.rx(frame(0x100, 2, length=9))
      g.tick()
    g.at(t + c.BUS_QUIET_US)
    self.assertReleased(g, c.REL_BUS_QUIET)

  def test_setting_the_same_mode_does_not_restart_the_clock(self):
    g = self.closed()
    t = g.t
    for i in range(1, 50):
      g.at(t + i * 10_000)
      self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
      g.tick()
    g.at(t + c.BUS_QUIET_US)
    self.assertReleased(g, c.REL_BUS_QUIET)

  def test_across_the_timer_wrap(self):
    g = self.closed((1 << 32) - c.SEC)
    self.alive(g, 3 * c.SEC)
    self.assertIntercepting(g)


class TestForwardFailure(Base):
  def forward(self, g, bus, n=1):
    for _ in range(n):
      g.rx(frame(0x123, bus, bytes([g.n & 0xFF, 1])))
      g.n += 1

  def test_count_and_reset_on_success(self):
    g = self.closed()
    g.lib.th_set_send_ok(False)
    self.forward(g, 2, c.FWD_FAIL_MAX - 1)
    self.assertIntercepting(g)
    g.lib.th_set_send_ok(True)
    self.forward(g, 2)
    g.lib.th_set_send_ok(False)
    self.forward(g, 2, c.FWD_FAIL_MAX - 1)
    self.assertIntercepting(g)
    self.forward(g, 2)
    self.assertReleased(g, c.REL_FWD_FAIL)
    self.assertEqual(g.status.fwd_failed, 2 * c.FWD_FAIL_MAX - 1)

  def test_one_direction_working_does_not_hide_the_other(self):
    for bad in (0, 2):
      with self.subTest(bad=bad):
        g = self.closed()
        g.lib.th_set_fail_mask(1 << bad)
        for i in range(c.FWD_FAIL_MAX):
          self.assertTrue(g.status.relay_intercept, i)
          self.forward(g, bad)          # succeeds, towards the other side
          self.forward(g, 2 - bad)      # fails
        self.assertReleased(g, c.REL_FWD_FAIL)

  def test_count_restarts_when_the_relay_closes_again_and_the_total_stays(self):
    g = self.closed()
    g.lib.th_set_send_ok(False)
    self.forward(g, 0, c.FWD_FAIL_MAX - 1)
    g.lib.gate_set_mode(c.SILENT, 0)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    self.forward(g, 0, c.FWD_FAIL_MAX - 1)
    self.assertIntercepting(g)
    self.assertEqual(g.status.fwd_failed, 2 * c.FWD_FAIL_MAX - 2)


class TestHostQuiet(Base):
  def test_edge_from_the_close_and_from_the_last_accepted_frame(self):
    for sends in (0, 30):
      with self.subTest(sends=sends):
        g = self.closed()
        self.alive(g, sends * 10_000)
        last = g.t
        self.alive(g, c.HOST_QUIET_US - 10_000, host=False)
        g.at(last + c.HOST_QUIET_US - 1)
        self.assertIntercepting(g)
        g.advance(1)
        self.assertReleased(g, c.REL_HOST_QUIET)
        self.assertFalse(g.status.heartbeat_lost)

  def test_blocked_and_unqueued_frames_do_not_count(self):
    for case in ("blocked", "queue full"):
      with self.subTest(case=case):
        g = self.closed()
        t = g.t
        for _ in range(99):
          self.step(g, host=False)
          if case == "blocked":
            self.assertEqual(g.tx(frame(0x123)), c.BLOCKED)
          else:
            g.lib.th_set_fail_mask(1)
            self.assertEqual(g.tx(g.car.command(0, 0)), c.QUEUE_FULL)
            g.lib.th_set_fail_mask(0)
        g.at(t + c.HOST_QUIET_US)
        self.assertReleased(g, c.REL_HOST_QUIET)

  def test_next_call_after_the_limit_is_not_carried_out(self):
    g = self.closed()
    self.alive(g, c.HOST_QUIET_US - 10_000, host=False)
    g.advance(10_000)
    self.assertEqual(g.tx(g.car.command(0, 0)), c.TX_SILENT)
    self.assertReleased(g, c.REL_HOST_QUIET)

  def test_setting_the_same_mode_does_not_restart_the_clock(self):
    g = self.closed()
    for _ in range(99):
      self.step(g, host=False)
      self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    self.step(g, host=False)
    self.assertReleased(g, c.REL_HOST_QUIET)


class TestConstantsAtZero(Base):
  def test_each_rule_off(self):
    lib = c.build(car_tx=True, defines=c.NO_RELEASE)
    g = self.closed(lib=lib)
    g.run(3 * c.SEC, heartbeat=False)     # nothing received, nothing sent
    g.hb()
    g.lib.th_set_send_ok(False)
    for i in range(50):
      g.rx(frame(0x123, 2, bytes([i])))
    st = g.status
    self.assertEqual((st.mode, st.relay_intercept, st.fwd_failed), (c.TOYOTA, True, 50))


class TestJoinedWires(Base):
  ADDRS = (0x101, 0x202, 0x303, 0x404, 0x505)

  def pair(self, g, addr, data=None, buses=(0, 2), gap=0, **kw):
    """One frame heard on two buses."""
    if data is None:
      g.n += 1
      data = g.n.to_bytes(4, "little") + bytes(4)
    g.rx(frame(addr, buses[0], data, **kw))
    g.advance(gap)
    g.rx(frame(addr, buses[1], data, **kw))

  def past_grace(self):
    g = self.closed()
    g.advance(c.GRACE_US)
    g.hb()
    return g

  def assertFault(self, g):
    self.assertReleased(g, c.REL_FAULT, c.F_RELAY)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.ERR_FAULT)

  def test_count_and_ids(self):
    for first in (0, 2):
      g = self.past_grace()
      for i in range(c.ECHO_COUNT - 1):
        self.pair(g, self.ADDRS[i % 3], buses=(first, 2 - first))
      self.assertIntercepting(g)
      g.sent()
      data = b"last one"
      g.rx(frame(self.ADDRS[0], first, data))
      g.sent()
      g.rx(frame(self.ADDRS[0], 2 - first, data))
      self.assertEqual(g.sent(), [])      # the frame that shows it is not forwarded
      self.assertFault(g)

  def test_too_few_ids(self):
    g = self.past_grace()
    for i in range(200):
      self.pair(g, self.ADDRS[i % (c.ECHO_ADDRS - 1)])
      self.step(g, 1000)
    self.assertIntercepting(g)

  def test_third_id_completes_it(self):
    g = self.past_grace()
    for i in range(c.ECHO_COUNT + 4):
      self.pair(g, self.ADDRS[i % 2])
    self.assertIntercepting(g)
    self.pair(g, self.ADDRS[2])
    self.assertFault(g)

  def test_nothing_during_the_grace(self):
    g = self.closed()
    g.advance(c.GRACE_US - 1)
    for i in range(50):
      self.pair(g, self.ADDRS[i % 5])
    self.assertIntercepting(g)
    g.advance(1)
    for i in range(c.ECHO_COUNT):
      self.pair(g, self.ADDRS[i % 5])
    self.assertFault(g)

  def test_window_between_the_two_copies(self):
    for gap, fault in ((c.ECHO_US - 1, True), (c.ECHO_US, False)):
      with self.subTest(gap=gap):
        g = self.past_grace()
        for i in range(c.ECHO_COUNT):
          g.hb()
          self.pair(g, self.ADDRS[i % 3], gap=gap)
          g.tick()
        self.assertEqual(g.status.faults, c.F_RELAY if fault else 0)

  def test_span_of_the_matches(self):
    for span, fault in ((c.SPAN_US - 1, True), (c.SPAN_US, False)):
      with self.subTest(span=span):
        g = self.past_grace()
        t = g.t
        for i in range(c.ECHO_COUNT - 1):
          self.pair(g, self.ADDRS[i % 3])
        g.at(t + span)
        g.hb()
        self.pair(g, self.ADDRS[0])
        self.assertEqual(g.status.faults, c.F_RELAY if fault else 0)

  def test_one_frame_answers_for_one(self):
    g = self.past_grace()
    for i in range(3):
      g.rx(frame(self.ADDRS[i], 0, b"once"))
    for i in range(60):
      g.rx(frame(self.ADDRS[i % 3], 2, b"once"))
    self.assertEqual(g.status.faults, 0)

  def test_what_is_not_the_same_frame(self):
    for name, a, b in (("data", {"data": b"\x01"}, {"data": b"\x02"}), ("length", {"data": b"\x01"}, {"data": b"\x01\x00"}),
                       ("extended", {"data": b"\x01"}, {"data": b"\x01", "extended": True}),
                       ("fd", {"data": b"\x01"}, {"data": b"\x01", "fd": True}), ("same bus", {"data": b"\x01"}, {"data": b"\x01"})):
      with self.subTest(differs=name):
        g = self.past_grace()
        for i in range(50):
          addr = self.ADDRS[i % 5]
          a_data, b_data = a["data"] + bytes([i]), b["data"] + bytes([i])
          if name == "length":
            a_data, b_data = bytes([i]), bytes([i, 0])
          g.rx(frame(addr, 0, a_data, fd=a.get("fd", False), extended=a.get("extended")))
          g.rx(frame(addr, 0 if name == "same bus" else 2, b_data, fd=b.get("fd", False), extended=b.get("extended")))
        self.assertEqual(g.status.faults, 0)

  def test_bus_1_is_not_one_of_the_wires(self):
    for buses in ((0, 1), (1, 2)):
      g = self.past_grace()
      for i in range(50):
        self.pair(g, self.ADDRS[i % 5], buses=buses)
      self.assertEqual(g.status.faults, 0)

  def test_count_holds_right_after_the_timer_wraps(self):
    """Just after the wrap the unused entries of the match list look recent."""
    g = self.closed((1 << 32) - c.GRACE_US - 5_000)
    g.advance(c.GRACE_US + 10_000)
    g.hb()
    for i in range(c.ECHO_COUNT - 1):
      self.pair(g, self.ADDRS[i % 3])
    self.assertIntercepting(g)

  def test_history_is_forgotten_at_the_next_close(self):
    g = self.past_grace()
    for i in range(c.ECHO_COUNT - 1):
      self.pair(g, self.ADDRS[i % 3])
    g.lib.gate_set_mode(c.SILENT, 0)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)
    g.advance(c.GRACE_US)
    self.pair(g, self.ADDRS[0])
    self.assertIntercepting(g)

  STOCK = {0x2E4, 0x191, 0x412, 0x343, 0x131}   # Toyota's replaced messages: on bus 0 they are the other relay check

  def traffic(self, dbc: str) -> list:
    """(address, length, period_ms) for every classic or FD message of an opendbc DBC, as a car's mix of rates."""
    from opendbc.can.dbc import DBC
    msgs = sorted(DBC(dbc).msgs.values(), key=lambda m: m.address)
    return [(m.address, m.size, (10, 20, 20, 50, 100, 1000)[i % 6]) for i, m in enumerate(msgs) if m.size <= 64 and m.address not in self.STOCK]

  def test_real_two_sided_traffic_never_trips(self):
    """Addresses and lengths from opendbc's DBCs. The camera side repeats a third of the car side's addresses. Counters wrap at
    16 on both sides, so whole payloads repeat; constant payloads are on one side only, except two identical on both."""
    for dbc in ("toyota_nodsu_pt_generated", "ford_lincoln_base_pt", "vw_mqb", "hyundai_canfd_generated", "honda_civic_touring_2016_can_generated"):
      with self.subTest(dbc=dbc):
        msgs = self.traffic(dbc)
        camera = msgs[::3]
        g = self.past_grace()
        seen = 0
        for ms in range(20_000):
          g.advance(1000)
          if ms % 10 == 0:
            g.hb()
            g.tx(g.car.command(0, 0))
            g.tick()
          for bus, group in ((0, msgs), (2, camera)):
            for i, (addr, size, period) in enumerate(group):
              if (ms + i) % period:
                continue
              data = bytearray([addr & 0xFF] * size)
              if size and i % 2:
                data[0] = (ms // period) & 0xF     # a counter, the same sequence on both sides
                data[-1] = 0x10 + bus              # but the sides' content differs
              elif size and bus == 2:
                data[-1] ^= 0x5A
              if bus == 2 and i < 2:
                data = bytearray([addr & 0xFF] * size)   # two messages that really are the same on both sides
              fd = size > 8
              g.rx(frame(addr, bus, bytes(data), fd=fd, extended=addr >= 0x800))
              seen += 1
          if ms % 1000 == 0:
            g.sent()
        self.assertGreater(seen, 10_000)
        st = g.status
        self.assertEqual((st.faults, st.relay_intercept), (0, True))

  def test_joined_busy_bus_trips_soon_after_the_grace(self):
    msgs = self.traffic("toyota_nodsu_pt_generated")
    g = self.closed()
    t = g.t
    for ms in range(1, 200):
      g.at(t + 1000 * ms)
      g.hb()
      g.tick()
      for i, (addr, size, period) in enumerate(msgs):
        if (ms + i) % period == 0:
          self.pair(g, addr, bytes([ms & 0xF] * size), fd=size > 8)
      if g.status.faults:
        break
    self.assertFault(g)
    self.assertGreaterEqual(g.t - t, c.GRACE_US)
    self.assertLessEqual(g.t - t, c.GRACE_US + 50_000)


class TestHeartbeatAge(Base):
  def engaged(self):
    g = self.closed()
    car, s = g.car, cars.new_state()
    for cycle in range(130):
      s["cruise"] = cycle >= 120
      if cycle % 10 == 0:
        for msg in car.background(s):
          g.rx(msg)
      self.step(g)
    self.assertTrue(g.status.controls_allowed)
    return g

  def test_controls_end_a_stale_time_after_it_was_sent(self):
    for age in (0, 1, 100_000, c.STALE_US - 1):
      with self.subTest(age=age):
        g = self.engaged()
        t = g.t
        g.hb(True, age)
        g.at(t + c.STALE_US - age - 1)
        self.assertTrue(g.status.controls_allowed)
        g.advance(1)
        self.assertFalse(g.status.controls_allowed)

  def test_too_old_drops_at_once(self):
    for age in (c.STALE_US, c.STALE_US + 1, 0xFFFFFFFF):
      with self.subTest(age=age):
        g = self.engaged()
        g.hb(True, age)
        g.tick()
        st = g.status
        self.assertEqual((st.controls_allowed, st.link_stale, st.faults), (False, True, 0))

  def test_old_heartbeat_does_not_open_a_car_mode(self):
    g = self.make()
    g.hb(False, c.STALE_US)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_HEARTBEAT)
    g.hb(False, c.STALE_US - 1)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.OK)


class TestCarModeNeedsHeartbeat(Base):
  def test_refused_without_one(self):
    g = self.make()
    g.events()
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_HEARTBEAT)
    self.assertNotIn("R", g.events())
    self.assertEqual(g.lib.gate_set_mode(c.NOOUTPUT, 0), c.OK)
    g.hb()
    g.run(c.STALE_US, heartbeat=None)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_HEARTBEAT)

  def test_repeating_the_mode_without_heartbeats_releases(self):
    g = self.closed()
    self.alive(g, 290_000, heartbeat=False)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.OK)
    self.step(g, heartbeat=False)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_HEARTBEAT)
    self.assertReleased(g, c.REL_HEARTBEAT)

  def test_estop_wants_a_new_heartbeat(self):
    g = self.make()
    g.hb()
    g.lib.gate_set_estop(True)
    g.lib.gate_set_estop(False)
    self.assertEqual(g.lib.gate_set_mode(c.TOYOTA, 73), c.ERR_HEARTBEAT)
    self.assertEqual(g.set_mode(c.TOYOTA, 73), c.OK)


class TestReasons(Base):
  def test_each_release(self):
    def estop(g):
      g.lib.gate_set_estop(True)

    def late_tick(g):
      g.advance(c.LATE_US + 1)
      g.tick()

    def timeout(g):
      for _ in range(300):
        self.step(g, heartbeat=False)

    for name, act, reason, faults in (("host", lambda g: g.lib.gate_set_mode(c.SILENT, 0), c.REL_HOST, 0),
                                      ("nooutput", lambda g: g.lib.gate_set_mode(c.NOOUTPUT, 0), c.REL_HOST, 0),
                                      ("refused", lambda g: g.lib.gate_set_mode(c.ELM327, 0), c.REL_HOST, 0),
                                      ("heartbeat", timeout, c.REL_HEARTBEAT, 0), ("estop", estop, c.REL_ESTOP, 0),
                                      ("fault", late_tick, c.REL_FAULT, c.F_TICK)):
      with self.subTest(release=name):
        g = self.closed()
        self.assertEqual(g.status.release_reason, c.REL_NONE)
        self.alive(g, 100_000)
        act(g)
        st = g.status
        self.assertEqual((st.relay_intercept, st.release_reason, st.faults), (False, reason, faults))

  def test_reason_is_of_the_last_release_only(self):
    g = self.closed()
    g.lib.gate_set_estop(True)
    g.lib.gate_set_estop(False)
    g.lib.gate_set_mode(c.SILENT, 0)      # nothing to release
    self.assertEqual(g.status.release_reason, c.REL_ESTOP)
    g.set_mode(c.TOYOTA, 73)
    self.assertEqual(g.status.release_reason, c.REL_ESTOP)
    g.lib.gate_set_mode(c.SILENT, 0)
    self.assertEqual(g.status.release_reason, c.REL_HOST)


class TestClock(Base):
  def test_first_tick_does_the_1hz_work(self):
    self.assertEqual(self.make().status.uptime_s, 1)

  def test_no_burst_of_1hz_passes_after_a_stall(self):
    g = self.make()
    g.advance(3 * c.SEC + 500_000)
    g.tick()
    after = g.status.uptime_s
    for _ in range(10):
      g.advance(10_000)
      g.tick()
    self.assertEqual(g.status.uptime_s, after)


if __name__ == "__main__":
  unittest.main()
