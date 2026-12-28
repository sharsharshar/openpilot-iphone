#!/usr/bin/env python3
"""Phone process <-> virtual bridge <-> simulated car, over real UDP on loopback.

usage: test_e2e.py [--repeats N] [scenario ...]     (no names: all)
Every scenario asserts what must hold and returns times in ms from the event:
  controls  controls_allowed goes false in the gate
  relay     the relay releases (the car is back on stock wiring)
  phone_tx  last frame from the phone that the bridge put on the car bus (negative: none after the event)
  any_tx    last frame of any kind that the bridge sent, forwarded ones included
"""
import argparse
import os
import random
import signal
import socket
import statistics
import sys
import time
import traceback

from common import KEY_FILE, OTHER_KEY_FILE, PhoneProc, Proxy, Sim, now_us, prepare

SILENT, FORD = 0, 6
# GATE_REL_*
REL_HEARTBEAT, REL_HARDWARE, REL_BUS_QUIET, REL_FWD_FAIL, REL_HOST_QUIET = 2, 5, 6, 7, 8


class Rig:
  """Sim and phone, engaged and driving."""
  def __init__(self, sim=(), phone=(), proxy=False, ignition=True):
    self.sim = Sim(*sim, *(() if ignition else ("--ignition", "0")))
    self.proxy = Proxy(self.sim.port) if proxy else None
    self.phones = []
    self.phone = self.add_phone(*phone)

  def add_phone(self, *options, key=None):
    ph = PhoneProc(self.proxy.port if self.proxy else self.sim.port, *options, key=key)
    self.phones.append(ph)
    return ph

  def engage(self):
    self.sim.first("mode", str(FORD), 0, timeout=15)
    time.sleep(1.3)  # the safety code wants to have seen every car message
    t = self.sim.cmd("cruise 1")
    self.sim.first("controls", "1", t)
    time.sleep(0.5 + random.random())  # any phase against the 1 Hz tick
    s = self.sim.stats()
    assert s["controls"] == 1 and s["relay"] == 1 and s["mode"] == FORD, s
    return self

  def mark(self):
    self.sim.cmd("mark")
    return self.sim.cmd("mark")

  def measure(self, t0: int, relay=True, timeout=8.0) -> dict:
    """Times until controls drop and (if expected) the relay releases, then what was sent last."""
    out = {"controls": (self.sim.first("controls", "0", t0, timeout) - t0) / 1000}
    if relay:
      out["relay"] = (self.sim.first("relay", "0", t0, timeout) - t0) / 1000
    time.sleep(0.4)
    s = self.sim.stats()
    if relay:  # otherwise the phone rightly goes on sending its inactive commands
      out["phone_tx"] = (s["last_tx_phone_us"] - t0) / 1000
      out["any_tx"] = (max(s["last_tx_phone_us"], s["last_tx_fwd_us"]) - t0) / 1000
      out["car_no_steer"] = s["car_steer_gap_max_us"] / 1000
      assert s["relay"] == 0 and s["controls"] == 0, s
    else:
      assert s["relay"] == 1 and s["controls"] == 0, s
    out["end"] = f"relay={s['relay']} mode={s['mode']} faults={s['faults']} reason={s['release_reason']}"
    return out

  def stays_engaged(self, seconds: float):
    start = len(self.sim.lines)
    time.sleep(seconds)
    bad = [e for e in self.sim.events(start) if (e[1], e[2]) in (("controls", "0"), ("relay", "0"))]
    s = self.sim.stats()
    assert not bad and s["controls"] == 1 and s["relay"] == 1, (bad, s)
    return s

  def close(self):
    for p in self.phones:
      p.close()
    if self.proxy:
      self.proxy.close()
    self.sim.close()


def normal():
  r = Rig()
  try:
    r.engage()
    a = r.sim.stats()
    b = r.stays_engaged(4.0)
    ph = r.phone.stats()
    assert b["gate_tx_blocked"] == 0 and b["faults"] == 0 and b["takeovers"] == 0 and b["rx_replay"] == 0, b
    assert ph["rejected"] == 0 and ph["returned"] > 0, ph
    per_s = lambda k: (b[k] - a[k]) / ((b["t"] - a["t"]) / 1e6)
    assert 17 < per_s("heartbeats") < 22 and per_s("tx_phone") > 90, (per_s("heartbeats"), per_s("tx_phone"))
    return {"end": f"relay=1 mode=6, {per_s('heartbeats'):.0f} heartbeats/s, {per_s('tx_phone'):.0f} frames/s to the car, "
                   f"{b['gate_tx_blocked']} blocked"}
  finally:
    r.close()


def kill(ignition=True, sim=()):
  r = Rig(sim=sim, ignition=ignition)
  try:
    r.engage()
    t0 = r.mark()
    r.phone.p.kill()
    out = r.measure(t0)
    assert out["controls"] < 400 and out["relay"] < 1200, out
    return out
  finally:
    r.close()


def kill_ignition_off():
  return kill(ignition=False)


def kill_link_release():
  out = kill(sim=("--link-release-ms", "500"))
  assert out["relay"] < 600, out
  return out


def freeze():
  """SIGSTOP the whole phone process, wake it after the relay has released."""
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.phone.p.send_signal(signal.SIGSTOP)
    out = r.measure(t0)
    assert out["controls"] < 400, out
    t1 = now_us()
    r.phone.p.send_signal(signal.SIGCONT)
    time.sleep(2.0)
    s = r.sim.stats()
    assert s["controls"] == 0 and s["relay"] == 0, s
    again = [e for e in r.sim.events() if e[0] >= t1 and e[1] == "controls" and e[2] == "1"]
    assert not again, again
    out["end"] += f"; after waking: relay={s['relay']} mode={s['mode']}"
    return out
  finally:
    r.close()


def freeze_short():
  """A 200 ms stop is ridden through, a 600 ms stop is not, and controls do not come back by themselves."""
  r = Rig()
  try:
    r.engage()
    r.phone.p.send_signal(signal.SIGSTOP)
    time.sleep(0.2)
    r.phone.p.send_signal(signal.SIGCONT)
    r.stays_engaged(1.0)
    t0 = r.mark()
    r.phone.p.send_signal(signal.SIGSTOP)
    time.sleep(0.6)
    r.phone.p.send_signal(signal.SIGCONT)
    out = {"controls": (r.sim.first("controls", "0", t0) - t0) / 1000}
    time.sleep(1.5)
    s = r.sim.stats()
    assert s["controls"] == 0 and s["relay"] == 1 and s["mode"] == FORD, s
    out["end"] = "0.2 s stop: stays engaged. 0.6 s stop: controls off, relay stays, needs cruise off and on"
    r.sim.cmd("cruise 0")
    time.sleep(0.3)
    t = r.sim.cmd("cruise 1")
    r.sim.first("controls", "1", t)
    return out
  finally:
    r.close()


def hang():
  """The pipeline stops; the link keeps answering."""
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.phone.send("hang")
    out = r.measure(t0)
    assert out["controls"] < 550 and r.phone.stats()["connected"] == 1, out
    return out
  finally:
    r.close()


def link_cut():
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("cut 7000")
    out = r.measure(t0)
    assert out["controls"] < 400, out
    time.sleep(max(0, 7.5 - (now_us() - t0) / 1e6))
    s = r.sim.stats()
    assert s["relay"] == 0 and s["controls"] == 0, s
    out["end"] += f"; link back: relay={s['relay']} mode={s['mode']}"
    return out
  finally:
    r.close()


def stall():
  """The network holds the phone's datagrams for 0.7 s and then delivers them all."""
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("stall 700")
    out = {"controls": (r.sim.first("controls", "0", t0) - t0) / 1000}
    time.sleep(0.3)
    before = r.sim.stats()
    time.sleep(1.2)
    s = r.sim.stats()
    assert s["stale_dropped"] > 30 and s["controls"] == 0 and s["relay"] == 1, s
    out["end"] = f"{s['stale_dropped']} late datagrams dropped on arrival, relay=1 mode={s['mode']}"
    assert before["heartbeats"] <= s["heartbeats"]
    return out
  finally:
    r.close()


def reboot():
  """The board resets (relay unpowered = released), the car carries on, the node is back after 2 s."""
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    old = r.sim.stats()["session"]
    start = len(r.phone.lines)
    r.sim.cmd("reboot 2000")
    out = {"controls": (r.sim.first("controls", "0", t0) - t0) / 1000, "relay": (r.sim.first("relay", "0", t0) - t0) / 1000}
    got = r.phone.wait_line(lambda s: " connected " in s, timeout=10, start=start)
    out["reconnect"] = (int(got.split()[1]) - t0) / 1000
    time.sleep(1.0)
    s = r.sim.stats()
    assert s["relay"] == 0 and s["controls"] == 0 and s["mode"] == SILENT and s["session"] != old, s
    s["phone"] = r.phone.stats()
    out["end"] = f"relay=0 mode=0, new session, phone does not send the mode again by itself (old datagrams refused: {s['rx_bad_session']})"
    return out
  finally:
    r.close()


def bridge_restart():
  """The simulator process is killed and started again on the same port."""
  r = Rig()
  try:
    r.engage()
    r.sim.close()
    t0 = now_us()
    start = len(r.phone.lines)
    r.sim = Sim(port=r.sim.port)
    got = r.phone.wait_line(lambda s: " connected " in s, timeout=10, start=start)
    time.sleep(1.0)
    s = r.sim.stats()
    assert s["relay"] == 0 and s["mode"] == SILENT and s["controls"] == 0 and s["tx_phone"] == 0, s
    return {"reconnect": (int(got.split()[1]) - t0) / 1000,
            "end": "relay=0 mode=0, nothing sent to the car, old session refused"}
  finally:
    r.close()


def second_phone():
  r = Rig()
  try:
    b = r.add_phone("--no-mode", "--wait-go")
    r.engage()
    t0 = r.mark()
    b.send("go")
    out = r.measure(t0)
    time.sleep(3.0)
    s = r.sim.stats()
    assert s["relay"] == 0 and s["controls"] == 0 and s["takeovers"] >= 3, s
    out["end"] += f"; the two keep taking the session from each other, {s['takeovers']} takeovers in {(s['t'] - t0) / 1e6:.0f} s"
    return out
  finally:
    r.close()


def wrong_key():
  r = Rig()
  try:
    r.engage()
    a = r.sim.stats()
    b = r.add_phone(key=OTHER_KEY_FILE)
    s = r.stays_engaged(3.0)
    assert s["takeovers"] == 0 and s["session"] == a["session"] and s["rx_bad"] - a["rx_bad"] >= 10, s
    assert b.stats()["connected"] == 0
    return {"end": f"no effect: stays engaged, {s['rx_bad'] - a['rx_bad']} datagrams refused, the other phone never connects"}
  finally:
    r.close()


def replay_live():
  """Everything the phone ever sent, HELLO included, sent again from elsewhere while it drives, then after it dies."""
  r = Rig(proxy=True)
  attacker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    r.engage()
    a = r.sim.stats()
    recorded = list(r.proxy.from_phone)
    assert any(d[3] == 1 for d in recorded), "no HELLO recorded"
    for d in recorded:
      attacker.sendto(d, ("127.0.0.1", r.sim.port))
      time.sleep(0.0005)
    s = r.stays_engaged(1.0)
    assert s["takeovers"] == 0 and s["session"] == a["session"] and r.phone.stats()["connected"] == 1, s
    assert s["rx_replay"] - a["rx_replay"] >= len(recorded) * 0.8, s

    beats = [d for d in r.proxy.from_phone if d[3] == 0x10][-100:]
    t0 = r.mark()
    r.phone.p.kill()
    start = len(r.sim.lines)
    while now_us() - t0 < 6_000_000 and not any(e[1:] == ("relay", "0") for e in r.sim.events(start)):
      for d in beats:
        attacker.sendto(d, ("127.0.0.1", r.sim.port))
        time.sleep(0.001)
    out = r.measure(t0)
    assert out["controls"] < 400 and out["relay"] < 5500, out
    out["end"] += f"; while driving {len(recorded)} replays had no effect"
    return out
  finally:
    attacker.close()
    r.close()


def replay_after_reboot():
  """A recorded HELLO is accepted by a bridge that has just restarted: nothing else of the recording is."""
  r = Rig(proxy=True)
  attacker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    r.engage()
    recorded = list(r.proxy.from_phone)
    r.phone.p.kill()
    r.sim.cmd("reboot 100")
    time.sleep(0.5)
    for d in recorded:
      attacker.sendto(d, ("127.0.0.1", r.sim.port))
      time.sleep(0.0005)
    time.sleep(0.5)
    s = r.sim.stats()
    assert s["session"] != 0 and s["mode"] == SILENT and s["relay"] == 0 and s["tx_phone"] == a_tx(r) and s["heartbeats"] == 0, s
    b = r.add_phone()
    b.wait_line(lambda x: " connected " in x)
    r.sim.first("mode", str(FORD), 0)
    return {"end": "recorded HELLO opens a session that can do nothing; the real phone takes over at once"}
  finally:
    attacker.close()
    r.close()


def a_tx(r):
  """Frames from the phone up to the reboot; none may be added by the recording."""
  t = [e for e in r.sim.events() if e[1] == "reboot"][-1][0]
  s = r.sim.stats()
  assert s["last_tx_phone_us"] <= t, s
  return s["tx_phone"]


def withheld_hello():
  """A HELLO the bridge never saw (lost or held back) and replayed later cannot be told from a new phone."""
  r = Rig()
  catcher = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  attacker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    catcher.bind(("127.0.0.1", 0))
    catcher.settimeout(10)
    other = PhoneProc(catcher.getsockname()[1])  # a phone with the right key whose datagrams never arrive
    hello = catcher.recv(2048)
    other.close()
    r.engage()
    start = len(r.phone.lines)
    t0 = r.mark()
    attacker.sendto(hello, ("127.0.0.1", r.sim.port))
    out = r.measure(t0)
    got = r.phone.wait_line(lambda x: " connected " in x, timeout=5, start=start)
    out["reconnect"] = (int(got.split()[1]) - t0) / 1000
    assert out["controls"] < 100 and out["reconnect"] < 2000, out
    assert any("health mode=0" in x for x in r.phone.lines[start:]), r.phone.lines[start:]
    out["end"] += "; visible: the phone is told mode=0 at once, loses the link, reconnects"
    return out
  finally:
    catcher.close()
    attacker.close()
    r.close()


def estop():
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("estop 1")
    out = r.measure(t0)
    assert out["controls"] < 50 and out["relay"] < 50, out
    r.sim.cmd("estop 0")
    time.sleep(1.0)
    s = r.sim.stats()
    assert s["relay"] == 0 and s["mode"] == SILENT and s["estop"] == 1 and s["controls"] == 0, s
    out["end"] += "; button released: stays so until a mode is set again"
    return out
  finally:
    r.close()


def brake():
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("brake 1")
    out = r.measure(t0, relay=False)
    assert out["controls"] < 130, out
    out["end"] += "; forwarding goes on and the phone goes on sending inactive commands"
    return out
  finally:
    r.close()


def cruise_off():
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("cruise 0")
    out = r.measure(t0, relay=False)
    assert out["controls"] < 130, out
    out["end"] += "; forwarding goes on and the phone goes on sending inactive commands"
    return out
  finally:
    r.close()


def firmware_hang():
  """node is not polled for 1 s. Nothing in software can release the relay during that time."""
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("hang 1000")
    out = {"relay": (r.sim.first("relay", "0", t0) - t0) / 1000}
    out["controls"] = (r.sim.first("controls", "0", t0) - t0) / 1000
    assert out["relay"] >= 950, out
    s = r.sim.stats()
    assert s["faults"] & 4, s
    out["end"] = "relay stays intercepting for as long as the hang; then the gate latches TICK_LATE. Needs a hardware watchdog"
    return out
  finally:
    r.close()


def relay_stuck():
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("relaystuck 1")
    out = {"controls": (r.sim.first("controls", "0", t0) - t0) / 1000}
    s = r.sim.stats()
    assert s["faults"] & 2 and s["mode"] == SILENT, s
    out["end"] = f"the same frames on both sides latch the relay fault: faults={s['faults']} mode=0"
    return out
  finally:
    r.close()


def released(command: str, reason: int, limit_ms: float, phone_side: bool = False, faults: int = 0):
  """One thing stops working while engaged; the relay must release for that reason."""
  r = Rig()
  try:
    r.engage()
    t0 = r.mark()
    (r.phone.send if phone_side else r.sim.cmd)(command)
    out = r.measure(t0)
    s = r.sim.stats()
    assert out["relay"] < limit_ms and s["release_reason"] == reason and s["faults"] == faults, (out, s)
    return out
  finally:
    r.close()


def no_can_tx():
  """Heartbeats go on, the code that builds car frames has stopped."""
  return released("mute", REL_HOST_QUIET, 1200, phone_side=True)


def camera_side_dead():
  return released("dead2 1", REL_BUS_QUIET, 650)


def car_side_dead():
  return released("dead0 1", REL_BUS_QUIET, 650)


def forward_fails():
  return released("sendfail 1", REL_FWD_FAIL, 250)


def cannot_intercept():
  """A controller goes bus-off or away. Asking for the mode again is refused while it lasts."""
  r = Rig(phone=("--resume",))
  try:
    r.engage()
    t0 = r.mark()
    r.sim.cmd("cannot 1")
    out = r.measure(t0)
    time.sleep(1.5)
    s = r.sim.stats()
    assert out["relay"] < 100 and s["relay"] == 0 and s["mode"] == SILENT and s["faults"] == 0, (out, s)
    assert not [e for e in r.sim.events() if e[0] > t0 + 100_000 and e[1:] == ("relay", "1")]
    r.sim.cmd("cannot 0")
    r.sim.first("relay", "1", t0 + 100_000)
    out["end"] = "released at once, the mode is refused while it lasts, no latched fault"
    return out
  finally:
    r.close()


def relay_stuck_at_entry():
  """The relay does not open when the car mode is set: the joined wires loop frames until the gate sees them on both sides."""
  r = Rig(phone=("--wait-go",))
  try:
    r.sim.cmd("relaystuck 1")
    r.phone.send("go")
    start = r.sim.first("mode", str(FORD), 0, timeout=15)
    out = {"controls": 0.0, "relay": (r.sim.first("faults", "2", start) - start) / 1000}
    time.sleep(0.3)
    a = r.sim.stats()
    time.sleep(0.3)
    b = r.sim.stats()
    assert out["relay"] < 150 and b["mode"] == SILENT and b["tx_fwd"] == a["tx_fwd"], (out, a, b)
    out["end"] = f"fault {out['relay']:.0f} ms after the mode was set ('relay' column), {b['tx_fwd']} frames forwarded in all, then none"
    return out
  finally:
    r.close()


def loss(p: float, resync: bool, seconds: float, seed: int = 1):
  """Loss in both directions while driving a sine of curvature and acceleration. When controls drop, the test does what a
  driver would: cruise off and on again."""
  r = Rig(sim=("--seed", str(seed)), phone=("--resync",) if resync else ())
  try:
    r.engage()
    r.sim.cmd(f"loss {p}")
    r.sim.cmd("mark")
    a, pa = r.sim.stats(), r.phone.stats()
    start = len(r.sim.lines)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
      time.sleep(0.2)
      if r.sim.stats()["controls"] == 0:
        r.sim.cmd("cruise 0")
        time.sleep(0.3)
        t = r.sim.cmd("cruise 1")
        r.sim.first("controls", "1", t, timeout=5)
    b, pb = r.sim.stats(), r.phone.stats()
    drops = sum(1 for e in r.sim.events(start) if e[1:] == ("controls", "0"))
    rel = sum(1 for e in r.sim.events(start) if e[1:] == ("relay", "0"))
    steer = (pb["steer_returned"] - pa["steer_returned"]) + (pb["steer_rejected"] - pa["steer_rejected"])
    rejected = pb["steer_rejected"] - pa["steer_rejected"]
    assert rel == 0 and b["faults"] == 0 and b["takeovers"] == 0, (rel, b)
    return {"seconds": seconds, "controls_drops": drops, "heartbeat_gap_max_ms": b["heartbeat_gap_max_us"] // 1000,
            "heartbeats_per_s": round((b["heartbeats"] - a["heartbeats"]) / seconds, 1),
            "steer_rejected_pct": round(100 * rejected / max(1, steer), 1), "resyncs": pb["resyncs"],
            "frames_blocked_of": f"{b['gate_tx_blocked'] - a['gate_tx_blocked']}/"
                                 f"{b['gate_tx_sent'] + b['gate_tx_blocked'] - a['gate_tx_sent'] - a['gate_tx_blocked']}",
            "lost_datagrams": b["net_lost"] - a["net_lost"]}
  finally:
    r.close()


def rough_network(seconds: float = 8.0):
  """Delay, jitter, loss, duplication and reordering together. Copies and overtaken datagrams must do nothing."""
  r = Rig(sim=("--delay", "5", "--jitter", "40", "--loss", "0.02", "--dup", "0.05", "--reorder", "0.05", "--seed", "3"))
  try:
    r.engage()
    a, pa = r.sim.stats(), r.phone.stats()
    s = r.stays_engaged(seconds)
    pb = r.phone.stats()
    assert s["faults"] == 0 and s["takeovers"] == 0 and s["rx_replay"] > a["rx_replay"], s
    return {"end": f"stays engaged; {s['rx_replay'] - a['rx_replay']} copies or overtaken datagrams refused, steering frames "
                   f"blocked {pb['steer_rejected'] - pa['steer_rejected']} of "
                   f"{pb['steer_rejected'] + pb['steer_returned'] - pa['steer_rejected'] - pa['steer_returned']}"}
  finally:
    r.close()


SCENARIOS = {f.__name__: f for f in (normal, kill, kill_ignition_off, kill_link_release, freeze, freeze_short, hang, link_cut,
                                     stall, reboot, bridge_restart, second_phone, wrong_key, replay_live, replay_after_reboot,
                                     withheld_hello, estop, brake, cruise_off, firmware_hang, relay_stuck, rough_network, no_can_tx,
                                     camera_side_dead, car_side_dead, forward_fails, cannot_intercept, relay_stuck_at_entry)}
TIMES = ("controls", "relay", "phone_tx", "any_tx", "car_no_steer", "reconnect")


def summary(name: str, runs: list) -> str:
  cells = []
  for k in TIMES:
    v = [r[k] for r in runs if k in r]
    if v:
      cells.append(f"{k} {min(v):.0f}/{statistics.median(v):.0f}/{max(v):.0f}")
  return f"{name:20s} n={len(runs)}  " + "  ".join(cells) + f"\n{'':20s} {runs[-1]['end']}"


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--repeats", type=int, default=1)
  p.add_argument("--loss-seconds", type=float, default=8.0)
  p.add_argument("--no-build", action="store_true")
  p.add_argument("--seed", type=int, default=1)
  p.add_argument("--loss-pct", type=int, nargs="+", default=[1, 5, 20])
  p.add_argument("names", nargs="*", help=f"{' '.join(SCENARIOS)} loss")
  a = p.parse_args()
  if not a.no_build:
    prepare()
  names = a.names or [*SCENARIOS, "loss"]
  failed = []
  for name in names:
    if name == "loss":
      for pct in a.loss_pct:
        for resync in (False, True):
          label = f"loss {pct}%{' resync' if resync else ''}"
          try:
            r = loss(pct / 100, resync, a.loss_seconds, a.seed)
            print(f"{label:20s} " + " ".join(f"{k}={v}" for k, v in r.items()), flush=True)
          except Exception:
            failed.append(label)
            print(f"FAIL {label}\n{traceback.format_exc()}", flush=True)
      continue
    runs = []
    try:
      for _ in range(a.repeats):
        runs.append(SCENARIOS[name]())
      print(summary(name, runs), flush=True)
    except Exception:
      failed.append(name)
      print(f"FAIL {name} (run {len(runs) + 1})\n{traceback.format_exc()}", flush=True)
  if failed:
    print("FAILED: " + ", ".join(failed))
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())
