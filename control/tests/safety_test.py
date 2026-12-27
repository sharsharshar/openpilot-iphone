"""Every frame the C code wants to send goes through opendbc's safety code in VW MQB mode, built as for a
release (no ALLOW_DEBUG), which also sees every frame the car sends.

Ordinary driving must have no blocked frame. With injected faults blocked frames are listed by cause.
"""
import argparse
import collections
import ctypes as C
import sys

import cbind
import upstream as up  # noqa: F401,I001  (sets the path for opendbc)
import sim

from opendbc.safety.tests.libsafety import libsafety_py

lib = cbind.load()
libsafety_py.load(libsafety_py._build_libsafety(release=True))
safety = libsafety_py.libsafety
MQB = int(up.car.CarParams.SafetyModel.schema.enumerants["volkswagen"])


def packet(addr, dat, bus):
  return libsafety_py.make_CANPacket(addr, bus, dat)


def run(seed, cfg, steps, faults, upstream_timing, total):
  assert safety.set_safety_hooks(MQB, 0) == 0
  safety.init_tests()
  safety.set_timer(0)
  me = cbind.Ctl(lib, cfg, upstream_timing)
  car, model = sim.Car(seed, cfg, faults), sim.Model(seed, faults)
  inp = cbind.Inputs()
  lib.t_inputs_default(C.byref(inp))
  prev_allowed, prev_enabled = False, False
  recent = collections.deque([99] * 1, maxlen=1)
  since_change = 1000
  for k in range(steps):
    t_us = (k + 1) * 10_000
    safety.set_timer(t_us)
    frames = car.frames() if k else []
    for addr, dat, bus in frames:
      safety.safety_rx_hook(packet(addr, dat, bus))
    if k % 100 == 99:
      safety.safety_tick()
    allowed = bool(safety.get_controls_allowed())
    model.step(inp, car, allowed)
    if not faults:
      inp.gate_controls_allowed = allowed
    me.rx(frames, t_us * 1000)
    cs, out, tx = me.step(t_us * 1000, inp)
    since_change = 0 if allowed != prev_allowed else since_change + 1
    for addr, dat, bus in tx:
      ok = bool(safety.safety_tx_hook(packet(addr, dat, bus)))
      total["sent"] += 1
      total["0x%03X" % addr] += 1
      if addr == 0x126:
        torque = (dat[2] | (dat[3] & 1) << 8)
        total["hca_with_torque"] += torque != 0
        total["max_abs_torque"] = max(total["max_abs_torque"], torque)
      if not ok:
        total["blocked"] += 1
        why = f"0x{addr:03X} allowed={int(allowed)} enabled={int(out.enabled)} {'faults' if faults else 'normal'}" \
              f" {'upstream_timing' if upstream_timing else 'direct'} changed_{'<=2' if since_change <= 2 else '>2'}_steps_ago"
        total["why"][why] += 1
    total["steps"] += 1
    total["engagements"] += out.enabled and not prev_enabled
    total["disengagements"] += prev_enabled and not out.enabled
    total["override_steps"] += out.enabled and cs.steering_pressed
    prev_allowed, prev_enabled = allowed, out.enabled
  total["relay_malfunction"] += bool(safety.get_relay_malfunction())
  me.close()


def show(title, total):
  why = total.pop("why")
  print(f"{title}: " + ", ".join(f"{k}={v}" for k, v in sorted(total.items())))
  for k, v in why.most_common(12):
    print(f"    blocked {v}: {k}")
  return why


def main():
  from diff_test import CFGS
  ap = argparse.ArgumentParser()
  ap.add_argument("--steps", type=int, default=30000)
  args = ap.parse_args()
  failed = False
  for faults in (False, True):
    for timing in (False, True):
      total = collections.Counter(blocked=0)
      total["why"] = collections.Counter()
      for i, cfg in enumerate(CFGS):
        run(300 + i + 10 * faults, cfg, args.steps, faults, timing, total)
      blocked = total["blocked"]
      show(f"{'faults' if faults else 'normal'} driving, {'upstream_timing' if timing else 'direct'}", total)
      assert total["sent"] > 0 and total["hca_with_torque"] > 0
      if not faults and not timing:
        failed |= blocked != 0

  # the harness itself must be able to block: a full torque frame out of nowhere
  safety.set_safety_hooks(MQB, 0)
  safety.init_tests()
  safety.set_controls_allowed(False)
  dat = bytes([0, 0, 0x2C, 0x41, 5, 0, 0, 0])     # 300 cNm with the request bit
  neg = safety.safety_tx_hook(packet(0x126, dat, 0))
  print(f"negative check: a 3 Nm frame while controls are not allowed is {'blocked' if not neg else 'ALLOWED'}")
  failed |= bool(neg)
  print("RESULT: " + ("FAIL" if failed else "no blocked frame in normal driving (direct timing)"))
  return int(failed)


if __name__ == "__main__":
  sys.exit(main())
