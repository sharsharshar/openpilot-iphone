#!/usr/bin/env python3
"""Records the gate calls and results of the strict differential runs (host build) as trace.h for the target replay."""
import sys
import unittest
from pathlib import Path

import common as c
import cars
import test_differential as diff
from common import ffi

OPS = ["OP_INIT", "OP_TICK", "OP_RX", "OP_TX", "OP_HEARTBEAT", "OP_SET_MODE", "OP_ALT_EXP", "OP_IGNITION", "OP_ESTOP", "OP_FAIL_MASK", "OP_INTERCEPT"]
NAMES = {"gate_tick": "OP_TICK", "gate_on_can_rx": "OP_RX", "gate_can_tx": "OP_TX", "gate_heartbeat": "OP_HEARTBEAT",
         "gate_set_mode": "OP_SET_MODE", "gate_set_alternative_experience": "OP_ALT_EXP", "gate_set_ignition_line": "OP_IGNITION",
         "gate_set_estop": "OP_ESTOP", "th_set_fail_mask": "OP_FAIL_MASK", "th_set_intercept": "OP_INTERCEPT"}
STEPS = 800

ops: list[str] = []
data = bytearray()


class Recorder:
  """Stands in for the cffi library object and notes each gate call."""
  def __init__(self, gate):
    self.gate, self.lib = gate, gate.lib
    self.record("OP_INIT", self.gate.t)

  def __getattr__(self, name):
    real = getattr(self.lib, name)
    if name not in NAMES:
      return real

    def call(*args):
      before = self.lib.th_sent_count()
      ret = real(*args)
      self.record(NAMES[name], self.gate.t, args, ret or 0, before)
      return ret
    return call

  def record(self, kind, t, args=(), ret=0, sent_before=None):
    addr = bus = length = flags = offset = arg = arg2 = 0
    if kind in ("OP_RX", "OP_TX"):
      f = args[0]
      addr, bus, length, flags, offset = f.addr, f.bus, f.len, int(f.extended) | (int(f.fd) << 1), len(data)
      data.extend(bytes(f.data[0:min(f.len, 64)]))
    elif args:
      arg = int(args[0])
      arg2 = int(args[1]) if len(args) > 1 else 0
    sent = sent_bus = 0
    if sent_before is not None and self.lib.th_sent_count() > sent_before:
      sent = self.lib.th_sent_count() - sent_before
      out = ffi.new("gate_frame_t *")
      self.lib.th_sent_get(self.lib.th_sent_count() - 1, out)
      sent_bus = out.bus
    st = ffi.new("gate_status_t *")
    if sent_before is None:
      controls, faults, mode, rx_bad, reason = 0, 0, 0, 0, 0
    else:
      self.lib.gate_get_status(st)
      controls, faults, mode, rx_bad = int(st.controls_allowed), st.faults, st.mode, int(st.rx_checks_invalid)
      reason = st.release_reason
    ops.append(f"{{{t & 0xFFFFFFFF}u,{addr}u,{offset}u,{arg},{arg2},{kind},{bus},{length},{flags},{ret},{sent},{sent_bus},"
               f"{controls},{faults},{mode},{rx_bad},{reason}}},")


def main():
  out = Path(sys.argv[1])
  diff.setUpModule()
  check = unittest.TestCase()
  real_gate = c.Gate
  for car in cars.CARS:
    class Recorded(real_gate):
      def __init__(self, path, start_us):
        super().__init__(path, start_us)
        self.lib = Recorder(self)
    diff.c.Gate = Recorded
    diff.Run(check, car, seed=1, strict=True).go(STEPS)
  diff.c.Gate = real_gate
  out.mkdir(parents=True, exist_ok=True)
  body = ",".join(str(b) for b in data)
  (out / "trace.h").write_text(
    "#include <stdint.h>\n"
    f"enum {{ {', '.join(OPS)} }};\n"
    "typedef struct {\n  uint32_t t, addr, data;\n  int32_t arg, arg2;\n"
    "  uint8_t op, bus, len, flags;\n  int8_t ret;\n  uint8_t sent, sent_bus, controls, faults;\n  uint16_t mode;\n  uint8_t rx_bad, reason;\n"
    "} trace_op_t;\n"
    f"static const uint8_t trace_data[] = {{{body}}};\n"
    "static const trace_op_t trace[] = {\n" + "\n".join(ops) + "\n};\n")
  rows = [o.strip("{},").split(",") for o in ops]
  tx = [r for r in rows if r[5] == "OP_TX"]
  print(f"trace: {len(ops)} calls; tx {len(tx)}, of them sent {sum(r[9] == '0' for r in tx)}; "
        f"calls ending engaged {sum(r[12] == '1' for r in rows)}")


if __name__ == "__main__":
  main()
