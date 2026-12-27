#!/usr/bin/env python3
"""Breaks one rule of gate.c at a time, on a copy, and requires a test to fail for each.

A mutant that does not compile proves nothing and is reported as a failure of this script.
"""
import concurrent.futures
import os
import re
import subprocess
import sys

import common as c

# (rule, text in gate.c that occurs exactly once, replacement)
MUTANTS = [
  ("stale link edge", ">= GATE_LINK_STALE_US", "> GATE_LINK_STALE_US"),
  ("stale link drops controls", "    safety_a.state.controls_allowed = false;\n    safety_b.state.controls_allowed = false;\n", ""),
  ("late tick threshold", "> GATE_TICK_LATE_US", "> (2U * GATE_TICK_LATE_US)"),
  ("late tick is a fault", "latch_fault(GATE_FAULT_TICK_LATE);", ";"),
  ("heartbeat timeout with ignition", "GATE_HEARTBEAT_IGNITION_CNT_ON 5U", "GATE_HEARTBEAT_IGNITION_CNT_ON 6U"),
  ("heartbeat timeout without ignition", "GATE_HEARTBEAT_IGNITION_CNT_OFF 2U", "GATE_HEARTBEAT_IGNITION_CNT_OFF 3U"),
  ("heartbeat engaged mismatch", "  safety_heartbeat_check();\n", ""),
  ("heartbeat lost flag", "g.heartbeat_lost = true;", ";"),
  ("car mode restarts heartbeat count", "    g.heartbeat_counter = 0U;\n    g.heartbeat_lost = false;\n  }\n\n  //", "    g.heartbeat_lost = false;\n  }\n\n  //"),
  ("safety tick at 1 Hz", "  safety_tick();\n", ""),
  ("CAN ignition expires", "ignition_can_cnt > 2U", "ignition_can_cnt > 200U"),
  ("CAN ignition hook", "ignition_can_hook(&pkt);", ";"),
  ("ELM327 never selectable", "(mode == SAFETY_ELM327) || (mode == GATE_ALLOUTPUT_MODE)", "mode == GATE_ALLOUTPUT_MODE"),
  ("car modes locked", "(GATE_CAR_TX_ENABLED == 0) && is_car_mode(mode)", "GATE_CAR_TX_ENABLED == 99"),
  ("e-stop blocks mode changes", "      return GATE_ERR_ESTOP;\n", ""),
  ("e-stop forces SILENT", "    if (!g.silent) {\n      apply_mode(SAFETY_SILENT, 0U);\n    }\n", ""),
  ("faults block mode changes", "if (g.faults != 0U) {", "if (g.faults == 0xFFFFFFFFU) {"),
  ("faults force SILENT", "    safety_heartbeat(false);\n    apply_mode(SAFETY_SILENT, 0U);\n  }\n}", "    safety_heartbeat(false);\n  }\n}"),
  ("relay malfunction is a fault", "latch_fault(GATE_FAULT_RELAY_MALFUNCTION);", ";"),
  ("redundancy mismatch is a fault", "latch_fault(GATE_FAULT_SAFETY_REDUNDANCY);", ";"),
  ("outside writes are a fault", "latch_fault(GATE_FAULT_INTERNAL);\n  }\n  if ((*now", ";\n  }\n  if ((*now"),
  ("bus number check", "(f->bus <= 2U)", "(f->bus <= 7U)"),
  ("frame length check", "valid = f->len <= 8U;", "valid = f->len <= 64U;"),
  ("address range check", "(f->extended ? 0x1FFFFFFFU : 0x7FFU)", "0xFFFFFFFFU"),
  ("tx hook decides", "if (!allowed || g.silent) {", "(void)allowed;\n  if (g.silent) {"),
  ("forward hook decides", "(fwd_bus >= 0) && !g.silent", "!g.silent"),
  ("relay released in SILENT", "  if (!car) {\n    g.hal.set_relay(g.ctx, false);\n  }\n", ""),
  ("listen-only in SILENT", "  g.hal.set_silent(g.ctx, true);\n  if (!g.silent)", "  if (!g.silent)"),
  ("alternative experience outside car modes", "is_car_mode(safety_a.setup.current_safety_mode) || (v < 0)", "(v < 0)"),
]

SUITES = ["test_rules.py", "test_differential.py"]


def run(index: int):
  rule, old, new = MUTANTS[index]
  source = (c.GATE / "gate.c").read_text()
  if source.count(old) != 1:
    return rule, f"INVALID: pattern occurs {source.count(old)} times", False
  path = c.BUILD / "mutants" / f"gate_{index}.c"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(source.replace(old, new))
  env = dict(os.environ, GATE_SRC=str(path), BUILD=str(c.BUILD), OPENDBC=str(c.OPENDBC), DIFF_SEEDS="2")
  for suite in SUITES:
    try:
      p = subprocess.run([sys.executable, "-B", str(c.TESTS / suite), "-f"], env=env, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
      return rule, f"caught: {suite} timed out", True
    if p.returncode != 0:
      out = p.stdout + p.stderr
      if "CalledProcessError" in out:
        return rule, "INVALID: mutant does not compile\n" + out[-800:], False
      failed = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.MULTILINE)
      return rule, f"caught: {suite} {failed[0] if failed else 'crashed, exit ' + str(p.returncode)}", True
  return rule, "SURVIVED: every test passed", False


def main():
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
    results = list(pool.map(run, range(len(MUTANTS))))
  for rule, result, _ in results:
    print(f"  {rule:42s} {result}")
  caught = sum(ok for _, _, ok in results)
  print(f"mutation check: {caught}/{len(results)} broken rules caught")
  return 0 if caught == len(results) else 1


if __name__ == "__main__":
  sys.exit(main())
