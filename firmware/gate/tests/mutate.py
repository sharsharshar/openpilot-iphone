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
  ("car mode does not restart heartbeat count", "    g.heartbeat_lost = false;\n  }\n\n  //", "    g.heartbeat_counter = 0U;\n    g.heartbeat_lost = false;\n  }\n\n  //"),
  ("safety tick at 1 Hz", "  safety_tick();\n", ""),
  ("CAN ignition expires", "ignition_can_cnt > 2U", "ignition_can_cnt > 200U"),
  ("CAN ignition hook", "ignition_can_hook(&pkt);", ";"),
  ("ELM327 never selectable", "(mode == SAFETY_ELM327) || (mode == SAFETY_BODY)", "(mode == SAFETY_BODY)"),
  ("car modes locked", "(GATE_CAR_TX_ENABLED == 0) && is_car_mode(mode)", "GATE_CAR_TX_ENABLED == 99"),
  ("e-stop blocks mode changes", "      return GATE_ERR_ESTOP;\n", ""),
  ("e-stop forces SILENT", "      release(GATE_REL_ESTOP);\n", ""),
  ("faults block mode changes", "if (g.faults != 0U) {", "if (g.faults == 0xFFFFFFFFU) {"),
  ("faults force SILENT", "    (void)apply_mode(SAFETY_SILENT, 0U, GATE_REL_FAULT);\n", ""),
  ("relay malfunction is a fault", "safety_b.state.relay_malfunction) {\n    latch_fault(GATE_FAULT_RELAY_MALFUNCTION);", "safety_b.state.relay_malfunction) {\n    ;"),
  ("redundancy mismatch is a fault", "latch_fault(GATE_FAULT_SAFETY_REDUNDANCY);", ";"),
  ("outside writes are a fault", "latch_fault(GATE_FAULT_INTERNAL);\n  }\n  if ((*now", ";\n  }\n  if ((*now"),
  ("bus number check", "(f->bus <= 2U)", "(f->bus <= 7U)"),
  ("frame length check", "valid = f->len <= 8U;", "valid = f->len <= 64U;"),
  ("address range check", "(f->extended ? 0x1FFFFFFFU : 0x7FFU)", "0xFFFFFFFFU"),
  ("tx hook decides", "if (!allowed || g.silent) {", "(void)allowed;\n  if (g.silent) {"),
  ("forward hook decides", "(fwd_bus >= 0) && !g.silent", "!g.silent"),
  ("relay released in SILENT", "    g.hal.set_relay(g.ctx, false);\n  }\n  g.hal.set_silent", "  }\n  g.hal.set_silent"),
  ("listen-only in SILENT", "  g.hal.set_silent(g.ctx, true);\n  if (!g.silent)", "  if (!g.silent)"),
  ("alternative experience outside car modes", "is_car_mode(safety_a.setup.current_safety_mode) || (v < 0)", "(v < 0)"),

  # the release rules
  ("can_intercept asked before a car mode", "is_car_mode(mode) && !g.hal.can_intercept(g.ctx)", "false"),
  ("can_intercept asked before the relay closes", "    if (!g.hal.can_intercept(g.ctx)) {\n      (void)", "    if (false) {\n      (void)"),
  ("can_intercept asked every tick", "  if (g.relay && !g.hal.can_intercept(g.ctx)) {", "  if (false) {"),
  ("missing can_intercept is a fault", " ||\n      (g.hal.can_intercept == NULL)) {", ") {"),
  ("silent bus 0", "reached(now - g.rx_us[0], GATE_BUS_QUIET_US) || ", ""),
  ("silent bus 2", " || reached(now - g.rx_us[1], GATE_BUS_QUIET_US)", ""),
  ("silent bus edge", "return (limit != 0U) && (value >= limit);", "return (limit != 0U) && (value > limit);"),
  ("zero turns a rule off", "return (limit != 0U) && (value >= limit);", "return value >= limit;"),
  ("bus 1 is not bus 0 or 2", "  if (f->bus != 1U) {\n    g.rx_us[f->bus / 2U] = now;", "  {\n    g.rx_us[f->bus / 2U] = now;"),
  ("silent host", "reached(now - g.host_us, GATE_HOST_QUIET_US)", "false"),
  ("only queued frames count for the host", "  g.host_us = now;\n  g.tx_sent++;", "  g.tx_sent++;"),
  ("blocked frames do not count for the host", "  CANPacket_t pkt;\n  to_packet(f, &pkt);\n\n  const bool allowed", "  g.host_us = now;\n  CANPacket_t pkt;\n  to_packet(f, &pkt);\n\n  const bool allowed"),
  ("refused frames put the release off", "        g.host_refused = true;\n", ""),
  ("refused frames have a limit", " || ((now - g.host_us) >= GATE_HOST_REFUSED_US)", ""),
  ("refused frames that stop are forgotten", "    g.host_refused = false;\n  }\n  if (g.relay", "  }\n  if (g.relay"),
  ("refused frames only from the transmit list", "    if (msg_matches(pkt, m->addr, m->bus, m->len)) {", "    if (msg_matches(pkt, m->addr, m->bus, m->len) || true) {"),
  ("a forwarded camera message keeps the relay", "        g.host_us = now;\n      } else {", "        g.host_refused = true;\n        g.refused_us = now;\n      } else {"),
  ("only if it is forwarded at the moment", " && (safety_fwd_hook(2, (int)m->addr) == 0)", ""),
  ("only for a message the mode replaces", "m->check_relay && (m->bus == 0U) && ", "(m->bus == 0U) && "),
  ("BODY never selectable", " || (mode == SAFETY_BODY)", ""),
  ("clocks start at the close", "    if (!g.relay) {\n      start_intercept_clocks();", "    if (false) {\n      start_intercept_clocks();"),
  ("clocks do not restart while closed", "    if (!g.relay) {\n      start_intercept_clocks();", "    {\n      start_intercept_clocks();"),
  ("failed forwards release", "        release(GATE_REL_FWD_FAIL);\n", ""),
  ("failed forwards are counted", "      g.fwd_failed++;\n", ""),
  ("a success restarts the failure run", "      g.fwd_fail_run[fwd_bus] = 0U;\n", ""),
  ("failure run per direction", "g.fwd_fail_run[fwd_bus] = 0U;", "(void)memset(g.fwd_fail_run, 0, sizeof(g.fwd_fail_run));"),
  ("failure run restarts at the close", "  (void)memset(g.fwd_fail_run, 0, sizeof(g.fwd_fail_run));\n", ""),
  ("joined wires are a fault", "    if (g.relay && wires_joined(f, now)) {\n      latch_fault", "    if (g.relay && wires_joined(f, now) && false) {\n      latch_fault"),
  ("joined wires: grace", "(now - g.closed_us) < GATE_SPLIT_GRACE_US", "false"),
  ("joined wires: other bus only", " && (h->side != side)", ""),
  ("joined wires: same frame", " && (h->hash == hash)", ""),
  ("joined wires: within the window", " && ((now - h->us) < GATE_ECHO_US)", ""),
  ("joined wires: one for one", "      h->side = 0U;   // one frame answers for one frame\n", ""),
  ("joined wires: span", " || ((now - g.match[g.match_next].us) >= GATE_ECHO_SPAN_US)", ""),
  ("joined wires: count", "(g.matches < GATE_ECHO_COUNT) || ", ""),
  ("joined wires: different ids", "return ids >= GATE_ECHO_ADDRS;", "return ids >= 1U;"),
  ("joined wires: data compared", "h = (h ^ f->data[i])", "h = (h ^ 0U)"),
  ("joined wires: history cleared at the close", "  (void)memset(g.heard, 0, sizeof(g.heard));\n  g.matches = 0U;\n", ""),
  ("heartbeat age counts", "g.last_heartbeat_us = now - age_us;", "g.last_heartbeat_us = now;"),
  ("car mode needs a heartbeat", "is_car_mode(mode) && !g.heartbeat_fresh", "false"),
  ("e-stop forgets the heartbeat", "    g.heartbeat_fresh = false;   // a car mode needs", "    // a car mode needs"),
  ("release reason recorded", "      g.release_reason = reason;\n      g.relay = false;", "      g.release_reason = reason & 0U;\n      g.relay = false;"),
  ("reason only when it releases", "    if (g.relay) {\n      g.release_reason = reason;\n      g.relay = false;\n    }", "    g.release_reason = reason;\n    g.relay = false;"),
  ("heartbeat timeout reason", "release(GATE_REL_HEARTBEAT);", "release(GATE_REL_HOST);"),
  ("first tick does the 1 Hz work", "g.last_1hz_us = now - GATE_1HZ_US;", "g.last_1hz_us = now;"),
  ("no burst of 1 Hz passes", "      g.last_1hz_us = now;  // no burst of catch-ups after a stall\n", ""),
]
# Removing these changes nothing that can be observed, so no test can fail: the drop after a safety call is repeated by the
# next entry point; engaged stored by a heartbeat is overwritten by the fresh heartbeat every car mode now needs (e-stop,
# timeout) or no car mode is ever possible again (fault). A heartbeat too old to count is also found stale by the next
# entry point, because its age is what the timeout is measured from.
EQUIVALENT = ["drop_controls_if_link_stale in after_safety", "e-stop, timeout and fault clearing engaged",
              "marking a too old heartbeat as not fresh at once"]

SUITES = ["test_rules.py", "test_release.py", "test_differential.py"]


def run(index: int):
  rule, old, new = MUTANTS[index]
  source = (c.GATE / "gate.c").read_text()
  if source.count(old) != 1:
    return rule, f"INVALID: pattern occurs {source.count(old)} times", False
  path = c.BUILD / "mutants" / f"gate_{index}.c"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(source.replace(old, new))
  env = dict(os.environ, GATE_SRC=str(path), BUILD=str(c.BUILD), OPENDBC=str(c.OPENDBC), DIFF_SEEDS="3")
  for suite in SUITES:
    try:
      p = subprocess.run([sys.executable, "-B", str(c.TESTS / suite), "-f"], env=env, capture_output=True, text=True, timeout=300)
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
  # a suite that fails on the unchanged gate would "catch" everything
  MUTANTS.append(("(unchanged gate)", "#include \"gate.h\"", "#include \"gate.h\""))
  rule, result, _ = run(len(MUTANTS) - 1)
  MUTANTS.pop()
  if not result.startswith("SURVIVED"):
    print(f"the unchanged gate fails: {result}")
    return 1
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
    results = list(pool.map(run, range(len(MUTANTS))))
  for rule, result, _ in results:
    print(f"  {rule:42s} {result}")
  caught = sum(ok for _, _, ok in results)
  print(f"mutation check: {caught}/{len(results)} broken rules caught; not counted, equivalent: {'; '.join(EQUIVALENT)}")
  return 0 if caught == len(results) else 1


if __name__ == "__main__":
  sys.exit(main())
