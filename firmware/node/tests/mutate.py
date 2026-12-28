#!/usr/bin/env python3
"""Breaks one rule of node.c at a time, on a copy, and requires test_node.c to fail for each.

A mutant that does not compile proves nothing and is reported as a failure of this script. Needs only a C compiler."""
import concurrent.futures
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[2]
NODE = ROOT / "firmware" / "node"
BUILD = Path(os.environ.get("BUILD", TESTS / "build")).resolve() / "mutants"

# (rule, text in node.c that occurs exactly once, replacement)
MUTANTS = [
  ("tick on every datagram", "  gate_tick();  // here too, so that a stream of datagrams cannot keep the gate from ticking\n", ""),
  ("session checked before the rate limit", "if (!hello && (n->rx.session == 0 || session != n->rx.session)) {", "if (false) {"),
  ("rate limit", "if (!bucket_take(hello ? &n->hello_bucket : &n->session_bucket, now)) {", "if (false) {"),
  ("session messages are limited", "bucket_take(hello ? &n->hello_bucket : &n->session_bucket, now)", "(!hello || bucket_take(&n->hello_bucket, now))"),
  ("PONG refused", "if (m.type == OPL_PONG) {", "if (false) {"),
  ("late messages dropped", "if (late <= MAX_AGE_US) {", "if (true) {"),
  ("late limit not doubled", "if (late <= MAX_AGE_US) {", "if (late <= 2 * MAX_AGE_US) {"),
  ("late limit not halved", "if (late <= MAX_AGE_US) {", "if (late <= MAX_AGE_US / 2) {"),
  ("baseline rises slowly", "(now - n->base_at_us) / 1000U", "(now - n->base_at_us) / 20U"),
  ("baseline does rise", "(now - n->base_at_us) / 1000U", "(now - n->base_at_us) / 1000000U"),
  ("baseline rise is capped", "if (base > cap) base = cap;", "(void)cap;"),
  ("cap follows the quickest message", "    if (offset < n->floor_offset) n->floor_offset = offset;\n", ""),
  ("window does not move on a late message", "  const uint64_t late = lateness(n, m.t_us, now);", "  n->rx = rx;\n  const uint64_t late = lateness(n, m.t_us, now);"),
  ("window moves", "  n->rx = rx;\n  n->info.rx_accepted++;", "  n->info.rx_accepted++;"),
  ("only late messages end the session", "else if (now - n->stale_since_us >= STALE_RESET_US) end_session(n);", ""),
  ("a good message restarts that clock", "    n->stale_since_us = 0;\n  } else if", "  } else if"),
  ("HELLO goes SILENT", "  (void)gate_set_mode(MODE_SILENT, 0U);\n  if (takeover) {", "  if (takeover) {"),
  ("HELLO replay", "if (m->t_us <= n->seen[slot].t_us) {", "if (false) {"),
  ("new session number", "while (session == 0 || session == old) session++;", "while (session == 0) session++;"),
  ("HELLO drops batched CAN", "  n->welcome_nonce = nonce;\n  n->can_used = 0;", "  n->welcome_nonce = nonce;"),
  ("nothing batched before WELCOME", "n->rx.session == 0 || n->welcome_pending || f->len", "n->rx.session == 0 || f->len"),
  ("end of session goes SILENT", "static void end_session(node_t *n) {\n  (void)gate_set_mode(MODE_SILENT, 0U);", "static void end_session(node_t *n) {"),
  ("alternative experience in a car mode", "    (void)gate_set_mode(MODE_SILENT, 0U);  // it can only change outside car modes\n", ""),
  ("CAN_TX bus", "    f.bus = c.bus;", "    f.bus = 0;"),
  ("CAN_TX FD flag", "    f.fd = (c.flags & OPL_CAN_FD) != 0;", "    f.fd = false;"),
  ("CAN_TX extended flag", "    f.extended = c.extended;\n    f.fd", "    f.extended = false;\n    f.fd"),
  ("full queue is not echoed", "      n->info.tx_queue_full++;", "      queue_can(n, &f, OPL_CAN_RETURNED);"),
  ("sequence number never wraps", "  if (n->tx_seq == UINT32_MAX) {\n    end_session(n);\n    return;\n  }\n", ""),
  ("SET_SAFETY is no heartbeat", "        on_set_safety(&v);\n", "        on_set_safety(&v);\n        gate_heartbeat(true, 0);\n"),
  ("MODEL_CMD is no heartbeat", "        n->info.model_cmds++;", "        n->info.model_cmds++; gate_heartbeat(true, 0);"),
  ("PING is no heartbeat", "const opl_pong_t pong = {m.seq, m.t_us};", "const opl_pong_t pong = {m.seq, m.t_us}; gate_heartbeat(true, 0);"),
  ("CAN_TX is no heartbeat", "      on_can_tx(n, &m);", "      on_can_tx(n, &m); gate_heartbeat(true, 0);"),
  ("engaged is passed on", "gate_heartbeat(engaged, ", "gate_heartbeat(true, "),
  ("heartbeat age is passed on", "gate_heartbeat(engaged, (uint32_t)late);", "gate_heartbeat(engaged, 0);"),
  ("link release counts from the send", "n->last_heartbeat_us = now - late;", "n->last_heartbeat_us = now;"),
  ("link release needs the relay", "n->link_release_us != 0 && s.relay_intercept &&", "n->link_release_us != 0 &&"),
  ("changes are sent at once", "(status_changed(&s, &n->shown) && now", "(false && now"),
  ("a new release reason is a change", " || a->release_reason != b->release_reason;", ";"),
  ("HEALTH carries the reason", ".release_reason = s->release_reason,", ""),
  ("HEALTH carries failed forwards", "    .fwd_failed = s->fwd_failed,\n", ""),
]


def run(index: int):
  rule, old, new = MUTANTS[index]
  source = (NODE / "node.c").read_text()
  if old and source.count(old) != 1:
    return rule, f"INVALID: pattern occurs {source.count(old)} times", False
  folder = BUILD / str(index)
  folder.mkdir(parents=True, exist_ok=True)
  (folder / "node.c").write_text(source.replace(old, new) if old else source)
  cc = [os.environ.get("CC", "cc"), "-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-DGATE_CAR_TX_ENABLED=1",
        f"-I{folder}", *[f"-I{ROOT / d}" for d in ("firmware/gate", "firmware/node", "firmware/sim", "link")]]
  objects = [TESTS / "test_node.c", TESTS / "peek.c", ROOT / "firmware/sim/car.c", ROOT / "link/opl_proto.c",
             ROOT / "link/opl_client.c", BUILD / "gate.o"]
  p = subprocess.run([*cc, "-std=gnu11", *objects, "-o", folder / "test"], capture_output=True, text=True)
  if p.returncode:
    return rule, "INVALID: mutant does not compile\n" + p.stderr[-800:], False
  try:
    p = subprocess.run([folder / "test"], capture_output=True, text=True, timeout=300)
  except subprocess.TimeoutExpired:
    return rule, "caught: timed out", True
  if p.returncode == 0:
    return rule, "SURVIVED: every check passed", False
  failed = [line.split("tests/")[-1][:90] for line in p.stdout.splitlines() if line.startswith("FAIL")]
  return rule, f"caught: {failed[0] if failed else 'crashed, exit ' + str(p.returncode)}", True


def main():
  BUILD.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as tmp:
    flags = ["-std=gnu11", "-Os", "-funsigned-char", "-ffp-contract=fast", "-g", "-fsanitize=address,undefined", "-DGATE_CAR_TX_ENABLED=1"]
    cc = os.environ.get("CC", "cc")
    probe = subprocess.run([cc, "-Werror", "-fsingle-precision-constant", "-x", "c", "-c", "/dev/null", "-o", f"{tmp}/p.o"], capture_output=True)
    if probe.returncode == 0:
      flags.append("-fsingle-precision-constant")
    subprocess.check_call([cc, *flags, f"-I{ROOT / 'firmware/gate'}", f"-I{ROOT / 'firmware/gate/vendor'}", "-c",
                           ROOT / "firmware/gate/gate.c", "-o", BUILD / "gate.o"])
  # a test that fails on the unchanged node would "catch" everything
  MUTANTS.append(("(unchanged node)", "", ""))
  _, result, _ = run(len(MUTANTS) - 1)
  MUTANTS.pop()
  if not result.startswith("SURVIVED"):
    print(f"the unchanged node fails: {result}")
    return 1
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
    results = list(pool.map(run, range(len(MUTANTS))))
  for rule, result, _ in results:
    print(f"  {rule:42s} {result}")
  caught = sum(ok for _, _, ok in results)
  print(f"mutation check: {caught}/{len(results)} broken rules caught")
  return 0 if caught == len(results) else 1


if __name__ == "__main__":
  sys.exit(main())
