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
  ("old messages dropped", "  if (age >= MAX_AGE_US) {", "  if (false) {"),
  ("age limit not doubled", "  if (age >= MAX_AGE_US) {", "  if (age >= 2 * MAX_AGE_US) {"),
  ("age limit not halved", "  if (age >= MAX_AGE_US) {", "  if (age >= MAX_AGE_US / 2) {"),
  ("echo not before the WELCOME", "h->echo_t_us < n->welcome_t_us || ", ""),
  ("echo never goes back", "h->echo_t_us < n->echo_t_us || ", ""),
  ("echo is of something sent", "h->echo_t_us > n->last_tx_t_us ||\n      ", ""),
  ("echo age is bounded", " || h->echo_age_us > ECHO_AGE_MAX_US) return false;", ") return false;"),
  ("echo age cannot exceed the time since", "  if (since_echo < h->echo_age_us) return false;\n", ""),
  ("margin for a fast phone clock", " + (h->echo_age_us >> 10);", ";"),
  ("echo age is taken off", "  *age = since_echo - h->echo_age_us;", "  *age = 0;"),
  ("the heartbeat before limits the age", " && since_sent - apart < *age) {", " && since_sent - apart < *age && now == 0) {"),
  ("only the smaller age counts", " && since_sent - apart < *age) {", ") {"),
  ("its age is carried on", "since_sent = n->beat_age_us + (now", "since_sent = (now"),
  ("carrying on ends", " && now - n->beat_echo_us <= CARRY_MAX_US) {", ") {"),
  ("margin for a fast clock when carried on", " + (apart >> 10);", ";"),
  ("other messages need a heartbeat", "if (!n->beat_seen || now - n->beat_rx_us > BEAT_RECENT_US) return false;", "if (!n->beat_seen) { *age = 0; return true; }"),
  ("the heartbeat must be recent", " || now - n->beat_rx_us > BEAT_RECENT_US) return false;", ") return false;"),
  ("phone time near the heartbeat", "  if (after > (int64_t)BEAT_RECENT_US || after < -(int64_t)BEAT_RECENT_US) return false;\n", ""),
  ("the heartbeat's own age is added", "(n->beat_age_us + (now - n->beat_rx_us)) - after;", "(now - n->beat_rx_us) - after;"),
  ("time since the message counts", "  const int64_t a = (int64_t)(n->beat_age_us + (now - n->beat_rx_us)) - after;", "  const int64_t a = (int64_t)(n->beat_age_us + (now - n->beat_rx_us)) - (after < 0 ? after : 0) - (int64_t)(now - n->beat_rx_us);"),
  ("window does not move on an old message", "  opl_heartbeat_t beat = {0};\n", "  n->rx = rx;\n  opl_heartbeat_t beat = {0};\n"),
  ("window moves", "  n->rx = rx;\n  n->info.rx_accepted++;", "  n->info.rx_accepted++;"),
  ("only old messages end the session", "  if (now - n->stale_since_us >= STALE_RESET_US) end_session(n);", ""),
  ("a good message restarts that clock", "  if (m.type != OPL_PING) n->stale_since_us = 0;\n", ""),
  ("that clock restarts after a pause", " || now - n->stale_last_us >= STALE_RESET_US) n->stale_since_us = now;", ") n->stale_since_us = now;"),
  ("a new session forgets the heartbeat", "  n->beat_seen = false;\n", ""),
  ("version reply is limited", " ||\n      !bucket_take(&n->hello_bucket, now_us(n))) return 0;", ") return 0;"),
  ("version reply only to a HELLO", "buf[3] != OPL_HELLO ||", ""),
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
  ("engaged is passed on", "gate_heartbeat(beat.engaged, ", "gate_heartbeat(true, "),
  ("heartbeat age is passed on", "gate_heartbeat(beat.engaged, (uint32_t)age);", "gate_heartbeat(beat.engaged, 0);"),
  ("link release counts from the send", "n->last_heartbeat_us = now - age;", "n->last_heartbeat_us = now;"),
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
  if p.returncode == 0:  # then the long drives
    objects[0:2] = [TESTS / "test_drive.c", folder / "node.c"]
    objects[-1] = BUILD / "gate_drive.o"
    fast = [a for a in cc if not a.startswith(("-g", "-O", "-f"))]
    subprocess.check_call([*fast, "-O2", "-std=gnu11", *objects, "-o", folder / "drive"])
    try:
      p = subprocess.run([folder / "drive"], capture_output=True, text=True, timeout=300)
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
    subprocess.check_call([cc, *[f for f in flags if not f.startswith(("-g", "-fsanitize"))], f"-I{ROOT / 'firmware/gate'}",
                           f"-I{ROOT / 'firmware/gate/vendor'}", "-c", ROOT / "firmware/gate/gate.c", "-o", BUILD / "gate_drive.o"])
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
