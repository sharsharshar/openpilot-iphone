#!/usr/bin/env python3
"""Breaks one platform rule at a time and expects run_tests.sh to fail. usage: mutate.py BUILD_DIR"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MUTANTS = [
  ("can_bus.c", "b->node != NULL && !held(b) && (want_silent || !b->listen_only)", "b->node != NULL",
   "a controller that exists can intercept"),
  ("can_bus.c", "b->held_until = now +", "if (went_off) b->held_until = now +", "a stuck transmit does not hold"),
  ("can_bus.c", "if (went_off || stuck(b, now)) {", "if (went_off || (stuck(b, now) && i < 0)) {", "a stuck transmit is not noticed"),
  ("can_bus.c", "return can_take_part(bus_of(0)) && can_take_part(bus_of(2));",
   "return (can_take_part(bus_of(0)) && can_take_part(bus_of(2))) || true;", "always able"),
  ("app_main.c", "      gate_tick();        //", "      //", "a hold is not reported as the reason"),
  ("net.c", "if (session != now.session ||", "if ((session != now.session && session == 0) ||", "any session is queued"),
  ("net.c", " || p->peer.ip != now.peer.ip || p->peer.port != now.peer.port) return NULL;", ") return NULL;", "any sender is queued"),
  ("net.c", "if (b[3] == OPL_HELLO) return hello_queue;", "if (b[3] == OPL_HELLO) return in_queue;", "HELLOs share the peer's queue"),
]


def main():
  build = Path(sys.argv[1]).resolve()
  survived = 0
  for i, (name, old, new, what) in enumerate(MUTANTS):
    tree = build / f"mutant{i}"
    shutil.rmtree(tree, ignore_errors=True)
    for d in ("firmware/esp32/main", "firmware/gate", "firmware/node", "firmware/sim", "link"):
      shutil.copytree(ROOT / d, tree / d, ignore=shutil.ignore_patterns("build", "tests", "__pycache__"))
    f = tree / "firmware/esp32/main" / name
    text = f.read_text()
    assert text.count(old) == 1, f"mutant does not apply: {what}"
    f.write_text(text.replace(old, new))
    r = subprocess.run([HERE / "run_tests.sh", f"SRC={tree}", f"BUILD={tree}/out"], capture_output=True, text=True)
    caught = r.returncode != 0 and "platform host test FAILED" in r.stdout
    survived += not caught
    failed = [s.split()[0] for s in r.stdout.splitlines() if s.endswith(" FAIL")]
    print(f"{'caught  ' if caught else 'SURVIVED'} {what}: {' '.join(failed)}")
    if not caught:
      print(r.stdout[-1500:], r.stderr[-1500:])
  print(f"{len(MUTANTS) - survived}/{len(MUTANTS)} platform mutants caught")
  sys.exit(survived != 0)


if __name__ == "__main__":
  main()
