#!/usr/bin/env python3
"""The bridge firmware itself (simulated car, QEMU Ethernet) against firmware/sim/phone.py over UDP.
usage: qemu_e2e.py BUILD_DIR KEYFILE    environment: BUILD (host scratch), OPENDBC (pinned clone); run with the sim's Python.
The build needs sdkconfig.qemu_e2e, car modes enabled and KEYFILE as its key. QEMU timing is not the chip's."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUILD, Child, PhoneProc, free_port  # noqa: E402
from qemu import command  # noqa: E402

build, key = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
BUILD.mkdir(parents=True, exist_ok=True)
port = free_port()
fw = Child(command(build, "esp32", port))
phone = None


def wait(text, timeout=30.0, start=0):
  line = fw.wait_line(lambda s: text in s, timeout=timeout, start=start)
  print("fw |", line)
  return time.monotonic()


try:
  wait("hardware watchdog", 120)
  phone = PhoneProc(port, key=key)
  wait("mode=6")
  time.sleep(2.0)
  n = len(fw.lines)
  fw.send("c")
  wait("controls=1", start=n)
  time.sleep(8.0)
  n = len(fw.lines)
  fw.send("s")
  wait("car steer_rx", start=n)
  st = phone.stats()
  print("phone:", st)
  assert st["returned"] > 0 and st["rejected"] == 0, st
  held = not any("controls=0" in s or "relay (simulated) 0" in s for s in fw.lines[n:])
  assert held, "controls or relay dropped while driving"
  demo = [s for s in fw.lines if s.startswith("MODEL_CMD frame=")]
  assert demo, "no MODEL_CMD on the console"
  print(f"MODEL_CMD lines on the console: {len(demo)}, last: {demo[-1]}")

  n = len(fw.lines)
  t0 = time.monotonic()
  phone.p.kill()
  off = wait("controls=0", start=n) - t0
  rel = wait("relay (simulated) 0", start=n) - t0
  print(f"phone killed: controls off after {off * 1000:.0f} ms, relay released after {rel * 1000:.0f} ms (host clock, QEMU)")

  n = len(fw.lines)
  t0 = time.monotonic()
  fw.send("h")
  took = wait("rst:", 30, start=n) - t0
  for s in [s for s in fw.lines[n:] if s.strip()][:12]:
    print("fw |", s[:200])
  print(f"gate task hung: reset after {took * 1000:.0f} ms (host clock, QEMU)")
  wait("hardware watchdog", 120, start=n)
  n = len(fw.lines)
  fw.send("p")
  wait("panic: relay released", start=n)
  wait("rst:", 30, start=n)
  print("QEMU E2E PASS")
finally:
  for s in [s for s in fw.lines if " bridge: " in s][-4:]:
    print("fw |", s)
  if phone:
    phone.close()
  fw.close()
