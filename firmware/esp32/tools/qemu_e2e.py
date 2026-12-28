#!/usr/bin/env python3
"""The bridge firmware itself (simulated car, QEMU Ethernet) against firmware/sim/phone.py over UDP.
usage: qemu_e2e.py BUILD_DIR KEYFILE    environment: BUILD (host scratch), OPENDBC (pinned clone); run with the sim's Python.
The build needs sdkconfig.qemu_e2e, car modes enabled and KEYFILE as its key. QEMU timing is not the chip's."""
import socket
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUILD, Child, PhoneProc, free_port  # noqa: E402
from qemu import command  # noqa: E402

build, key = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
BUILD.mkdir(parents=True, exist_ok=True)
port = free_port()
socket_dir = tempfile.TemporaryDirectory()  # a unix socket path has to be short
monitor_path = f"{socket_dir.name}/monitor"
fw = Child(command(build, "esp32", port, monitor_path))
phone = None


def network(state: str):
  """Plugs ("on") or unplugs ("off") the emulated network cable."""
  with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(10)
    s.connect(monitor_path)
    reply = b""
    while b"(qemu)" not in reply:
      reply += s.recv(4096)
    s.sendall(f"set_link n0 {state}\n".encode())
    reply = b""
    while b"(qemu)" not in reply:
      reply += s.recv(4096)
    assert b"Error" not in reply and b"not found" not in reply, reply


def wait(text, timeout=30.0, start=0):
  line = fw.wait_line(lambda s: text in s, timeout=timeout, start=start)
  print("fw |", line)
  return time.monotonic()


try:
  wait("hardware watchdog", 120)
  phone = PhoneProc(port, key=key)
  wait("mode=6")
  time.sleep(2.0)
  early = phone.stats()["rejected"]  # frames the phone sent before the car mode was confirmed
  n = len(fw.lines)
  fw.send("c")
  wait("controls=1", start=n)
  time.sleep(8.0)
  n = len(fw.lines)
  fw.send("s")
  wait("car steer_rx", start=n)
  st = phone.stats()
  print("phone:", st)
  assert st["returned"] > 0 and st["rejected"] == early <= 2, st
  # over 10 s of driving the gate's 500 ms (bus quiet) and 1 s (no CAN_TX) rules must not have fired in QEMU's timing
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
  wait("release=8", start=n)  # GATE_REL_HOST_QUIET, from the status line
  assert off < 0.8 and 0.7 < rel < 1.8, (off, rel)  # 300 ms and 1 s, with room for QEMU and the status line

  # QEMU does not reset its peripherals with the chip: no frame may arrive during the next boot (README.md)
  network("off")
  n = len(fw.lines)
  t0 = time.monotonic()
  fw.send("h")
  took = wait("rst:", 30, start=n) - t0
  for s in [s for s in fw.lines[n:] if s.strip()][:12]:
    print("fw |", s[:200])
  print(f"gate task hung: reset after {took * 1000:.0f} ms (host clock, QEMU)")
  wait("hardware watchdog", 120, start=n)  # it boots again
  network("on")

  n = len(fw.lines)
  fw.send("p")
  wait("panic: relay released", start=n)
  wait("rst:", 30, start=n)
  wait("hardware watchdog", 120, start=n)
  print("QEMU E2E PASS")
finally:
  for s in [s for s in fw.lines if " bridge: " in s][-4:]:
    print("fw |", s)
  if phone:
    phone.close()
  fw.close()
  socket_dir.cleanup()
