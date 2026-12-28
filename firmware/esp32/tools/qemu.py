#!/usr/bin/env python3
"""Runs a build in Espressif's QEMU. usage: qemu.py BUILD_DIR esp32|esp32s3 [--until TEXT] [--timeout S] [--udp HOSTPORT]
Makes the flash image with esptool, prints the console, stops at a line containing TEXT."""
import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path


def flash_image(build: Path, chip: str) -> Path:
  out = build / "qemu_flash.bin"
  idf = os.environ.get("IDF_PYTHON_ENV_PATH")  # esptool lives in IDF's Python, not necessarily in ours
  subprocess.run([str(Path(idf) / "bin" / "python") if idf else sys.executable, "-m", "esptool", "--chip", chip, "merge_bin", "--fill-flash-size", "4MB", "-o", str(out),
                  "@flash_args"], cwd=build, check=True, stdout=subprocess.DEVNULL)
  return out


def command(build: Path, chip: str, udp: int | None = None, monitor: str | None = None) -> list:
  """monitor: path of a unix socket for QEMU's monitor, where the network device is n0."""
  cmd = ["qemu-system-xtensa", "-nographic", "-machine", chip, "-drive", f"file={flash_image(build, chip)},if=mtd,format=raw"]
  if udp:
    cmd += ["-nic", f"user,id=n0,model=open_eth,hostfwd=udp:127.0.0.1:{udp}-:47800"]
  if monitor:
    cmd += ["-monitor", f"unix:{monitor},server,nowait"]
  return cmd


def main():
  p = argparse.ArgumentParser()
  p.add_argument("build")
  p.add_argument("chip", choices=["esp32", "esp32s3"])
  p.add_argument("--until", default="SELFTEST END")
  p.add_argument("--timeout", type=float, default=300)
  p.add_argument("--udp", type=int)
  a = p.parse_args()
  q = subprocess.Popen(command(Path(a.build).resolve(), a.chip, a.udp), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
  timer = threading.Timer(a.timeout, q.kill)
  timer.start()
  found = False
  for raw in q.stdout:
    line = raw.decode(errors="replace").rstrip("\r\n")
    print(line, flush=True)
    if a.until in line:
      found = True
      break
  timer.cancel()
  q.kill()
  q.wait()
  sys.exit(0 if found else 1)


if __name__ == "__main__":
  main()
