"""Shared by the Python test scripts. Environment: BUILD (scratch folder), OPENDBC (upstream clone, pinned commit)."""
import os
import platform
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
ROOT = SIM_DIR.parent.parent
BUILD = Path(os.environ.get("BUILD", SIM_DIR / "build")).resolve()
OPENDBC = Path(os.environ.get("OPENDBC", BUILD / "opendbc")).resolve()
KEY_FILE = BUILD / "test.key"
OTHER_KEY_FILE = BUILD / "wrong.key"


def now_us() -> int:
  return time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000


def shared_lib(name: str, sources: list, include: list) -> Path:
  out = BUILD / f"lib{name}{'.dylib' if platform.system() == 'Darwin' else '.so'}"
  newest = max(Path(s).stat().st_mtime for s in sources)
  if not out.exists() or out.stat().st_mtime < newest:
    tmp = out.with_suffix(f".{os.getpid()}")
    subprocess.check_call(["cc", "-std=c11", "-O2", "-fPIC", "-shared", *[f"-I{i}" for i in include],
                           *map(str, sources), "-lm", "-o", str(tmp)])
    tmp.replace(out)
  return out


def prepare():
  """Builds the simulator and writes the two key files, once per BUILD folder."""
  BUILD.mkdir(parents=True, exist_ok=True)
  for path in (KEY_FILE, OTHER_KEY_FILE):
    if not path.exists():
      path.write_text(os.urandom(32).hex() + "\n")
  if not os.environ.get("NO_BUILD"):  # run_tests.sh builds once, then runs scripts in parallel
    subprocess.check_call([str(SIM_DIR / "build.sh"), str(BUILD / "sim")])


def free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    s.bind(("127.0.0.1", 0))
    return s.getsockname()[1]


class Child:
  """A line-oriented subprocess. Lines are read by a thread and kept, so nothing is lost between two waits."""
  def __init__(self, argv: list, env: dict | None = None):
    self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                              env={**os.environ, **(env or {})})
    self.lines: list[str] = []
    self.q: queue.Queue = queue.Queue()
    self.t = threading.Thread(target=self._read, daemon=True)
    self.t.start()

  def _read(self):
    for line in self.p.stdout:
      self.lines.append(line.rstrip("\n"))
      self.q.put(line.rstrip("\n"))
    self.q.put(None)

  def send(self, line: str):
    self.p.stdin.write(line + "\n")
    self.p.stdin.flush()

  def wait_line(self, match, timeout: float = 8.0, start: int = 0) -> str:
    """First line at index >= start for which match(line) is true."""
    end = time.monotonic() + timeout
    i = start
    while True:
      while i < len(self.lines):
        if match(self.lines[i]):
          return self.lines[i]
        i += 1
      left = end - time.monotonic()
      if left <= 0 or (self.p.poll() is not None and i >= len(self.lines)):
        raise TimeoutError(f"no matching line from {self.p.args[0]}; last lines: {self.lines[-12:]}")
      try:
        self.q.get(timeout=min(left, 0.05))
      except queue.Empty:
        pass

  def close(self):
    if self.p.poll() is None:
      self.p.kill()
    self.p.wait()


class Sim(Child):
  def __init__(self, *options: str, port: int | None = None):
    self.port = port or free_port()
    super().__init__([str(BUILD / "sim"), "-k", str(KEY_FILE), "-p", str(self.port), *options])
    self.wait_line(lambda s: " ready " in s)

  def cmd(self, line: str):
    """Returns the simulator's time at which the command took effect."""
    start = len(self.lines)
    self.send(line)
    name = line.split()[0]
    got = self.wait_line(lambda s: s.startswith("ev ") and s.endswith(f" did {name}"), start=start)
    return int(got.split()[1])

  def stats(self) -> dict:
    start = len(self.lines)
    self.send("stats")
    f = self.wait_line(lambda s: s.startswith("stats "), start=start).split()
    out = {"t": int(f[1])}
    for item in f[2:]:
      k, v = item.split("=")
      out[k] = float(v) if "." in v else int(v)
    return out

  def events(self, start: int = 0):
    """(time_us, name, value) for every event line from index start."""
    out = []
    for s in self.lines[start:]:
      f = s.split()
      if f and f[0] == "ev":
        out.append((int(f[1]), f[2], f[3] if len(f) > 3 else ""))
    return out

  def first(self, name: str, value: str, after_us: int, timeout: float = 8.0) -> int:
    """Time of the first event name=value at or after after_us."""
    def match(s):
      f = s.split()
      return len(f) > 3 and f[0] == "ev" and f[2] == name and f[3] == value and int(f[1]) >= after_us
    return int(self.wait_line(match, timeout).split()[1])


class PhoneProc(Child):
  def __init__(self, port: int, *options: str, key: Path | None = None):
    super().__init__([sys.executable, str(SIM_DIR / "phone.py"), "--port", str(port), "--key", str(key or KEY_FILE), *options],
                     env={"BUILD": str(BUILD), "OPENDBC": str(OPENDBC), "PYTHONDONTWRITEBYTECODE": "1"})
    self.wait_line(lambda s: s.startswith("ph ") and " started" in s, timeout=30)

  def stats(self) -> dict:
    start = len(self.lines)
    self.send("stats")
    f = self.wait_line(lambda s: " stats " in s, start=start).split()
    return {k: int(v) for k, v in (item.split("=") for item in f[3:])}


class Proxy:
  """A man in the middle between phone and bridge. Records what the phone sends; can swallow it or send it again."""
  def __init__(self, bridge_port: int):
    self.bridge = ("127.0.0.1", bridge_port)
    self.front = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.front.bind(("127.0.0.1", 0))
    self.back = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.back.bind(("127.0.0.1", 0))
    self.port = self.front.getsockname()[1]
    self.phone = None
    self.from_phone: list[bytes] = []
    self.from_bridge: list[bytes] = []
    self.swallow = False   # record the phone's datagrams and deliver none
    self.running = True
    self.threads = [threading.Thread(target=f, daemon=True) for f in (self._up, self._down)]
    for s in (self.front, self.back):
      s.settimeout(0.05)
    for t in self.threads:
      t.start()

  def _up(self):
    while self.running:
      try:
        data, self.phone = self.front.recvfrom(2048)
      except OSError:
        continue
      self.from_phone.append(data)
      if not self.swallow:
        self.back.sendto(data, self.bridge)

  def _down(self):
    while self.running:
      try:
        data, _ = self.back.recvfrom(2048)
      except OSError:
        continue
      self.from_bridge.append(data)
      if self.phone:
        self.front.sendto(data, self.phone)

  def close(self):
    self.running = False
    for t in self.threads:
      t.join(1)
    self.front.close()
    self.back.close()
