"""Builds gate.c with the test HAL and wraps it. Environment: OPENDBC (upstream clone), BUILD (scratch), GATE_SRC (mutants)."""
import atexit
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cffi import FFI

TESTS = Path(__file__).resolve().parent
GATE = TESTS.parent
BUILD = Path(os.environ.get("BUILD", TESTS / "build")).resolve()
OPENDBC = Path(os.environ.get("OPENDBC", BUILD / "opendbc")).resolve()
sys.path.insert(0, str(OPENDBC))

SILENT, HONDA_NIDEC, TOYOTA, ELM327, ALLOUTPUT, TESLA, NOOUTPUT, VW_MQB, HYUNDAI_CANFD, MG = 0, 1, 2, 3, 17, 10, 19, 15, 28, 38
OK, ERR_LOCKED, ERR_MODE, ERR_FAULT, ERR_ESTOP, ERR_HARDWARE, ERR_HEARTBEAT = 0, -1, -2, -3, -4, -5, -6
REL_NONE, REL_HOST, REL_HEARTBEAT, REL_ESTOP, REL_FAULT, REL_HARDWARE, REL_BUS_QUIET, REL_FWD_FAIL, REL_HOST_QUIET = range(9)
BUS_QUIET_US, HOST_QUIET_US, FWD_FAIL_MAX, HOST_REFUSED_US = 500_000, 1_000_000, 10, 5_000_000
BODY, NISSAN = 27, 14
GRACE_US, ECHO_US, SPAN_US, ECHO_COUNT, ECHO_ADDRS = 30_000, 5_000, 50_000, 8, 3
# the release rules off: what is left is panda plus the stale link, e-stop and fault rules
NO_RELEASE = ("GATE_BUS_QUIET_US=0u", "GATE_HOST_QUIET_US=0u", "GATE_FWD_FAIL_MAX=0u")
SENT, BLOCKED, TX_SILENT, BAD_FRAME, QUEUE_FULL = 0, 1, 2, 3, 4
F_REDUNDANCY, F_RELAY, F_TICK, F_INTERNAL = 1, 2, 4, 8
STALE_US, LATE_US, SEC = 300_000, 375_000, 1_000_000


def host_flags() -> list[str]:
  # as close to what gate.c gets on the ESP32 as a host compiler allows: unsigned char, fused multiply-add, single-precision constants
  flags = ["-std=gnu11", "-Os", "-g", "-fPIC", "-fsingle-precision-constant", "-funsigned-char", "-ffp-contract=fast",
           "-Wall", "-Wextra", "-Wstrict-prototypes", "-Werror", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
  if platform.machine() == "x86_64" and " fma " in Path("/proc/cpuinfo").read_text():
    flags.append("-mfma")
  return flags


def build(car_tx: bool | None = True, src: str | None = None, defines: tuple = ()) -> Path:
  """car_tx None leaves GATE_CAR_TX_ENABLED at the header's default."""
  BUILD.mkdir(parents=True, exist_ok=True)
  src = src or os.environ.get("GATE_SRC") or str(GATE / "gate.c")
  fd, out = tempfile.mkstemp(suffix=".so", dir=BUILD)
  os.close(fd)
  define = [] if car_tx is None else [f"-DGATE_CAR_TX_ENABLED={int(car_tx)}"]
  define += [f"-D{d}" for d in defines]
  subprocess.check_call(["cc", *host_flags(), *define, "-shared", "-Wl,-Bsymbolic", f"-I{GATE}", f"-I{GATE / 'vendor'}",
                         src, str(TESTS / "harness.c"), "-o", out])
  atexit.register(lambda: Path(out).unlink(missing_ok=True))
  return Path(out)


ffi = FFI()
ffi.cdef("""
typedef struct { uint32_t addr; bool extended, fd; uint8_t bus, len; uint8_t data[64]; } gate_frame_t;
typedef struct {
  uint16_t mode, param;
  int alternative_experience;
  bool controls_allowed, silent, relay_intercept, heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked;
  uint32_t faults, tx_sent, tx_blocked, rx_invalid, uptime_s, fwd_failed;
  uint16_t release_reason;
} gate_status_t;
void gate_tick(void);
void gate_on_can_rx(const gate_frame_t *f);
int gate_can_tx(const gate_frame_t *f);
void gate_heartbeat(bool engaged, uint32_t age_us);
int gate_set_mode(uint16_t mode, uint16_t param);
int gate_set_alternative_experience(int v);
void gate_set_ignition_line(bool on);
void gate_set_estop(bool pressed);
void gate_get_status(gate_status_t *out);
void th_init(uint32_t start_us, int missing);
void th_set_now(uint32_t t);
void th_set_send_ok(bool ok);
void th_set_fail_mask(unsigned mask);
void th_set_intercept(int v);
int th_sent_count(void);
void th_sent_get(int i, gate_frame_t *out);
void th_sent_clear(void);
bool th_relay(void);
bool th_silent(void);
bool th_bad_ctx(void);
const char *th_events(void);
void th_events_clear(void);
int th_sizeof_frame(void);
int th_sizeof_status(void);
void th_corrupt_controls(int copy);
void th_corrupt_mode(int copy, uint16_t mode);
void th_corrupt_redundant(void);
int th_tx_list_len(void);
bool th_fwd_probe_is_pure(int i);
""")


def load_fresh(path: Path):
  """A copy under a new name, so that every global in the library starts from zero."""
  fd, copy = tempfile.mkstemp(suffix=".so", dir=BUILD)
  os.close(fd)
  shutil.copyfile(path, copy)
  lib = ffi.dlopen(copy)
  os.unlink(copy)
  assert lib.th_sizeof_frame() == ffi.sizeof("gate_frame_t") and lib.th_sizeof_status() == ffi.sizeof("gate_status_t")
  return lib


def frame(addr: int, bus: int = 0, data: bytes = bytes(8), fd: bool = False, extended: bool | None = None, length: int | None = None):
  f = ffi.new("gate_frame_t *")
  f.addr, f.bus, f.fd = addr, bus, fd
  f.extended = addr >= 0x800 if extended is None else extended
  f.len = len(data) if length is None else length
  ffi.buffer(f.data)[:len(data)] = data
  return f


def from_packet(msg):
  """An upstream CANPacket_t as a gate frame."""
  from opendbc.safety import DLC_TO_LEN
  n = DLC_TO_LEN[msg[0].data_len_code]
  # upstream's test packets leave fd clear; anything longer than 8 bytes can only be CAN FD on a real bus
  return frame(msg[0].addr, msg[0].bus, bytes(msg[0].data[0:n]), bool(msg[0].fd) or n > 8, bool(msg[0].extended))


class Gate:
  """The library plus its clock. run() ticks the way firmware would."""
  def __init__(self, path: Path, start_us: int = 10 * SEC, missing: int = 0):
    self.lib = load_fresh(path)
    self.t = start_us
    self.lib.th_init(start_us & 0xFFFFFFFF, missing)

  def at(self, t: int):
    self.t = t
    self.lib.th_set_now(t & 0xFFFFFFFF)

  def advance(self, us: int):
    self.at(self.t + us)

  def tick(self):
    self.lib.gate_tick()

  def hb(self, engaged: bool = False, age: int = 0):
    self.lib.gate_heartbeat(engaged, age)

  def set_mode(self, mode: int, param: int = 0) -> int:
    """A heartbeat, then the mode: a car mode is refused without one."""
    self.hb()
    return self.lib.gate_set_mode(mode, param)

  def run(self, us: int, step: int = 10_000, heartbeat: bool | None = None, every=None):
    """Advance by us, ticking each step. heartbeat True/False sends that 'engaged' value each step; every() runs each step."""
    end = self.t + us
    while self.t < end:
      self.advance(min(step, end - self.t))
      if heartbeat is not None:
        self.lib.gate_heartbeat(heartbeat, 0)
      self.tick()
      if every is not None:
        every()

  @property
  def status(self):
    s = ffi.new("gate_status_t *")
    self.lib.gate_get_status(s)
    return s

  def tx(self, msg_or_frame) -> int:
    f = msg_or_frame if ffi.typeof(msg_or_frame).item.cname == "gate_frame_t" else from_packet(msg_or_frame)
    return self.lib.gate_can_tx(f)

  def rx(self, msg_or_frame):
    if not isinstance(msg_or_frame, ffi.CData) or ffi.typeof(msg_or_frame).item.cname != "gate_frame_t":
      msg_or_frame = from_packet(msg_or_frame)
    self.lib.gate_on_can_rx(msg_or_frame)

  def sent(self) -> list:
    out = []
    for i in range(self.lib.th_sent_count()):
      f = ffi.new("gate_frame_t *")
      self.lib.th_sent_get(i, f)
      out.append((f.addr, f.bus, bytes(f.data[0:f.len]), bool(f.fd), bool(f.extended)))
    self.lib.th_sent_clear()
    return out

  def events(self) -> str:
    e = ffi.string(self.lib.th_events()).decode()
    self.lib.th_events_clear()
    return e
