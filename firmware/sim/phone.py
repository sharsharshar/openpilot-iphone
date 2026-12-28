#!/usr/bin/env python3
"""A process that plays the phone: the app's link core (link/opl_client.c) and opendbc's own Ford CarState and CarController.
Desired curvature and acceleration come from a sine or from the recorded model outputs parsed by core/opcore.c.

Commands on stdin: hang, unhang (the pipeline stops, the link stays), mute, unmute (no CAN_TX), stats, quit."""
import argparse
import math
import os
import select
import socket
import struct
import sys
import time

from cffi import FFI

from common import BUILD, OPENDBC, ROOT, now_us, shared_lib

sys.path.insert(0, str(OPENDBC))
from opendbc.car import structs  # noqa: E402
from opendbc.car.can_definitions import CanData  # noqa: E402
from opendbc.car.ford.interface import CarInterface  # noqa: E402
from opendbc.car.ford.values import CAR  # noqa: E402

SAFETY_SILENT, SAFETY_FORD = 0, 6
STEER, ACC = 0x3D3, 0x186
CAN_FD, CAN_RETURNED, CAN_REJECTED = 1, 2, 4
EV_CONNECTED, EV_HEALTH, EV_CAN_RX, EV_VERSION = 1, 2, 4, 6
DT = 0.01
OP_OUT_LEN = 2580

ffi = FFI()
ffi.cdef("""
typedef struct { uint32_t phone_nonce, session, capabilities; uint8_t can_bus_count, locked; } opl_welcome_t;
typedef struct {
  uint16_t mode, param; int32_t alternative_experience;
  bool controls_allowed, silent, relay_intercept, heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked;
  uint16_t release_reason;
  uint32_t faults, tx_sent, tx_blocked, rx_invalid, uptime_s, fwd_failed;
  uint32_t link_rx_accepted, link_rx_bad, link_rx_bad_session, link_rx_replay, link_heartbeats, link_model_cmds;
} opl_health_t;
typedef struct { uint32_t frame_id; float desired_curvature, desired_accel, v_ego_used; uint8_t should_stop, valid; uint16_t age_ms; } opl_model_cmd_t;
typedef struct { float v_ego; uint8_t v_ego_valid, brake, gas, cruise_engaged; } opl_car_state_t;
typedef struct { uint16_t mode, param, alternative_experience; } opl_set_safety_t;
typedef struct { uint32_t addr; bool extended; uint8_t bus, flags, len; uint8_t data[64]; } opl_can_frame_t;
typedef struct { const uint8_t *p; size_t len, off; uint8_t left; } opl_can_iter_t;
bool opl_can_append(uint8_t *buf, size_t cap, size_t *used, const opl_can_frame_t *f);
bool opl_can_next(opl_can_iter_t *it, opl_can_frame_t *out);
bool opl_key_parse(const uint8_t *file, size_t len, uint8_t *key);
typedef struct { uint32_t hello_retry_us, link_timeout_us, heartbeat_period_us, alive_max_age_us, ping_period_us; } opl_client_config_t;
opl_client_config_t opl_client_default_config(void);
typedef struct {
  int kind; int error; opl_welcome_t welcome; opl_health_t health; opl_car_state_t car_state; opl_can_iter_t can; uint32_t rtt_us;
} opl_event_t;
typedef struct { uint32_t tx, rx_accepted, rx_dropped, heartbeats_sent, heartbeats_held, sessions; } opl_client_counters_t;
typedef struct opl_client opl_client_t;
size_t opl_client_size(void);
void opl_client_init(opl_client_t *c, const opl_client_config_t *cfg, const uint8_t *key);
void opl_client_start(opl_client_t *c, uint64_t now_us, uint32_t random);
int opl_client_state(const opl_client_t *c);
void opl_client_alive(opl_client_t *c, uint64_t at_us, bool engaged);
size_t opl_client_poll(opl_client_t *c, uint64_t now_us, uint8_t *out, size_t cap);
void opl_client_on_datagram(opl_client_t *c, uint64_t now_us, const uint8_t *buf, size_t len, opl_event_t *ev);
size_t opl_client_model_cmd(opl_client_t *c, uint64_t now_us, const opl_model_cmd_t *cmd, uint8_t *out, size_t cap);
size_t opl_client_set_safety(opl_client_t *c, uint64_t now_us, const opl_set_safety_t *s, uint8_t *out, size_t cap);
size_t opl_client_can_tx(opl_client_t *c, uint64_t now_us, const uint8_t *payload, size_t len, uint8_t *out, size_t cap);
void opl_client_get_counters(const opl_client_t *c, opl_client_counters_t *out);

typedef struct {
  float desired_curvature, desired_accel; int should_stop;
  float plan_pos[33][3], plan_vel[33][3], lane_lines[4][33][2], lane_line_probs[4], road_edges[2][33][2];
  float lead_prob, lead_x, lead_y, lead_v;
} op_result_t;
void op_parse_outputs(const float *outputs, float v_ego, float lat_action_t, float long_action_t,
                      const op_result_t *prev, op_result_t *out);
""")


class RecordedModel:
  """fixtures/real_outputs_f32.bin (40 steps at 20 Hz of real road video) through core/opcore.c, repeated."""
  def __init__(self):
    self.lib = ffi.dlopen(str(shared_lib("opcore", [ROOT / "core" / "opcore.c"], [ROOT / "core"])))
    raw = (ROOT / "fixtures" / "real_outputs_f32.bin").read_bytes()
    self.steps = [raw[i:i + 4 * OP_OUT_LEN] for i in range(0, len(raw), 4 * OP_OUT_LEN)]
    self.res = [ffi.new("op_result_t *"), ffi.new("op_result_t *")]
    self.i = 0

  def __call__(self, v_ego: float):
    out = ffi.new("float[]", OP_OUT_LEN)
    ffi.memmove(out, self.steps[self.i % len(self.steps)], 4 * OP_OUT_LEN)
    res, prev = self.res[self.i % 2], self.res[1 - self.i % 2]
    self.lib.op_parse_outputs(out, v_ego, 0.2, 0.5, prev if self.i else ffi.NULL, res)
    self.i += 1
    return res.desired_curvature, res.desired_accel


def sine_model():
  t0 = time.monotonic()

  def f(v_ego: float):
    t = time.monotonic() - t0
    # up to about 1 m/s2 sideways and 0.5 m/s2 along
    return 1.0 / max(v_ego, 8.0) ** 2 * math.sin(2 * math.pi * t / 4), 0.5 * math.sin(2 * math.pi * t / 6)
  return f


class Phone:
  def __init__(self, host: str, port: int, key_file, model="sine", set_mode=True, resume=False, resync=False):
    self.lib = ffi.dlopen(str(shared_lib("opl", [ROOT / "link" / "opl_client.c", ROOT / "link" / "opl_proto.c"], [ROOT / "link"])))
    key = ffi.new("uint8_t[32]")
    data = open(key_file, "rb").read()
    assert self.lib.opl_key_parse(data, len(data), key), "bad key file"
    self._mem = ffi.new("uint64_t[]", self.lib.opl_client_size() // 8 + 1)   # cffi frees it with this object
    self.client = ffi.cast("opl_client_t *", self._mem)
    cfg = ffi.new("opl_client_config_t *", self.lib.opl_client_default_config())
    self.lib.opl_client_init(self.client, cfg, key)
    self.lib.opl_client_start(self.client, now_us(), struct.unpack("<I", os.urandom(4))[0])
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    self.sock.connect((host, port))
    self.sock.setblocking(False)
    self.out = ffi.new("uint8_t[1472]")
    self.ev = ffi.new("opl_event_t *")

    self.CP = CarInterface.get_non_essential_params(CAR.FORD_ESCAPE_MK4)
    self.CI = CarInterface(self.CP)
    self.model = RecordedModel() if model == "real" else sine_model()
    self.set_mode, self.resume, self.resync = set_mode, resume, resync
    self.mode_confirmed = False
    self.next_set_us = 0
    self.health = None
    self.mismatch = False
    self.CS = None
    self.engaged = False
    self.hung = False
    self.send_control = True    # False: no CAN_TX from the controller (a test sends its own)
    self.beat = True            # False: the step keeps running and sends no heartbeat
    self.desired = (0.0, 0.0)
    self.frame = 0
    self.verdict = {}           # (addr, "returned"/"rejected") -> count
    self.n = {"sessions": 0, "can_tx_frames": 0, "can_rx_frames": 0, "resyncs": 0}
    self.log = lambda s: None

  # ---- link ----
  def _send(self, n: int):
    if n:
      try:
        self.sock.send(ffi.buffer(self.out, n)[:])
      except OSError:
        pass  # nobody listens right now

  def receive(self) -> list:
    frames = []
    while True:
      try:
        data = self.sock.recv(2048)
      except (BlockingIOError, ConnectionRefusedError):
        return frames
      buf = ffi.new("uint8_t[]", data)   # the CAN iterator points into it
      self.lib.opl_client_on_datagram(self.client, now_us(), buf, len(data), self.ev)
      ev = self.ev
      if ev.kind == EV_CONNECTED:
        self.n["sessions"] += 1
        self.health = None
        self.next_set_us = 0
        self.log(f"connected {ev.welcome.session:08x}")
      elif ev.kind == EV_VERSION:
        if not self.mismatch:
          self.mismatch = True
          self.log("bridge firmware and app do not match")
      elif ev.kind == EV_HEALTH:
        h = ev.health
        now = (h.mode, h.controls_allowed, h.relay_intercept, h.silent)
        if self.health is None or now != (self.health.mode, self.health.controls_allowed, self.health.relay_intercept, self.health.silent):
          self.log(f"health mode={h.mode} controls={int(h.controls_allowed)} relay={int(h.relay_intercept)} reason={h.release_reason}")
        self.health = ffi.new("opl_health_t *", h)[0]
        if h.mode == SAFETY_FORD:
          self.mode_confirmed = True
      elif ev.kind == EV_CAN_RX:
        f = ffi.new("opl_can_frame_t *")
        while self.lib.opl_can_next(ffi.addressof(ev.can), f):
          if f.flags & (CAN_RETURNED | CAN_REJECTED):
            k = (f.addr, "rejected" if f.flags & CAN_REJECTED else "returned")
            self.verdict[k] = self.verdict.get(k, 0) + 1
            if self.resync and f.addr == STEER and f.flags & CAN_REJECTED:
              self.CI.CC.apply_curvature_last = 0   # the gate restarts its rate limit from zero, so does the controller
              self.CI.CC.anti_overshoot_curvature_last = 0
              self.n["resyncs"] += 1
          else:
            frames.append(CanData(f.addr, bytes(ffi.buffer(f.data, f.len)), f.bus))
            self.n["can_rx_frames"] += 1

  def send_frames(self, can_sends: list):
    buf = ffi.new("uint8_t[1432]")
    used = ffi.new("size_t *", 0)
    f = ffi.new("opl_can_frame_t *")
    for addr, data, bus in can_sends:
      f.addr, f.extended, f.bus, f.flags, f.len = addr, addr >= 0x800, bus, 0, len(data)
      ffi.memmove(f.data, data, len(data))
      if not self.lib.opl_can_append(buf, 1432, used, f):
        raise ValueError("frame does not fit")
    if used[0]:
      self._send(self.lib.opl_client_can_tx(self.client, now_us(), buf, used[0], self.out, 1472))
      self.n["can_tx_frames"] += len(can_sends)

  def flush(self):
    for _ in range(8):
      n = self.lib.opl_client_poll(self.client, now_us(), self.out, 1472)
      if not n:
        break
      self._send(n)

  @property
  def connected(self) -> bool:
    return self.lib.opl_client_state(self.client) == 2

  # ---- one 10 ms control step ----
  def step(self):
    frames = self.receive()
    nanos = now_us() * 1000
    self.CS = self.CI.update([(nanos, frames)])
    self.engaged = bool(self.CS.cruiseState.enabled)
    if self.hung:
      self.flush()  # the link answers, the pipeline does not
      return

    # the gate refuses a car mode until it has a fresh heartbeat, so wait for HEALTH to say that it has one
    if self.connected and self.set_mode and (self.resume or not self.mode_confirmed) and now_us() >= self.next_set_us \
       and self.health is not None and not self.health.link_stale and self.health.mode != SAFETY_FORD:
      s = ffi.new("opl_set_safety_t *", [SAFETY_FORD, self.CP.safetyConfigs[-1].safetyParam, 0])
      self._send(self.lib.opl_client_set_safety(self.client, now_us(), s, self.out, 1472))
      self.next_set_us = now_us() + 500_000

    if self.frame % 5 == 0:
      self.desired = self.model(self.CS.vEgo)
      cmd = ffi.new("opl_model_cmd_t *", [self.frame // 5, self.desired[0], self.desired[1], self.CS.vEgo, 0, 1, 0])
      self._send(self.lib.opl_client_model_cmd(self.client, now_us(), cmd, self.out, 1472))

    CC = structs.CarControl.new_message()
    CC.enabled = CC.latActive = CC.longActive = self.engaged
    CC.actuators.curvature, CC.actuators.accel = (self.desired if self.engaged else (0.0, 0.0))
    CC.actuators.longControlState = "pid" if self.engaged else "off"
    _, can_sends = self.CI.apply(CC.as_reader(), nanos)

    if self.beat:
      self.lib.opl_client_alive(self.client, now_us(), self.engaged)
    if self.send_control:
      self.send_frames(can_sends)
    self.flush()
    self.frame += 1

  def stats(self) -> str:
    c = ffi.new("opl_client_counters_t *")
    self.lib.opl_client_get_counters(self.client, c)
    total = {"returned": 0, "rejected": 0}
    for (_, kind), v in self.verdict.items():
      total[kind] += v
    fields = {**self.n, **total, "steer_returned": self.verdict.get((STEER, "returned"), 0),
              "steer_rejected": self.verdict.get((STEER, "rejected"), 0), "tx": c.tx, "rx": c.rx_accepted,
              "rx_dropped": c.rx_dropped, "heartbeats": c.heartbeats_sent, "connected": int(self.connected)}
    if self.health is not None:
      fields.update(release_reason=self.health.release_reason, fwd_failed=self.health.fwd_failed, mode=self.health.mode, rx_bad=self.health.link_rx_bad, rx_bad_session=self.health.link_rx_bad_session,
                    rx_replay=self.health.link_rx_replay)
    return " ".join(f"{k}={v}" for k, v in fields.items())


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument("--port", type=int, default=47800)
  p.add_argument("--key", required=True)
  p.add_argument("--model", choices=["sine", "real"], default="sine")
  p.add_argument("--no-mode", action="store_true", help="never send SET_SAFETY")
  p.add_argument("--resume", action="store_true", help="send the safety mode again after every reconnect")
  p.add_argument("--resync", action="store_true", help="after a rejected steering frame, ramp from zero again")
  p.add_argument("--wait-go", action="store_true", help="send nothing until a line 'go' arrives on stdin")
  a = p.parse_args()
  BUILD.mkdir(parents=True, exist_ok=True)
  ph = Phone(a.host, a.port, a.key, a.model, set_mode=not a.no_mode, resume=a.resume, resync=a.resync)
  ph.log = lambda s: print(f"ph {now_us()} {s}", flush=True)
  ph.log("started")
  if a.wait_go:
    sys.stdin.readline()
  due = time.monotonic()
  while True:
    if select.select([sys.stdin], [], [], 0)[0]:
      line = sys.stdin.readline().strip()
      if line in ("quit", ""):
        break
      if line in ("hang", "unhang"):
        ph.hung = line == "hang"
        ph.log(f"did {line}")
      elif line in ("mute", "unmute"):   # heartbeats go on, CAN_TX stops: the code that builds car frames has died
        ph.send_control = line == "unmute"
        ph.log(f"did {line}")
      elif line == "stats":
        ph.log("stats " + ph.stats())
    ph.step()
    due += DT
    if due < time.monotonic() - 0.1:
      due = time.monotonic()  # after a freeze: no burst of catch-up steps
    time.sleep(max(0.0, due - time.monotonic()))


if __name__ == "__main__":
  main()
