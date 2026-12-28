// Scripted car and phone traffic through node.c and gate.c on a virtual clock. Every output the two make (CAN frames,
// relay, listen-only, datagrams, model commands, status) goes into a running hash that is printed after every step, so
// that the same script on two machines can be compared step by step. Lines starting "ST " must be identical; lines
// starting "TIMING" are not compared. No libm and no fused multiply-add here: the inputs must not depend on the machine.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "car.h"
#include "node.h"
#include "selftest.h"

#define FORD 6
#define SCENARIOS 24
#define STEPS 1000       // of 5 ms
#define STEP_US 5000U

static const uint8_t KEY[32] = {1, 2, 3, 4, 5, 6, 7, 8, 9};  // only ever used in this script
static uint64_t now;
static uint32_t rng, hash, randoms;
static node_t *node;
static car_t car;
static bool relay;
// scripted platform faults, each until the given step
static uint32_t step_now, unable_until, full_until, deaf_until;
static uint8_t deaf_bus;
static struct {
  uint32_t session, seq, nonce;
  int curvature;  // last raw value sent
  uint64_t echo_t, echo_at;  // the bridge's newest message and when it came
} phone;
static struct {
  uint32_t ops, can_rx, can_tx_asked, car_frames, forwards, relay_changes, datagrams_in, accepted, datagrams_out, allowed,
      blocked, controls_steps, relay_steps, faults_seen, estops, released_for;
} n;
static uint32_t (*clock_fn)(void);
static uint32_t tick_n, tick_max, rx_n, rx_max;
static uint64_t tick_sum, rx_sum;

static void mix(const void *p, size_t len) {
  const uint8_t *b = p;
  for (size_t i = 0; i < len; i++) hash = (hash ^ b[i]) * 16777619U;
}
static void mix32(uint32_t v) {
  const uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
  mix(b, sizeof(b));
}

static uint32_t rnd(uint32_t below) {
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;
  return rng % below;
}
static bool one_in(uint32_t k) { return rnd(k) == 0; }
// C leaves the order of most operands and arguments open and compilers differ: one rnd() per statement.
static void flip_bit(uint8_t *buf, uint32_t len) {
  const uint32_t at = rnd(len);
  buf[at] ^= (uint8_t)(1U << rnd(8));
}

static uint32_t h_now(void *c) { return (uint32_t)now; }
static uint64_t h_now64(void *c) { return now; }
static uint32_t h_random(void *c) { return 0x1000U + 7U * ++randoms; }
static bool h_intercept(void *c) { return step_now >= unable_until; }
static bool h_send(void *c, const gate_frame_t *f) {
  if (step_now < full_until) {
    mix32('X');
    return false;
  }
  mix32('C');
  mix32(f->addr);
  mix32((uint32_t)f->bus | ((uint32_t)f->len << 8) | ((uint32_t)f->fd << 16) | ((uint32_t)f->extended << 17));
  mix(f->data, f->len);
  n.car_frames++;
  if (f->bus == 0 || (f->bus == 2 && !relay)) car_on_frame(&car, now, f);
  return true;
}
static void h_relay(void *c, bool on) {
  mix32(on ? 'R' : 'r');
  if (on != relay) n.relay_changes++;
  relay = on;
}
static void h_silent(void *c, bool on) { mix32(on ? 'S' : 's'); }
static void h_datagram(void *c, const uint8_t *buf, size_t len) {
  mix32('D');
  mix(buf, len);
  n.datagrams_out++;
  phone.echo_t = 0;
  for (int i = 7; i >= 0; i--) phone.echo_t = (phone.echo_t << 8) | buf[12 + i];
  phone.echo_at = now;
}
static void h_model(void *c, const opl_model_cmd_t *m) {
  mix32('M');
  mix(&m->desired_curvature, 4);
  mix(&m->desired_accel, 4);
  mix(&m->v_ego_used, 4);
  mix32(m->frame_id);
}
static const node_hal_t HAL = {{h_now, h_send, h_relay, h_silent, h_intercept}, h_now64, h_random, h_datagram, h_model};

static uint8_t dgram[OPL_MAX_DATAGRAM];
static uint8_t old_dgram[OPL_MAX_DATAGRAM];
static size_t old_len;

static void give(const uint8_t *buf, size_t len) {
  const bool ok = node_on_datagram(node, buf, len);
  mix32(ok ? 'Y' : 'N');
  n.datagrams_in++;
  n.accepted += ok;
}

// Now and then a datagram is lost, damaged, sent twice or replayed later.
static void send_raw(uint8_t type, uint32_t session, uint32_t seq, const uint8_t *p, size_t len) {
  const size_t size = opl_encode(dgram, sizeof(dgram), type, session, seq, now, p, len, KEY);
  if (size == 0 || one_in(50)) return;
  if (one_in(200)) flip_bit(dgram, (uint32_t)size);
  give(dgram, size);
  if (one_in(100)) give(dgram, size);
  if (old_len != 0 && one_in(150)) give(old_dgram, old_len);
  if (one_in(40)) {
    memcpy(old_dgram, dgram, size);
    old_len = size;
  }
}
static void send_msg(uint8_t type, const uint8_t *p, size_t len) { send_raw(type, phone.session, ++phone.seq, p, len); }

static void hello(void) {
  uint8_t p[4];
  opl_pack_hello(p, sizeof(p), ++phone.nonce);
  const size_t size = opl_encode(dgram, sizeof(dgram), OPL_HELLO, 0, 0, now, p, sizeof(p), KEY);
  const uint32_t before = randoms;
  give(dgram, size);
  if (randoms != before) {
    phone.session = 0x1000U + 7U * randoms;  // what h_random gave the bridge
    phone.seq = 0;
    phone.curvature = 1000;
  }
}

static void set_safety(uint16_t mode, uint16_t param) {
  uint8_t p[8];
  uint16_t alt = 0;
  if (one_in(20)) alt = (uint16_t)rnd(8);
  const opl_set_safety_t v = {mode, param, alt};
  opl_pack_set_safety(p, sizeof(p), &v);
  send_msg(OPL_SET_SAFETY, p, sizeof(p));
}

static void put_bits(uint8_t *d, int hi_bit, int width, uint32_t v) {
  for (int i = 0; i < width; i++) {
    const int bit = hi_bit + i;
    if ((v >> (width - 1 - i)) & 1U) d[bit / 8] |= (uint8_t)(0x80U >> (bit % 8));
  }
}

// The most the curvature may change per message at this speed, in raw units: 3.59 / v^2 / 20 Hz * 50000.
static int step_limit(float v) {
  const float fudged = v - 1.0f > 1.0f ? v - 1.0f : 1.0f;
  const float raw = 3.5886f / (fudged * fudged) / 20.0f * 50000.0f;
  return raw > 2000.0f ? 2000 : (int)raw + 1;
}

// Steering and longitudinal commands around the limits, so that float rounding would show.
static void send_commands(bool engaged) {
  static const uint32_t ADDRS[] = {0x3D3U, 0x186U, 0x18AU, 0x3CAU, 0x3D8U, 0x083U, 0x3D6U};
  uint8_t list[OPL_MAX_PAYLOAD];
  size_t used = 0;
  list[0] = 0;
  opl_can_frame_t f;

  memset(&f, 0, sizeof(f));
  f.addr = 0x3D3U;
  f.len = 8;
  const int step = step_limit((float)car.v);
  int raw = phone.curvature;
  if (one_in(60)) raw = 1000 + (int)rnd(2001) - 1000;
  else if (one_in(4)) {
    const int sign = one_in(2) ? 1 : -1;
    raw += sign * (step + (int)rnd(5) - 2);
  } else {
    raw += (int)rnd((uint32_t)(step / 2 + 1) * 2 + 1) - (step / 2 + 1);
  }
  if (raw < 0) raw = 0;
  if (raw > 2047) raw = 2047;
  const bool active = engaged && !one_in(30);
  if (!active && !one_in(10)) raw = 1000;
  phone.curvature = raw;
  put_bits(f.data, 0, 11, (uint32_t)raw);
  put_bits(f.data, 11, 13, one_in(100) ? rnd(8192) : 4096);
  put_bits(f.data, 24, 11, one_in(100) ? rnd(2048) : 1000);
  put_bits(f.data, 40, 10, one_in(100) ? rnd(1024) : 512);
  f.data[4] |= (uint8_t)((active ? 1U : 0U) << 2);
  opl_can_append(list, sizeof(list), &used, &f);

  memset(&f, 0, sizeof(f));
  f.addr = 0x186U;
  f.len = 8;
  uint32_t accel = 5128U, gas = 0U;
  if (engaged) {
    if (one_in(3)) {
      accel = one_in(2) ? 4231U : 5641U;
      accel += rnd(5) - 2U;
    } else {
      accel = 4200U + rnd(1500);
    }
    if (one_in(3)) {
      gas = one_in(2) ? 450U : 700U;
      gas += rnd(5) - 2U;
    } else {
      gas = 440U + rnd(270);
    }
  }
  f.data[0] = (uint8_t)(accel >> 8);
  f.data[1] = (uint8_t)accel;
  f.data[6] = (uint8_t)((gas >> 8) & 3U);
  f.data[7] = (uint8_t)gas;
  f.data[2] = f.data[6];
  f.data[3] = f.data[7];
  if (engaged && one_in(8)) f.data[6] |= 0xC0U;
  opl_can_append(list, sizeof(list), &used, &f);

  while (one_in(6)) {  // anything else on any bus, classic or FD
    static const uint8_t LENS[] = {0, 1, 4, 8, 8, 8, 12, 64};
    memset(&f, 0, sizeof(f));
    f.addr = one_in(2) ? ADDRS[rnd(7)] : rnd(0x800);
    f.bus = (uint8_t)rnd(3);
    f.len = LENS[rnd(8)];
    if (f.len > 8 || one_in(20)) f.flags = OPL_CAN_FD;
    for (int i = 0; i < f.len; i++) f.data[i] = (uint8_t)(one_in(2) ? 0 : rnd(256));
    opl_can_append(list, sizeof(list), &used, &f);
  }
  n.can_tx_asked += list[0];
  send_msg(OPL_CAN_TX, list, used);
}

static void send_model(void) {
  uint8_t p[OPL_MAX_PAYLOAD];
  opl_model_cmd_t c = {.v_ego_used = (float)car.v, .valid = 1};
  c.frame_id = rnd(100000);
  c.desired_curvature = ((float)rnd(4001) - 2000.0f) * 1e-5f;
  c.desired_accel = ((float)rnd(801) - 400.0f) / 100.0f;
  send_msg(OPL_MODEL_CMD, p, opl_pack_model_cmd(p, sizeof(p), &c));
}

static void car_to_bridge(const gate_frame_t *f, uint8_t bus) {
  if (step_now < deaf_until && bus == deaf_bus) return;
  gate_frame_t g = *f;
  g.bus = bus;
  mix32('F');
  const uint32_t before = n.car_frames;
  const uint32_t t0 = clock_fn ? clock_fn() : 0;
  node_on_can_rx(node, &g);
  if (clock_fn) {
    const uint32_t d = clock_fn() - t0;
    rx_sum += d;
    rx_n++;
    if (d > rx_max) rx_max = d;
  }
  n.forwards += n.car_frames - before;
  n.can_rx++;
}
static void from_wire(void *ctx, const gate_frame_t *f, bool from_camera) {
  gate_frame_t g = *f;
  if (one_in(3000)) flip_bit(g.data, 8);  // a bad checksum, counter or signal now and then
  if (from_camera && !relay) car_on_frame(&car, now, &g);
  if (!relay) {
    car_to_bridge(&g, 0);
    car_to_bridge(&g, 2);
  } else {
    car_to_bridge(&g, from_camera ? 2 : 0);
  }
}

static void mix_status(void) {
  gate_status_t s;
  node_info_t i;
  gate_get_status(&s);
  node_get_info(node, &i);
  mix32(s.mode | ((uint32_t)s.param << 16));
  mix32((uint32_t)s.alternative_experience);
  mix32((uint32_t)s.controls_allowed | (s.silent << 1) | (s.relay_intercept << 2) | (s.heartbeat_lost << 3) | (s.link_stale << 4) |
        (s.estop << 5) | (s.ignition << 6) | (s.rx_checks_invalid << 7) | (s.locked << 8));
  const uint32_t v[] = {s.faults, s.tx_sent, s.tx_blocked, s.rx_invalid, s.uptime_s, i.session, i.rx_accepted, i.rx_bad,
                        i.rx_bad_session, i.rx_replay, i.heartbeats, i.model_cmds, i.takeovers, i.stale, i.rate_dropped,
                        i.can_rx_dropped, i.tx_queue_full, i.link_releases, s.release_reason, s.fwd_failed};
  for (size_t k = 0; k < sizeof(v) / sizeof(v[0]); k++) mix32(v[k]);
  n.controls_steps += s.controls_allowed;
  n.relay_steps += s.relay_intercept;
  n.released_for |= 1U << s.release_reason;
}

static void scenario(uint32_t sc) {
  rng = 0x9E3779B9U * (sc + 1U);
  now = 4294000000ULL + sc * 7919U;  // the gate's 32-bit clock wraps in every scenario
  randoms = 0;
  relay = false;
  old_len = 0;
  step_now = unable_until = full_until = deaf_until = 0;
  memset(&phone, 0, sizeof(phone));
  phone.nonce = 100;
  phone.curvature = 1000;
  car_init(&car, now);
  car.v = (sc % 8U) * 6.0 + rnd(500) * 0.01;
  node_init(node, &HAL, NULL, KEY, 3);
  gate_set_ignition_line(true);
  if (sc % 6U == 5U) node_set_link_release_us(node, 500000U);
  hello();
  bool engaged = false, estop = false;
  uint32_t quiet_until = 0, tx_before = 0, blocked_before = 0;

  for (uint32_t step = 0; step < STEPS; step++) {
    now += STEP_US + (one_in(20) ? rnd(2000) : 0);
    step_now = step;
    car_step(&car, now, from_wire, NULL);
    if (step == 20) set_safety(FORD, 0);
    if (step == 330) car_set_cruise(&car, true);
    if (step > 330) {
      if (one_in(400)) car_set_cruise(&car, !car.cruise_engaged);
      if (one_in(700)) car_set_brake(&car, !car.brake);
      if (car.brake && one_in(60)) car_set_brake(&car, false);
      if (one_in(500)) car.gas = !car.gas;
      if (one_in(900)) car.v = rnd(4500) * 0.01;
      if (one_in(250)) set_safety(FORD, 0);
      if (one_in(1500)) {
        const uint16_t mode = (uint16_t)rnd(36);
        uint16_t param = 0;
        if (!one_in(2)) param = (uint16_t)rnd(16);
        set_safety(mode, param);
      }
      if (one_in(1200)) hello();
      if (one_in(800)) quiet_until = step + rnd(1300);
      if (one_in(900)) unable_until = step + rnd(100);
      if (one_in(900)) full_until = step + rnd(40);
      if (one_in(900)) {
        deaf_until = step + rnd(200);
        deaf_bus = one_in(2) ? 0 : 2;
      }
      if (one_in(900)) {
        estop = true;
        n.estops++;
        gate_set_estop(true);
      }
      if (estop && one_in(40)) {
        estop = false;
        gate_set_estop(false);
      }
      if (one_in(2000)) now += rnd(450000);  // a stalled tick
      if (sc % 8U == 7U && step == 900U) now += 400000U;
      if (one_in(2500)) {                    // the camera's steering message on the car side: relay malfunction
        gate_frame_t f = {.addr = 0x3D3U, .len = 8};
        car_to_bridge(&f, 0);
      }
    }
    if (step >= quiet_until) {
      if (step % 10U == 0U) {
        engaged = car.cruise_engaged || one_in(50);
        opl_heartbeat_t beat = {engaged, phone.echo_t, (uint32_t)(now - phone.echo_at)};
        if (one_in(20)) beat.echo_age_us = rnd(400000);   // a late heartbeat, or one that claims too much
        if (one_in(200)) beat.echo_t_us -= rnd(200000);
        uint8_t p[OPL_HEARTBEAT_LEN];
        opl_pack_heartbeat(p, sizeof(p), &beat);
        send_msg(OPL_HEARTBEAT, p, sizeof(p));
      }
      if (step % 2U == 0U) send_commands(engaged);
      if (step % 10U == 3U) send_model();
      if (step % 100U == 7U) send_msg(OPL_PING, NULL, 0);
    }
    const uint32_t t0 = clock_fn ? clock_fn() : 0;
    node_poll(node);
    if (clock_fn) {
      const uint32_t d = clock_fn() - t0;
      tick_sum += d;
      tick_n++;
      if (d > tick_max) tick_max = d;
    }
    mix_status();
    gate_status_t s;
    gate_get_status(&s);
    // the gate's counters restart with every mode change, so add up the increases
    if (s.tx_sent >= tx_before) n.allowed += s.tx_sent - tx_before;
    if (s.tx_blocked >= blocked_before) n.blocked += s.tx_blocked - blocked_before;
    tx_before = s.tx_sent;
    blocked_before = s.tx_blocked;
    n.faults_seen |= s.faults;
    n.ops++;
    printf("ST %" PRIu32 " %" PRIu32 " %08" PRIx32 " m=%u c=%d r=%d f=%" PRIu32 " tx=%" PRIu32 "/%" PRIu32 "\n", sc, step, hash, s.mode,
           s.controls_allowed, s.relay_intercept, s.faults, s.tx_sent, s.tx_blocked);
  }
}

void selftest_run(uint32_t (*cycles)(void)) {
  clock_fn = cycles;
  node = calloc(1, node_size());
  if (node == NULL) {
    printf("ST no memory\n");
    return;
  }
  hash = 2166136261U;
  memset(&n, 0, sizeof(n));
  gate_status_t s;
  node_init(node, &HAL, NULL, KEY, 3);
  gate_get_status(&s);
  printf("ST begin locked=%d\n", s.locked);
  for (uint32_t sc = 0; sc < SCENARIOS; sc++) scenario(sc);
  printf("ST total steps=%" PRIu32 " can_rx=%" PRIu32 " can_tx_asked=%" PRIu32 " tx_allowed=%" PRIu32 " tx_blocked=%" PRIu32
         " forwards=%" PRIu32 " relay_changes=%" PRIu32 " controls_steps=%" PRIu32 " relay_steps=%" PRIu32 " datagrams_in=%" PRIu32
         " accepted=%" PRIu32 " datagrams_out=%" PRIu32 " estops=%" PRIu32 " fault_bits=%" PRIu32 " release_reasons=%" PRIx32
         " hash=%08" PRIx32 "\n",
         n.ops, n.can_rx, n.can_tx_asked, n.allowed, n.blocked, n.forwards, n.relay_changes, n.controls_steps, n.relay_steps,
         n.datagrams_in, n.accepted, n.datagrams_out, n.estops, n.faults_seen, n.released_for, hash);
  if (clock_fn && tick_n && rx_n) {
    printf("TIMING node_poll cycles avg=%" PRIu32 " max=%" PRIu32 " node_on_can_rx avg=%" PRIu32 " max=%" PRIu32 " node_bytes=%u\n",
           (uint32_t)(tick_sum / tick_n), tick_max, (uint32_t)(rx_sum / rx_n), rx_max, (unsigned)node_size());
  }
  free(node);
}
