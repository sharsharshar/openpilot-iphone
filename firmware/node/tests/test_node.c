// node.c with a settable clock and a recording HAL. Car traffic comes from firmware/sim/car.c. Built twice: with car modes
// allowed and locked. Run by run_tests.sh.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "car.h"
#include "node.h"
#include "opl_client.h"

#define FORD 6
#define MS 1000ULL

static int checks, failures;
#define CHECK(x) do { checks++; if (!(x)) { failures++; printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); } } while (0)

static uint8_t key[32], other_key[32];
static uint64_t now;
static bool relay, silent;
static uint32_t can_sent, randoms, model_cmds;
static gate_frame_t last_tx;
static node_t *node;
static car_t car;
static bool car_runs;

typedef struct { size_t len; uint8_t data[OPL_MAX_DATAGRAM]; } datagram_t;
#define OUT_SLOTS 256
static datagram_t out[OUT_SLOTS];
static uint32_t n_out;

static uint32_t h_now(void *c) { (void)c; return (uint32_t)now; }
static uint64_t h_now64(void *c) { (void)c; return now; }
static uint32_t h_random(void *c) { (void)c; return 0x1000u + 7u * ++randoms; }
static bool h_send(void *c, const gate_frame_t *f) {
  (void)c;
  if (f->bus == 0 && (f->addr == CAR_ADDR_STEER || f->addr == CAR_ADDR_ACC)) { can_sent++; last_tx = *f; }
  return true;
}
static void h_relay(void *c, bool on) { (void)c; relay = on; }
static void h_silent(void *c, bool on) { (void)c; silent = on; }
static void h_datagram(void *c, const uint8_t *buf, size_t len) {
  (void)c;
  datagram_t *d = &out[n_out++ % OUT_SLOTS];
  d->len = len;
  memcpy(d->data, buf, len);
}
static void h_model(void *c, const opl_model_cmd_t *m) { (void)c; (void)m; model_cmds++; }
static const node_hal_t HAL = {{h_now, h_send, h_relay, h_silent}, h_now64, h_random, h_datagram, h_model};

// ---- the phone, by hand ----
static uint32_t session, seq, nonce = 100;

static gate_status_t status(void) {
  gate_status_t s;
  gate_get_status(&s);
  return s;
}

static node_info_t info(void) {
  node_info_t i;
  node_get_info(node, &i);
  return i;
}

static void emit_car(void *ctx, const gate_frame_t *f, bool from_camera) {
  (void)ctx;
  if (!from_camera) node_on_can_rx(node, f);
}

// Advance the clock, polling every 5 ms, with the car talking and, if beat >= 0, a heartbeat every 50 ms.
static void heartbeat(int engaged);
static void run(uint64_t us, int beat) {
  const uint64_t end = now + us;
  uint64_t next_beat = now;
  while (now < end) {
    now += 5 * MS;
    if (car_runs) car_step(&car, now, emit_car, NULL);
    if (beat >= 0 && now >= next_beat) {
      heartbeat(beat);
      next_beat = now + 50 * MS;
    }
    node_poll(node);
  }
}

static size_t make(datagram_t *d, const uint8_t *k, uint8_t type, uint32_t ses, uint32_t sq, uint64_t t, const uint8_t *p, size_t len) {
  d->len = opl_encode(d->data, sizeof(d->data), type, ses, sq, t, p, len, k);
  return d->len;
}

static bool give(const datagram_t *d) { return node_on_datagram(node, d->data, d->len); }

static bool send_in_session(uint8_t type, const uint8_t *p, size_t len, datagram_t *keep) {
  datagram_t d;
  make(&d, key, type, session, ++seq, now, p, len);
  if (keep) *keep = d;
  return give(&d);
}

static void heartbeat(int engaged) {
  uint8_t p[4];
  opl_pack_heartbeat(p, sizeof(p), engaged != 0);
  (void)send_in_session(OPL_HEARTBEAT, p, sizeof(p), NULL);
}

static void hello_datagram(datagram_t *d, const uint8_t *k, uint32_t n, uint64_t t) {
  uint8_t p[4];
  opl_pack_hello(p, sizeof(p), n);
  make(d, k, OPL_HELLO, 0, 0, t, p, sizeof(p));
}

static bool decode_out(uint32_t i, opl_msg_t *m) {
  return i < n_out && opl_decode(out[i % OUT_SLOTS].data, out[i % OUT_SLOTS].len, key, m) == OPL_OK;
}

// HELLO, one poll, read the WELCOME.
static void connect_phone(datagram_t *keep) {
  datagram_t d;
  hello_datagram(&d, key, ++nonce, now);
  if (keep) *keep = d;
  const uint32_t before = n_out;
  CHECK(give(&d));
  const uint32_t mid = n_out;  // a takeover notice to the old peer may have gone out
  node_poll(node);
  opl_msg_t m;
  opl_welcome_t w;
  CHECK(mid - before <= 1);
  CHECK(decode_out(mid, &m) && m.type == OPL_WELCOME && opl_unpack_welcome(m.payload, m.len, &w));
  CHECK(w.phone_nonce == nonce);
  CHECK(w.can_bus_count == 3 && w.locked == (GATE_CAR_TX_ENABLED == 0));
  CHECK(m.seq == 1);
  session = w.session;
  seq = 0;
}

static void set_safety(uint16_t mode, uint16_t alt) {
  uint8_t p[8];
  const opl_set_safety_t v = {mode, 0, alt};
  opl_pack_set_safety(p, sizeof(p), &v);
  CHECK(send_in_session(OPL_SET_SAFETY, p, sizeof(p), NULL));
}

static void start(void) {
  now = 10000000ULL;
  relay = silent = false;
  can_sent = model_cmds = n_out = 0;
  car_init(&car, now);
  car_runs = true;
  node_init(node, &HAL, NULL, key, 3);
  gate_set_ignition_line(true);
}

static void engage(void) {
  connect_phone(NULL);
  run(100 * MS, 0);
  set_safety(FORD, 0);
  run(1500 * MS, 0);
  car_set_cruise(&car, true);
  run(300 * MS, 1);
  CHECK(status().controls_allowed && relay && status().mode == FORD);
}

static void put_bits(uint8_t *d, int hi_bit, int width, uint32_t v) {  // big endian, hi_bit counted from the start of d
  for (int i = 0; i < width; i++) {
    const int bit = hi_bit + i;
    if ((v >> (width - 1 - i)) & 1u) d[bit / 8] |= (uint8_t)(0x80u >> (bit % 8));
  }
}

// a steering command of zero curvature, as the car's LateralMotionControl message
static opl_can_frame_t ford_steer(bool active) {
  opl_can_frame_t f;
  memset(&f, 0, sizeof(f));
  f.addr = CAR_ADDR_STEER;
  f.len = 8;
  put_bits(f.data, 0, 11, 1000);    // curvature: bytes 0-1 >> 5
  put_bits(f.data, 11, 13, 4096);   // curvature rate: bytes 1-2 & 0x1FFF
  put_bits(f.data, 24, 11, 1000);   // path angle: bytes 3-4 >> 5
  put_bits(f.data, 40, 10, 512);    // path offset: bytes 5-6 >> 6
  f.data[4] |= (uint8_t)((active ? 1u : 0u) << 2);
  return f;
}

static bool send_can(const opl_can_frame_t *f, datagram_t *keep) {
  uint8_t p[OPL_MAX_PAYLOAD] = {0};
  size_t used = 0;
  CHECK(opl_can_append(p, sizeof(p), &used, f));
  return send_in_session(OPL_CAN_TX, p, used, keep);
}

// flags of the echo of the steering frame in the CAN_RX messages sent since 'from', or -1
static int echo_since(uint32_t from) {
  for (uint32_t i = from; i < n_out; i++) {
    opl_msg_t m;
    opl_can_iter_t it;
    opl_can_frame_t f;
    if (!decode_out(i, &m) || m.type != OPL_CAN_RX || !opl_can_begin(m.payload, m.len, &it)) continue;
    while (opl_can_next(&it, &f)) {
      if (f.addr == CAR_ADDR_STEER && (f.flags & (OPL_CAN_RETURNED | OPL_CAN_REJECTED))) return f.flags;
    }
  }
  return -1;
}

static void test_boot_and_junk(void) {
  start();
  run(500 * MS, -1);
  CHECK(n_out == 0 && silent && !relay && status().mode == 0 && info().session == 0);
  // nothing works without a session, and nothing comes from a wrong key or a damaged datagram
  datagram_t d;
  hello_datagram(&d, other_key, 7, now);
  CHECK(!give(&d));
  hello_datagram(&d, key, 7, now);
  for (size_t cut = 0; cut < d.len; cut++) CHECK(!node_on_datagram(node, d.data, cut));
  run(1000 * MS, -1);  // the HELLO rate limit refills
  for (size_t bit = 0; bit < d.len * 8; bit++) {
    datagram_t e = d;
    e.data[bit / 8] ^= (uint8_t)(1u << (bit % 8));
    CHECK(!give(&e));
    now += 25 * MS;
    node_poll(node);
  }
  make(&d, key, OPL_HEARTBEAT, 5, 1, now, (const uint8_t[4]){1, 0, 0, 0}, 4);
  CHECK(!give(&d));
  CHECK(n_out == 0 && info().session == 0 && info().rx_accepted == 0 && info().heartbeats == 0);
}

static void test_hello_replay_and_takeover(void) {
  start();
  datagram_t first;
  connect_phone(&first);
  const uint32_t s1 = session;
  uint32_t before = n_out;
  CHECK(!give(&first));  // the same HELLO again
  CHECK(info().session == s1 && n_out == before && info().rx_replay == 1 && info().takeovers == 0);
  datagram_t older, newer;
  hello_datagram(&older, key, nonce, now - 5 * MS);
  CHECK(!give(&older));
  hello_datagram(&newer, key, nonce, now + 1 * MS);  // a retry of the same attempt
  now += 2 * MS;
  CHECK(give(&newer));
  node_poll(node);
  CHECK(info().session != s1);

  start();
  engage();
  datagram_t kept;
  uint8_t p[4];
  opl_pack_heartbeat(p, sizeof(p), true);
  CHECK(send_in_session(OPL_HEARTBEAT, p, sizeof(p), &kept));
  const uint32_t old = session;
  before = n_out;
  datagram_t intruder;
  hello_datagram(&intruder, key, 9999, now);
  CHECK(give(&intruder));
  // before returning, so to the old peer and in the old session: silent, stock wiring
  opl_msg_t m;
  opl_health_t h;
  CHECK(n_out == before + 1 && decode_out(before, &m) && m.type == OPL_HEALTH && m.session == old);
  CHECK(opl_unpack_health(m.payload, m.len, &h) && h.silent && !h.relay_intercept && !h.controls_allowed && h.mode == 0);
  CHECK(silent && !relay && info().takeovers == 1);
  CHECK(!give(&kept));
  CHECK(info().rx_bad_session >= 1);
  heartbeat(1);
  CHECK(!status().controls_allowed);

  // Documented limit: the memory of HELLOs is finite (and empty after a restart).
  start();
  datagram_t old_hello;
  connect_phone(&old_hello);
  for (int i = 0; i < 63; i++) {
    run(30 * MS, -1);
    connect_phone(NULL);
  }
  run(30 * MS, -1);
  CHECK(!give(&old_hello));
  connect_phone(NULL);
  run(30 * MS, -1);
  CHECK(give(&old_hello));
}

static void test_replay_sequence_direction(void) {
  start();
  engage();
  datagram_t beat;
  uint8_t p[4];
  opl_pack_heartbeat(p, sizeof(p), true);
  CHECK(send_in_session(OPL_HEARTBEAT, p, sizeof(p), &beat));
  const uint32_t n = info().heartbeats;
  // copies of a heartbeat do not keep the car engaged
  for (int i = 0; i < 80; i++) {
    CHECK(!give(&beat));
    run(5 * MS, -1);
  }
  CHECK(info().heartbeats == n && info().rx_replay >= 80);
  CHECK(!status().controls_allowed && relay);

  datagram_t d;
  make(&d, key, OPL_HEARTBEAT, session, seq, now, p, 4);  // not newer
  CHECK(!give(&d));
  make(&d, key, OPL_HEARTBEAT, session + 1, seq + 100, now, p, 4);
  CHECK(!give(&d));
  opl_health_t h;
  memset(&h, 0, sizeof(h));
  uint8_t hp[OPL_HEALTH_LEN];
  opl_pack_health(hp, sizeof(hp), &h);
  make(&d, key, OPL_HEALTH, session, seq + 100, now, hp, sizeof(hp));  // a bridge message
  CHECK(!give(&d));

  // the bridge's own PONG, sent back to it, must not move the window
  datagram_t ping;
  const uint32_t before = n_out;
  CHECK(send_in_session(OPL_PING, NULL, 0, &ping));
  opl_msg_t m;
  CHECK(decode_out(before, &m) && m.type == OPL_PONG);
  CHECK(m.seq > seq);
  CHECK(!node_on_datagram(node, out[before % OUT_SLOTS].data, out[before % OUT_SLOTS].len));
  const uint32_t accepted = info().rx_accepted;
  heartbeat(1);
  CHECK(info().rx_accepted == accepted + 1);
}

static void test_late_messages(void) {
  start();
  engage();
  run(500 * MS, 1);
  const uint32_t sent = can_sent, beats = info().heartbeats;
  // a second of datagrams held up on the way, then all delivered at once
  datagram_t held[40];
  uint8_t p[4], list[OPL_MAX_PAYLOAD] = {0};
  opl_pack_heartbeat(p, sizeof(p), true);
  size_t used = 0;
  const opl_can_frame_t steer = ford_steer(true);
  CHECK(opl_can_append(list, sizeof(list), &used, &steer));
  int k = 0;
  for (int i = 0; i < 20; i++) {
    make(&held[k++], key, OPL_HEARTBEAT, session, ++seq, now, p, sizeof(p));
    make(&held[k++], key, OPL_CAN_TX, session, ++seq, now, list, used);
    run(50 * MS, -1);
  }
  CHECK(!status().controls_allowed);
  for (int i = 0; i < 40 - 12; i++) CHECK(!give(&held[i]));  // older than 300 ms
  CHECK(info().heartbeats == beats && can_sent == sent && info().stale == 28);
  CHECK(info().session == session);

  // only late messages for a second: the session ends
  uint8_t empty[1] = {0};
  for (int i = 0; i < 25 && info().session != 0; i++) {
    make(&held[0], key, OPL_CAN_TX, session, ++seq, now - 600 * MS, empty, 1);
    (void)give(&held[0]);
    run(50 * MS, -1);
  }
  CHECK(info().session == 0 && silent && !relay);

  // steady delay and slow drift are not lateness
  start();
  uint64_t phone = now - 800 * MS;  // the phone's clock, however far from ours
  hello_datagram(&held[0], key, ++nonce, phone);
  CHECK(give(&held[0]));
  node_poll(node);
  session = info().session;
  seq = 0;
  for (int i = 0; i < 20000; i++) {
    now += 50 * MS;
    phone += 50 * MS - 20;  // 400 ppm slow
    make(&held[0], key, OPL_HEARTBEAT, session, ++seq, phone, p, sizeof(p));
    CHECK(give(&held[0]));
    node_poll(node);
  }
}

static void test_can_and_echo(void) {
  start();
  engage();
  uint32_t before = n_out;
  opl_can_frame_t f = ford_steer(true);
  uint32_t sent = can_sent;
  CHECK(send_can(&f, NULL));
  CHECK(can_sent == sent + 1);
  run(10 * MS, 1);
  CHECK(echo_since(before) == OPL_CAN_RETURNED);
  datagram_t copy;
  CHECK(send_can(&f, &copy));
  sent = can_sent;
  CHECK(!give(&copy));
  CHECK(can_sent == sent);

  car_set_cruise(&car, false);
  run(200 * MS, 1);
  before = n_out;
  sent = can_sent;
  CHECK(send_can(&f, NULL));
  run(10 * MS, 1);
  CHECK(can_sent == sent && echo_since(before) == OPL_CAN_REJECTED);

  // received frames reach the phone, batched
  before = n_out;
  run(100 * MS, 1);
  uint32_t rx_msgs = 0, frames = 0;
  for (uint32_t i = before; i < n_out; i++) {
    opl_msg_t m;
    opl_can_iter_t it;
    opl_can_frame_t g;
    if (decode_out(i, &m) && m.type == OPL_CAN_RX && opl_can_begin(m.payload, m.len, &it)) {
      rx_msgs++;
      while (opl_can_next(&it, &g)) frames++;
    }
  }
  CHECK(rx_msgs >= 10 && rx_msgs <= 22 && frames > 5 * rx_msgs / 2);
}

static void test_health_timing(void) {
  start();
  connect_phone(NULL);
  const uint32_t before = n_out;
  car_runs = false;
  run(1000 * MS, -1);
  uint32_t healths = 0;
  for (uint32_t i = before; i < n_out; i++) {
    opl_msg_t m;
    if (decode_out(i, &m) && m.type == OPL_HEALTH) healths++;
  }
  CHECK(healths >= 9 && healths <= 11);
  run(3 * MS, -1);
  const uint32_t mark = n_out;
  gate_set_estop(true);
  now += 15 * MS;
  node_poll(node);
  opl_msg_t m;
  opl_health_t h;
  CHECK(n_out > mark && decode_out(mark, &m) && m.type == OPL_HEALTH && opl_unpack_health(m.payload, m.len, &h) && h.estop);
}

static void test_timeouts_and_link_release(void) {
  for (int option = 0; option < 2; option++) {
    start();
    node_set_link_release_us(node, option ? 500 * MS : 0);
    engage();
    const uint64_t at = now;
    while (status().controls_allowed && now - at < 8000 * MS) run(5 * MS, -1);
    CHECK(now - at >= 245 * MS && now - at <= 320 * MS);  // the gate's 300 ms from the last heartbeat
    while (relay && now - at < 8000 * MS) run(5 * MS, -1);
    if (option) CHECK(now - at >= 440 * MS && now - at <= 520 * MS && info().link_releases == 1);
    else CHECK(now - at >= 3900 * MS && now - at <= 5100 * MS && info().link_releases == 0);
    CHECK(silent && status().mode == 0);
  }
  node_set_link_release_us(node, 0);
}

static void test_safety_and_model(void) {
  start();
  connect_phone(NULL);
  run(100 * MS, 0);
  set_safety(FORD, 0);
  CHECK(status().mode == FORD && relay);
  set_safety(FORD, 1);  // the alternative experience only changes outside car modes
  CHECK(status().mode == FORD && status().alternative_experience == 1);
  set_safety(17, 0);    // ALLOUTPUT
  CHECK(status().mode == 0 && silent && !relay);
  uint8_t p[OPL_MODEL_CMD_LEN];
  const opl_model_cmd_t cmd = {1, 0.01f, -1.0f, 20.0f, 0, 1, 40};
  opl_pack_model_cmd(p, sizeof(p), &cmd);
  const uint32_t sent = can_sent;
  CHECK(send_in_session(OPL_MODEL_CMD, p, sizeof(p), NULL));
  CHECK(model_cmds == 1 && info().model_cmds == 1 && can_sent == sent);
}

static void test_floods(void) {
  start();
  engage();
  datagram_t junk, hello;
  hello_datagram(&junk, other_key, 1, now);
  // thousands of bad HELLOs: a bounded number are ever verified
  const uint32_t bad = info().rx_bad;
  for (int i = 0; i < 5000; i++) (void)give(&junk);
  CHECK(info().rx_bad - bad <= 21 && info().rate_dropped >= 4979);
  CHECK(status().controls_allowed && info().session == session);
  heartbeat(1);
  CHECK(status().controls_allowed);
  // datagrams alone keep the gate ticking when node_poll gets no turn
  car_runs = false;
  for (int i = 0; i < 100; i++) {
    now += 20 * MS;
    (void)give(&junk);
  }
  CHECK(status().faults == 0 && !status().controls_allowed);
  // and when nothing at all is called for too long, the gate latches its fault
  now += 400 * MS;
  node_poll(node);
  CHECK(status().faults == GATE_FAULT_TICK_LATE && silent && !relay);
  hello_datagram(&hello, key, 4242, now);
  (void)give(&hello);
}

// the phone's real link code against the node
static void test_client_interop(void) {
  start();
  opl_client_t *c = calloc(1, opl_client_size());
  const opl_client_config_t cfg = opl_client_default_config();
  opl_client_init(c, &cfg, key);
  opl_client_start(c, now, 1234);
  uint32_t read = n_out, healths = 0, connected = 0;
  for (int i = 0; i < 600; i++) {
    uint8_t b[OPL_MAX_DATAGRAM];
    size_t n;
    now += 5 * MS;
    opl_client_alive(c, now, false);
    while ((n = opl_client_poll(c, now, b, sizeof(b))) != 0) (void)node_on_datagram(node, b, n);
    car_step(&car, now, emit_car, NULL);
    node_poll(node);
    for (; read < n_out; read++) {
      opl_event_t ev;
      opl_client_on_datagram(c, now, out[read % OUT_SLOTS].data, out[read % OUT_SLOTS].len, &ev);
      CHECK(ev.error == OPL_OK);
      healths += ev.kind == OPL_EV_HEALTH;
      connected += ev.kind == OPL_EV_CONNECTED;
    }
  }
  opl_rtt_stats_t r;
  opl_client_rtt(c, &r);
  CHECK(connected == 1 && healths >= 28 && r.pongs >= 28 && info().heartbeats >= 55);
  CHECK(info().rx_replay == 0 && info().rx_bad == 0 && info().stale == 0);
  free(c);
}

// random datagrams and damaged good ones change nothing
static void test_random(void) {
  start();
  engage();
  datagram_t good, hello;
  uint8_t p[8];
  const opl_set_safety_t silent_mode = {0, 0, 0};
  opl_pack_set_safety(p, sizeof(p), &silent_mode);
  make(&good, key, OPL_SET_SAFETY, session, seq + 1000, now, p, sizeof(p));
  hello_datagram(&hello, key, 55, now);
  car_runs = false;
  const node_info_t before = info();
  const gate_status_t was = status();
  srand(1);
  for (int i = 0; i < 200000; i++) {
    datagram_t d = (i & 1) ? good : hello;
    const int edits = 1 + rand() % 4;
    for (int e = 0; e < edits; e++) d.data[rand() % (int)d.len] ^= (uint8_t)(1 + rand() % 255);
    if (rand() % 8 == 0) d.len = (size_t)(rand() % (int)sizeof(d.data));
    if (i % 3 == 0) for (size_t j = 4; j < d.len; j++) d.data[j] = (uint8_t)rand();
    if (memcmp(d.data, good.data, good.len) == 0 || memcmp(d.data, hello.data, hello.len) == 0) continue;
    now += 15;  // so that the rate limits let a few thousand of these reach the HMAC
    CHECK(!give(&d));
  }
  const gate_status_t is = status();
  CHECK(info().session == before.session && info().rx_accepted == before.rx_accepted && info().takeovers == 0);
  CHECK(is.mode == was.mode && relay);
  CHECK(info().rx_bad > before.rx_bad + 1000);
}

static void test_locked(void) {
  start();
  connect_phone(NULL);
  run(100 * MS, 0);
  set_safety(FORD, 0);
  run(100 * MS, 0);
  CHECK(status().locked && status().mode == 0 && silent && !relay && can_sent == 0);
  const opl_can_frame_t f = ford_steer(false);
  CHECK(send_can(&f, NULL));
  CHECK(can_sent == 0);
  set_safety(19, 0);  // NOOUTPUT
  CHECK(status().mode == 19 && !relay);
}

int main(void) {
  for (int i = 0; i < 32; i++) {
    key[i] = (uint8_t)(i * 7 + 1);
    other_key[i] = (uint8_t)(i * 5 + 3);
  }
  node = calloc(1, node_size());
  if (GATE_CAR_TX_ENABLED) {
    test_boot_and_junk();
    test_hello_replay_and_takeover();
    test_replay_sequence_direction();
    test_late_messages();
    test_can_and_echo();
    test_health_timing();
    test_timeouts_and_link_release();
    test_safety_and_model();
    test_floods();
    test_client_interop();
    test_random();
  } else {
    test_locked();
  }
  free(node);
  printf("%d checks, %d failures (%s build, node %zu bytes on this host)\n", checks, failures,
         GATE_CAR_TX_ENABLED ? "car TX" : "locked", node_size());
  return failures != 0;
}
