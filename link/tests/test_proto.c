#include <math.h>
#include "test_util.h"

static uint8_t KEY[32];

static size_t unhex(const char *h, uint8_t *out) {
  size_t n = strlen(h) / 2;
  for (size_t i = 0; i < n; i++) {
    unsigned v;
    sscanf(h + 2 * i, "%2x", &v);
    out[i] = (uint8_t)v;
  }
  return n;
}

static void expect32(const uint8_t *got, const char *hex) {
  uint8_t want[32];
  CHECK(unhex(hex, want) == 32);
  CHECK(memcmp(got, want, 32) == 0);
}

static void sha_vectors(void) {  // FIPS 180-4 examples
  uint8_t d[32];
  opl_sha256((const uint8_t *)"", 0, d);
  expect32(d, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  opl_sha256((const uint8_t *)"abc", 3, d);
  expect32(d, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const char *two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  opl_sha256((const uint8_t *)two, strlen(two), d);
  expect32(d, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  static uint8_t million[1000000];
  memset(million, 'a', sizeof(million));
  opl_sha256(million, sizeof(million), d);
  expect32(d, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

static void hmac_vectors(void) {  // RFC 4231 cases 1, 2, 3, 4, 6, 7
  uint8_t k[131], m[50], d[32];
  memset(k, 0x0b, 20);
  opl_hmac_sha256(k, 20, (const uint8_t *)"Hi There", 8, d);
  expect32(d, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
  opl_hmac_sha256((const uint8_t *)"Jefe", 4, (const uint8_t *)"what do ya want for nothing?", 28, d);
  expect32(d, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
  memset(k, 0xaa, 20);
  memset(m, 0xdd, 50);
  opl_hmac_sha256(k, 20, m, 50, d);
  expect32(d, "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe");
  for (int i = 0; i < 25; i++) k[i] = (uint8_t)(i + 1);
  memset(m, 0xcd, 50);
  opl_hmac_sha256(k, 25, m, 50, d);
  expect32(d, "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b");
  memset(k, 0xaa, 131);
  const char *t6 = "Test Using Larger Than Block-Size Key - Hash Key First";
  opl_hmac_sha256(k, 131, (const uint8_t *)t6, strlen(t6), d);
  expect32(d, "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
  const char *t7 = "This is a test using a larger than block-size key and a larger than block-size data. "
                   "The key needs to be hashed before being used by the HMAC algorithm.";
  opl_hmac_sha256(k, 131, (const uint8_t *)t7, strlen(t7), d);
  expect32(d, "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2");
}

static void golden(void) {
  uint8_t want[128], p[OPL_MODEL_CMD_LEN], out[OPL_MAX_DATAGRAM];
  const size_t n = unhex("4f4c0220ddccbbaa07000000887766554433221114000000040302010000003f0000a0bf0000704101012a0002d96552a11fc69c12872d6d21248760", want);
  opl_model_cmd_t c = {0x01020304, 0.5f, -1.25f, 15.0f, 1, 1, 42};
  CHECK(opl_pack_model_cmd(p, sizeof(p), &c) == sizeof(p));
  CHECK(opl_encode(out, sizeof(out), OPL_MODEL_CMD, 0xAABBCCDD, 7, 0x1122334455667788ull, p, sizeof(p), KEY) == n);
  CHECK(memcmp(out, want, n) == 0);

  // HEALTH as golden.py encodes it: flags controls_allowed, relay_intercept, ignition, locked
  uint8_t hw[128], hp[OPL_HEALTH_LEN];
  const size_t hn = unhex("4f4c0214ddccbbaa0900000088776655443322113c00000006000100fdffffff4501080065000000660000006700000068000000690000006a0000006b0000006c0000006d0000006e0000006f00000070000000dacc4d17818f529ae88055f0070e58b5", hw);
  const opl_health_t h = {.mode = 6, .param = 1, .alternative_experience = -3, .controls_allowed = true, .relay_intercept = true,
                          .ignition = true, .locked = true, .release_reason = 8, .faults = 101, .tx_sent = 102, .tx_blocked = 103,
                          .rx_invalid = 104, .uptime_s = 105, .fwd_failed = 106, .link_rx_accepted = 107, .link_rx_bad = 108,
                          .link_rx_bad_session = 109, .link_rx_replay = 110, .link_heartbeats = 111, .link_model_cmds = 112};
  CHECK(opl_pack_health(hp, sizeof(hp), &h) == OPL_HEALTH_LEN);
  CHECK(opl_encode(out, sizeof(out), OPL_HEALTH, 0xAABBCCDD, 9, 0x1122334455667788ull, hp, sizeof(hp), KEY) == hn);
  CHECK(memcmp(out, hw, hn) == 0);
  opl_health_t back;
  CHECK(opl_unpack_health(hw + OPL_HEADER_LEN, OPL_HEALTH_LEN, &back) && back.release_reason == 8 && back.fwd_failed == 106 &&
        back.uptime_s == 105 && back.link_model_cmds == 112 && back.ignition && !back.silent);

  const opl_heartbeat_t hb = {true, 0x0102030405060708ull, 0x0a0b0c0du};
  uint8_t bp[OPL_HEARTBEAT_LEN];
  const size_t bn = unhex("4f4c0210ddccbbaa08000000887766554433221110000000010000000d0c0b0a080706050403020146d5b3f4b8f27f32eeddf6b66bfcdc81", want);
  CHECK(opl_pack_heartbeat(bp, sizeof(bp), &hb) == OPL_HEARTBEAT_LEN);
  CHECK(opl_encode(out, sizeof(out), OPL_HEARTBEAT, 0xAABBCCDD, 8, 0x1122334455667788ull, bp, sizeof(bp), KEY) == bn);
  CHECK(memcmp(out, want, bn) == 0);
}

static void other_versions(void) {
  uint8_t probe[64], reply[64], out[64];
  const size_t pn = unhex("4f4c01010000000000000000630000000000000004000000efbeadde3119d324a9f6ac05e2b28bf659f4ee9a", probe), rn = unhex("4f4c02020000000000000000640000000000000004000000efbeaddeb3c34a94299474fa1ca415b5cbb9cb2c", reply);
  CHECK(opl_encode_hello_as(out, sizeof(out), 1, 99, 0xdeadbeef, KEY) == pn && memcmp(out, probe, pn) == 0);
  CHECK(opl_encode_version_reply(out, sizeof(out), 100, 0xdeadbeef, KEY) == rn && memcmp(out, reply, rn) == 0);
  CHECK(opl_encode_version_reply(out, pn - 1, 100, 1, KEY) == 0);

  uint8_t type = 0;
  uint32_t nonce = 0;
  CHECK(opl_peek_version(probe, pn, KEY, &type, &nonce) == 1 && type == OPL_HELLO && nonce == 0xdeadbeef);
  opl_msg_t m;
  CHECK(opl_decode(probe, pn, KEY, &m) == OPL_ERR_VERSION);
  // our own version is not another one, and our own answer is not a message of this version
  CHECK(opl_peek_version(reply, rn, KEY, &type, &nonce) == 0);
  CHECK(opl_decode(reply, rn, KEY, &m) == OPL_ERR_FORMAT);
  for (size_t cut = 0; cut < pn; cut++) CHECK(opl_peek_version(probe, cut, KEY, &type, &nonce) == 0);
  for (size_t bit = 0; bit < pn * 8; bit++) {
    memcpy(out, probe, pn);
    out[bit / 8] ^= (uint8_t)(1u << (bit % 8));
    CHECK(opl_peek_version(out, pn, KEY, &type, &nonce) == 0);
  }
  // only HELLO and WELCOME mean the same in every version
  opl_encode_hello_as(out, sizeof(out), 1, 99, 5, KEY);
  out[3] = OPL_HEARTBEAT;
  uint8_t mac[32];
  opl_hmac_sha256(KEY, OPL_KEY_LEN, out, OPL_HEADER_LEN + 4, mac);
  memcpy(out + OPL_HEADER_LEN + 4, mac, OPL_TAG_LEN);
  CHECK(opl_peek_version(out, pn, KEY, &type, &nonce) == 0);
}

// One valid datagram of every type.
#define NTYPES 11
typedef struct { uint8_t type, from; uint8_t b[OPL_MAX_DATAGRAM]; size_t n; } sample_t;
static sample_t S[NTYPES];
#define SESSION 0x12345678u

static void add(int i, uint8_t type, uint8_t from, const uint8_t *p, size_t len) {
  S[i].type = type;
  S[i].from = from;
  S[i].n = opl_encode(S[i].b, sizeof(S[i].b), type, type == OPL_HELLO ? 0 : SESSION, type == OPL_HELLO ? 0 : 5, 99, p, len, KEY);
  CHECK(S[i].n == OPL_HEADER_LEN + len + OPL_TAG_LEN);
}

static opl_msg_t dec(int i) {
  opl_msg_t m;
  CHECK(opl_decode(S[i].b, S[i].n, KEY, &m) == OPL_OK);
  CHECK(m.type == S[i].type && m.seq == (S[i].type == OPL_HELLO ? 0u : 5u) && m.t_us == 99);
  CHECK(m.session == (S[i].type == OPL_HELLO ? 0u : SESSION));
  return m;
}

static void round_trips(void) {
  uint8_t p[OPL_MAX_PAYLOAD];
  size_t n;
  opl_msg_t m;

  n = opl_pack_hello(p, sizeof(p), 0xdeadbeef);
  add(0, OPL_HELLO, OPL_FROM_PHONE, p, n);
  uint32_t nonce = 0;
  m = dec(0);
  CHECK(opl_unpack_hello(m.payload, m.len, &nonce) && nonce == 0xdeadbeef);

  opl_welcome_t w = {1, SESSION, 3, 2, 1}, w2;
  n = opl_pack_welcome(p, sizeof(p), &w);
  add(1, OPL_WELCOME, OPL_FROM_BRIDGE, p, n);
  m = dec(1);
  CHECK(opl_unpack_welcome(m.payload, m.len, &w2) && w2.phone_nonce == 1 && w2.session == SESSION && w2.capabilities == 3 &&
        w2.can_bus_count == 2 && w2.locked == 1);

  add(2, OPL_PING, OPL_FROM_PHONE, NULL, 0);
  CHECK(dec(2).len == 0);

  opl_pong_t po = {77, 0x0102030405060708ull}, po2;
  n = opl_pack_pong(p, sizeof(p), &po);
  add(3, OPL_PONG, OPL_FROM_BRIDGE, p, n);
  m = dec(3);
  CHECK(opl_unpack_pong(m.payload, m.len, &po2) && po2.ping_seq == 77 && po2.ping_t_us == po.ping_t_us);

  const opl_heartbeat_t hb = {true, 0x0102030405060708ull, 0x0a0b0c0du};
  opl_heartbeat_t hb2;
  n = opl_pack_heartbeat(p, sizeof(p), &hb);
  add(4, OPL_HEARTBEAT, OPL_FROM_PHONE, p, n);
  m = dec(4);
  CHECK(n == OPL_HEARTBEAT_LEN && opl_unpack_heartbeat(m.payload, m.len, &hb2) && hb2.engaged && hb2.echo_t_us == hb.echo_t_us &&
        hb2.echo_age_us == hb.echo_age_us);

  opl_set_safety_t s = {20, 7, 9}, s2;
  n = opl_pack_set_safety(p, sizeof(p), &s);
  add(5, OPL_SET_SAFETY, OPL_FROM_PHONE, p, n);
  m = dec(5);
  CHECK(opl_unpack_set_safety(m.payload, m.len, &s2) && s2.mode == 20 && s2.param == 7 && s2.alternative_experience == 9);

  opl_can_frame_t f[3], g;
  memset(f, 0, sizeof(f));
  f[0].addr = 0x7ff; f[0].len = 8; f[0].bus = 1;
  f[1].addr = 0x1fffffff; f[1].extended = true; f[1].len = 64; f[1].flags = OPL_CAN_FD | OPL_CAN_REJECTED;
  f[2].addr = 1; f[2].len = 0; f[2].bus = 2; f[2].flags = OPL_CAN_RETURNED;
  for (int i = 0; i < 64; i++) f[1].data[i] = (uint8_t)i;
  memset(f[0].data, 0x5a, 8);
  size_t used = 0;
  p[0] = 0;
  for (int i = 0; i < 3; i++) CHECK(opl_can_append(p, sizeof(p), &used, &f[i]));
  for (int t = 0; t < 2; t++) {
    add(6 + t, t ? OPL_CAN_RX : OPL_CAN_TX, t ? OPL_FROM_BRIDGE : OPL_FROM_PHONE, p, used);
    m = dec(6 + t);
    opl_can_iter_t it;
    CHECK(opl_can_begin(m.payload, m.len, &it));
    for (int i = 0; i < 3; i++) {
      CHECK(opl_can_next(&it, &g));
      CHECK(g.addr == f[i].addr && g.extended == f[i].extended && g.bus == f[i].bus && g.flags == f[i].flags &&
            g.len == f[i].len && memcmp(g.data, f[i].data, 64) == 0);
    }
    CHECK(!opl_can_next(&it, &g));
  }

  opl_health_t h, h2;
  memset(&h, 0, sizeof(h));
  h.mode = 4; h.param = 5; h.alternative_experience = -3;
  h.silent = h.link_stale = h.locked = true;
  h.faults = 1; h.tx_sent = 2; h.tx_blocked = 3; h.rx_invalid = 4; h.uptime_s = 5; h.link_rx_accepted = 6; h.link_rx_bad = 7;
  h.link_rx_bad_session = 8; h.link_rx_replay = 9; h.link_heartbeats = 10; h.link_model_cmds = 11; h.fwd_failed = 12;
  h.release_reason = 7;
  CHECK(opl_pack_health(p, sizeof(p), &h) == OPL_HEALTH_LEN);
  add(8, OPL_HEALTH, OPL_FROM_BRIDGE, p, OPL_HEALTH_LEN);
  m = dec(8);
  memset(&h2, 0, sizeof(h2));
  CHECK(opl_unpack_health(m.payload, m.len, &h2));
  CHECK(h2.mode == 4 && h2.param == 5 && h2.alternative_experience == -3 && !h2.controls_allowed && h2.silent &&
        !h2.relay_intercept && !h2.heartbeat_lost && h2.link_stale && !h2.estop && !h2.ignition && !h2.rx_checks_invalid &&
        h2.locked && h2.faults == 1 && h2.tx_sent == 2 && h2.tx_blocked == 3 && h2.rx_invalid == 4 && h2.uptime_s == 5 &&
        h2.link_rx_accepted == 6 && h2.link_rx_bad == 7 && h2.link_rx_bad_session == 8 && h2.link_rx_replay == 9 &&
        h2.link_heartbeats == 10 && h2.link_model_cmds == 11 && h2.fwd_failed == 12 && h2.release_reason == 7);

  opl_model_cmd_t c = {3, 0.01f, -2.0f, 15.0f, 1, 0, 65535}, c2;
  n = opl_pack_model_cmd(p, sizeof(p), &c);
  add(9, OPL_MODEL_CMD, OPL_FROM_PHONE, p, n);
  m = dec(9);
  CHECK(opl_unpack_model_cmd(m.payload, m.len, &c2) && c2.frame_id == 3 && c2.desired_curvature == 0.01f &&
        c2.desired_accel == -2.0f && c2.v_ego_used == 15.0f && c2.should_stop == 1 && c2.valid == 0 && c2.age_ms == 65535);

  opl_car_state_t cs = {12.5f, 1, 0, 1, 1}, cs2;
  n = opl_pack_car_state(p, sizeof(p), &cs);
  add(10, OPL_CAR_STATE, OPL_FROM_BRIDGE, p, n);
  m = dec(10);
  CHECK(opl_unpack_car_state(m.payload, m.len, &cs2) && cs2.v_ego == 12.5f && cs2.v_ego_valid == 1 && cs2.brake == 0 &&
        cs2.gas == 1 && cs2.cruise_engaged == 1);
}

static void damaged(void) {
  uint8_t x[OPL_MAX_DATAGRAM + 64], wrong[32];
  opl_msg_t m;
  memcpy(wrong, KEY, 32);
  wrong[31] ^= 1;
  for (int i = 0; i < NTYPES; i++) {
    const size_t n = S[i].n;
    // exact-size heap copies so that ASan sees any over-read
    for (size_t cut = 0; cut < n; cut++) {
      uint8_t *t = malloc(cut ? cut : 1);
      memcpy(t, S[i].b, cut);
      CHECK(opl_decode(t, cut, KEY, &m) != OPL_OK);
      free(t);
    }
    memset(x, 0, sizeof(x));
    memcpy(x, S[i].b, n);
    CHECK(opl_decode(x, n + 1, KEY, &m) == OPL_ERR_LENGTH);
    CHECK(opl_decode(x, OPL_MAX_DATAGRAM + 1, KEY, &m) == OPL_ERR_LENGTH);
    for (size_t bit = 0; bit < n * 8; bit++) {
      memcpy(x, S[i].b, n);
      x[bit / 8] ^= (uint8_t)(1u << (bit % 8));
      CHECK(opl_decode(x, n, KEY, &m) != OPL_OK);
    }
    CHECK(opl_decode(S[i].b, n, wrong, &m) == OPL_ERR_TAG);
    // correctly tagged but bad header
    const struct { int off; uint8_t v; opl_err_t e; } bad[] = {
      {0, 'X', OPL_ERR_MAGIC}, {2, OPL_VERSION + 1, OPL_ERR_VERSION}, {3, 0x7f, OPL_ERR_FORMAT}, {22, 1, OPL_ERR_FORMAT}};
    for (size_t b = 0; b < sizeof(bad) / sizeof(bad[0]); b++) {
      memcpy(x, S[i].b, n);
      x[bad[b].off] = bad[b].v;
      resign(x, n, KEY);
      CHECK(opl_decode(x, n, KEY, &m) == bad[b].e);
    }
    // correctly tagged, one payload byte longer or shorter than the type allows
    const size_t len = n - OPL_HEADER_LEN - OPL_TAG_LEN;
    for (int d = -1; d <= 1; d += 2) {
      if (d < 0 && len == 0) continue;
      const size_t nn = n + (size_t)d;
      memset(x, 0, sizeof(x));
      memcpy(x, S[i].b, n - OPL_TAG_LEN);
      x[20] = (uint8_t)(len + (size_t)d);
      x[21] = (uint8_t)((len + (size_t)d) >> 8);
      resign(x, nn, KEY);
      CHECK(opl_decode(x, nn, KEY, &m) == OPL_ERR_FORMAT);
    }
  }
  // HELLO with a session, others without one or with seq 0
  memcpy(x, S[0].b, S[0].n);
  x[4] = 1;
  resign(x, S[0].n, KEY);
  CHECK(opl_decode(x, S[0].n, KEY, &m) == OPL_ERR_FORMAT);
  memcpy(x, S[2].b, S[2].n);
  memset(x + 4, 0, 4);
  resign(x, S[2].n, KEY);
  CHECK(opl_decode(x, S[2].n, KEY, &m) == OPL_ERR_FORMAT);
  memcpy(x, S[2].b, S[2].n);
  memset(x + 8, 0, 4);
  resign(x, S[2].n, KEY);
  CHECK(opl_decode(x, S[2].n, KEY, &m) == OPL_ERR_FORMAT);
  // WELCOME whose payload session differs from the header
  memcpy(x, S[1].b, S[1].n);
  x[4] ^= 1;
  resign(x, S[1].n, KEY);
  CHECK(opl_decode(x, S[1].n, KEY, &m) == OPL_ERR_FORMAT);
}

static void replay_and_session(void) {
  opl_rx_t rx;
  opl_msg_t m;
  for (int i = 1; i < NTYPES; i++) {
    m = dec(i);
    const int either = S[i].type == OPL_PING || S[i].type == OPL_PONG;
    const uint8_t from = either ? OPL_FROM_PHONE : S[i].from;
    opl_rx_init(&rx, (opl_sender_t)from);
    CHECK(opl_rx_check(&rx, &m) == OPL_ERR_SESSION);  // no session yet
    opl_rx_start(&rx, SESSION + 1, 0);
    CHECK(opl_rx_check(&rx, &m) == OPL_ERR_SESSION);
    opl_rx_start(&rx, SESSION, 5);
    CHECK(opl_rx_check(&rx, &m) == OPL_ERR_REPLAY);  // equal
    opl_rx_start(&rx, SESSION, 6);
    CHECK(opl_rx_check(&rx, &m) == OPL_ERR_REPLAY);  // older
    CHECK(rx.last_seq == 6);
    opl_rx_start(&rx, SESSION, 4);
    CHECK(opl_rx_check(&rx, &m) == OPL_OK);
    CHECK(opl_rx_check(&rx, &m) == OPL_ERR_REPLAY);
    if (!either) {
      opl_rx_init(&rx, from == OPL_FROM_PHONE ? OPL_FROM_BRIDGE : OPL_FROM_PHONE);
      opl_rx_start(&rx, SESSION, 0);
      CHECK(opl_rx_check(&rx, &m) == OPL_ERR_DIRECTION && rx.last_seq == 0);
    }
  }
}

static void payload_limits(void) {
  uint8_t p[OPL_MAX_PAYLOAD + 80], out[OPL_MAX_DATAGRAM + 80];
  opl_model_cmd_t c = {0, NAN, 0, 0, 0, 1, 0};
  CHECK(opl_pack_model_cmd(p, sizeof(p), &c) == 0);
  c.desired_curvature = INFINITY;
  CHECK(opl_pack_model_cmd(p, sizeof(p), &c) == 0);
  c.desired_curvature = 0;
  c.valid = 2;
  CHECK(opl_pack_model_cmd(p, sizeof(p), &c) == 0);
  c.valid = 1;
  CHECK(opl_pack_model_cmd(p, sizeof(p), &c) == OPL_MODEL_CMD_LEN);
  memcpy(p + 4, "\x00\x00\xc0\x7f", 4);  // NaN on the wire
  opl_model_cmd_t c2;
  CHECK(!opl_unpack_model_cmd(p, OPL_MODEL_CMD_LEN, &c2));
  CHECK(opl_pack_model_cmd(p, OPL_MODEL_CMD_LEN - 1, &c) == 0);
  memset(p, 0, 8);
  p[0] = 2;
  opl_heartbeat_t hb;
  CHECK(!opl_unpack_heartbeat(p, OPL_HEARTBEAT_LEN, &hb));  // engaged is 0 or 1
  p[0] = 1;
  CHECK(!opl_unpack_heartbeat(p, 4, &hb));                   // the version 1 payload

  opl_can_frame_t f;
  opl_can_iter_t it;
  memset(&f, 0, sizeof(f));
  size_t used = 0;
  f.addr = 0x800;
  CHECK(!opl_can_append(p, sizeof(p), &used, &f));  // needs the extended bit
  f.addr = 1; f.len = 9;
  CHECK(!opl_can_append(p, sizeof(p), &used, &f));
  f.len = 12;
  CHECK(!opl_can_append(p, sizeof(p), &used, &f));  // FD length without the FD flag
  f.flags = OPL_CAN_FD; f.len = 13;
  CHECK(!opl_can_append(p, sizeof(p), &used, &f));
  f.flags = 8; f.len = 1;
  CHECK(!opl_can_append(p, sizeof(p), &used, &f));
  f.flags = 0; f.len = 8;
  p[0] = 0;
  int count = 0;
  while (opl_can_append(p, OPL_MAX_PAYLOAD, &used, &f)) count++;
  CHECK(count == p[0] && used <= OPL_MAX_PAYLOAD && used + 15 > OPL_MAX_PAYLOAD);
  CHECK(opl_encode(out, sizeof(out), OPL_CAN_TX, 1, 1, 0, p, used, KEY) != 0);
  CHECK(opl_encode(out, used + OPL_HEADER_LEN + OPL_TAG_LEN - 1, OPL_CAN_TX, 1, 1, 0, p, used, KEY) == 0);
  CHECK(opl_encode(out, sizeof(out), OPL_CAN_TX, 1, 1, 0, p, OPL_MAX_PAYLOAD + 1, KEY) == 0);
  CHECK(opl_can_begin(p, used, &it));
  CHECK(!opl_can_begin(p, used - 1, &it));
  CHECK(!opl_can_begin(p, used + 1, &it));
  CHECK(!opl_can_begin(p, 0, &it));
  p[0]++;
  CHECK(!opl_can_begin(p, used, &it));  // count larger than the data
  p[0] -= 2;
  CHECK(!opl_can_begin(p, used, &it));  // trailing bytes
  uint8_t empty = 0;
  CHECK(opl_can_begin(&empty, 1, &it) && !opl_can_next(&it, &f));
}

static void key_files(void) {
  uint8_t k[32];
  const char *hex = "  000102030405060708090a0b0c0d0e0f101112131415161718191A1B1C1D1E1F\r\n";
  CHECK(opl_key_parse((const uint8_t *)hex, strlen(hex), k) && memcmp(k, KEY, 32) == 0);
  CHECK(opl_key_parse(KEY, 32, k) && memcmp(k, KEY, 32) == 0);
  CHECK(!opl_key_parse(KEY, 31, k));
  CHECK(!opl_key_parse(KEY, 0, k));
  CHECK(!opl_key_parse((const uint8_t *)hex, 40, k));
  char bad[65];
  memcpy(bad, hex + 2, 64);
  bad[10] = 'g';
  CHECK(!opl_key_parse((const uint8_t *)bad, 64, k));
}

int main(void) {
  for (int i = 0; i < 32; i++) KEY[i] = (uint8_t)i;
  sha_vectors();
  hmac_vectors();
  golden();
  other_versions();
  round_trips();
  damaged();
  replay_and_session();
  payload_limits();
  key_files();
  printf("test_proto: %lu checks passed\n", checks);
  return 0;
}
