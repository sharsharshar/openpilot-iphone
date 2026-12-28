#include "opl_proto.h"
#include <string.h>

// ---- SHA-256 (FIPS 180-4) ----
typedef struct {
  uint32_t h[8];
  uint64_t total;
  uint8_t block[64];
  size_t fill;
} sha_t;

static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha_block(uint32_t h[8], const uint8_t *p) {
  static const uint32_t k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | p[4 * i + 3];
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], v = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = v + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
    uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    v = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += v;
}

static void sha_init(sha_t *s) {
  static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  memcpy(s->h, h0, sizeof(h0));
  s->total = 0;
  s->fill = 0;
}

static void sha_update(sha_t *s, const uint8_t *p, size_t len) {
  s->total += len;
  while (len > 0) {
    size_t n = 64 - s->fill;
    if (n > len) n = len;
    memcpy(s->block + s->fill, p, n);
    s->fill += n;
    p += n;
    len -= n;
    if (s->fill == 64) {
      sha_block(s->h, s->block);
      s->fill = 0;
    }
  }
}

static void sha_final(sha_t *s, uint8_t out[32]) {
  uint64_t bits = s->total * 8;
  uint8_t pad[72] = {0x80};
  size_t n = (s->fill < 56) ? 56 - s->fill : 120 - s->fill;
  for (int i = 0; i < 8; i++) pad[n + i] = (uint8_t)(bits >> (56 - 8 * i));
  sha_update(s, pad, n + 8);
  for (int i = 0; i < 32; i++) out[i] = (uint8_t)(s->h[i / 4] >> (24 - 8 * (i % 4)));
}

void opl_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
  sha_t s;
  sha_init(&s);
  if (len > 0) sha_update(&s, data, len);
  sha_final(&s, out);
}

void opl_hmac_sha256(const uint8_t *key, size_t key_len, const uint8_t *data, size_t len, uint8_t out[32]) {
  uint8_t k[64] = {0};
  uint8_t pad[64];
  uint8_t inner[32];
  sha_t s;
  if (key_len > 64) opl_sha256(key, key_len, k);
  else if (key_len > 0) memcpy(k, key, key_len);
  for (int i = 0; i < 64; i++) pad[i] = k[i] ^ 0x36;
  sha_init(&s);
  sha_update(&s, pad, 64);
  if (len > 0) sha_update(&s, data, len);
  sha_final(&s, inner);
  for (int i = 0; i < 64; i++) pad[i] = k[i] ^ 0x5c;
  sha_init(&s);
  sha_update(&s, pad, 64);
  sha_update(&s, inner, 32);
  sha_final(&s, out);
}

bool opl_ct_equal(const uint8_t *a, const uint8_t *b, size_t len) {
  volatile uint8_t diff = 0;
  for (size_t i = 0; i < len; i++) diff |= (uint8_t)(a[i] ^ b[i]);
  return diff == 0;
}

static int hexval(uint8_t c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool blank(uint8_t c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

bool opl_key_parse(const uint8_t *file, size_t len, uint8_t key[OPL_KEY_LEN]) {
  if (len == OPL_KEY_LEN) {
    memcpy(key, file, OPL_KEY_LEN);
    return true;
  }
  while (len > 0 && blank(file[0])) { file++; len--; }
  while (len > 0 && blank(file[len - 1])) len--;
  if (len != 2 * OPL_KEY_LEN) return false;
  uint8_t k[OPL_KEY_LEN];
  for (int i = 0; i < OPL_KEY_LEN; i++) {
    const int hi = hexval(file[2 * i]), lo = hexval(file[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    k[i] = (uint8_t)(hi * 16 + lo);
  }
  memcpy(key, k, OPL_KEY_LEN);
  return true;
}

// ---- little-endian ----
static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v) { put16(p, (uint16_t)v); put16(p + 2, (uint16_t)(v >> 16)); }
static void put64(uint8_t *p, uint64_t v) { put32(p, (uint32_t)v); put32(p + 4, (uint32_t)(v >> 32)); }
static uint16_t get16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t get32(const uint8_t *p) { return (uint32_t)get16(p) | ((uint32_t)get16(p + 2) << 16); }
static uint64_t get64(const uint8_t *p) { return (uint64_t)get32(p) | ((uint64_t)get32(p + 4) << 32); }
static void putf(uint8_t *p, float f) { uint32_t u; memcpy(&u, &f, 4); put32(p, u); }
static float getf(const uint8_t *p) { uint32_t u = get32(p); float f; memcpy(&f, &u, 4); return f; }
// Bit test, so that -ffast-math cannot remove it.
static bool float_ok(float f) { uint32_t u; memcpy(&u, &f, 4); return (u & 0x7f800000u) != 0x7f800000u; }

// ---- payloads ----
size_t opl_pack_hello(uint8_t *out, size_t cap, uint32_t phone_nonce) {
  if (cap < OPL_HELLO_LEN) return 0;
  put32(out, phone_nonce);
  return OPL_HELLO_LEN;
}

bool opl_unpack_hello(const uint8_t *p, size_t len, uint32_t *phone_nonce) {
  if (len != OPL_HELLO_LEN) return false;
  *phone_nonce = get32(p);
  return true;
}

size_t opl_pack_welcome(uint8_t *out, size_t cap, const opl_welcome_t *v) {
  if (cap < OPL_WELCOME_LEN || v->session == 0 || v->locked > 1) return 0;
  put32(out, v->phone_nonce);
  put32(out + 4, v->session);
  put32(out + 8, v->capabilities);
  out[12] = v->can_bus_count;
  out[13] = v->locked;
  put16(out + 14, 0);
  return OPL_WELCOME_LEN;
}

bool opl_unpack_welcome(const uint8_t *p, size_t len, opl_welcome_t *out) {
  if (len != OPL_WELCOME_LEN || get32(p + 4) == 0 || p[13] > 1 || get16(p + 14) != 0) return false;
  out->phone_nonce = get32(p);
  out->session = get32(p + 4);
  out->capabilities = get32(p + 8);
  out->can_bus_count = p[12];
  out->locked = p[13];
  return true;
}

size_t opl_pack_pong(uint8_t *out, size_t cap, const opl_pong_t *v) {
  if (cap < OPL_PONG_LEN) return 0;
  put32(out, v->ping_seq);
  put64(out + 4, v->ping_t_us);
  return OPL_PONG_LEN;
}

bool opl_unpack_pong(const uint8_t *p, size_t len, opl_pong_t *out) {
  if (len != OPL_PONG_LEN) return false;
  out->ping_seq = get32(p);
  out->ping_t_us = get64(p + 4);
  return true;
}

size_t opl_pack_heartbeat(uint8_t *out, size_t cap, const opl_heartbeat_t *v) {
  if (cap < OPL_HEARTBEAT_LEN) return 0;
  put32(out, v->engaged ? 1u : 0u);
  put32(out + 4, v->echo_age_us);
  put64(out + 8, v->echo_t_us);
  return OPL_HEARTBEAT_LEN;
}

bool opl_unpack_heartbeat(const uint8_t *p, size_t len, opl_heartbeat_t *out) {
  if (len != OPL_HEARTBEAT_LEN || get32(p) > 1) return false;
  out->engaged = p[0] == 1;
  out->echo_age_us = get32(p + 4);
  out->echo_t_us = get64(p + 8);
  return true;
}

size_t opl_pack_set_safety(uint8_t *out, size_t cap, const opl_set_safety_t *v) {
  if (cap < OPL_SET_SAFETY_LEN) return 0;
  put16(out, v->mode);
  put16(out + 2, v->param);
  put16(out + 4, v->alternative_experience);
  put16(out + 6, 0);
  return OPL_SET_SAFETY_LEN;
}

bool opl_unpack_set_safety(const uint8_t *p, size_t len, opl_set_safety_t *out) {
  if (len != OPL_SET_SAFETY_LEN || get16(p + 6) != 0) return false;
  out->mode = get16(p);
  out->param = get16(p + 2);
  out->alternative_experience = get16(p + 4);
  return true;
}

size_t opl_pack_health(uint8_t *out, size_t cap, const opl_health_t *v) {
  if (cap < OPL_HEALTH_LEN) return 0;
  const bool b[9] = {v->controls_allowed, v->silent, v->relay_intercept, v->heartbeat_lost, v->link_stale,
                     v->estop, v->ignition, v->rx_checks_invalid, v->locked};
  const uint32_t c[12] = {v->faults, v->tx_sent, v->tx_blocked, v->rx_invalid, v->uptime_s, v->fwd_failed,
                          v->link_rx_accepted, v->link_rx_bad, v->link_rx_bad_session, v->link_rx_replay, v->link_heartbeats,
                          v->link_model_cmds};
  uint16_t flags = 0;
  for (int i = 0; i < 9; i++) flags = (uint16_t)(flags | ((b[i] ? 1u : 0u) << i));
  put16(out, v->mode);
  put16(out + 2, v->param);
  put32(out + 4, (uint32_t)v->alternative_experience);
  put16(out + 8, flags);
  put16(out + 10, v->release_reason);
  for (int i = 0; i < 12; i++) put32(out + 12 + 4 * i, c[i]);
  return OPL_HEALTH_LEN;
}

bool opl_unpack_health(const uint8_t *p, size_t len, opl_health_t *out) {
  if (len != OPL_HEALTH_LEN || (get16(p + 8) >> 9) != 0) return false;
  const uint16_t flags = get16(p + 8);
  uint32_t c[12];
  for (int i = 0; i < 12; i++) c[i] = get32(p + 12 + 4 * i);
  out->release_reason = get16(p + 10);
  out->mode = get16(p);
  out->param = get16(p + 2);
  out->alternative_experience = (int32_t)get32(p + 4);
  out->controls_allowed = (flags >> 0) & 1;
  out->silent = (flags >> 1) & 1;
  out->relay_intercept = (flags >> 2) & 1;
  out->heartbeat_lost = (flags >> 3) & 1;
  out->link_stale = (flags >> 4) & 1;
  out->estop = (flags >> 5) & 1;
  out->ignition = (flags >> 6) & 1;
  out->rx_checks_invalid = (flags >> 7) & 1;
  out->locked = (flags >> 8) & 1;
  out->faults = c[0]; out->tx_sent = c[1]; out->tx_blocked = c[2]; out->rx_invalid = c[3]; out->uptime_s = c[4];
  out->fwd_failed = c[5];
  out->link_rx_accepted = c[6]; out->link_rx_bad = c[7]; out->link_rx_bad_session = c[8]; out->link_rx_replay = c[9];
  out->link_heartbeats = c[10]; out->link_model_cmds = c[11];
  return true;
}

size_t opl_pack_model_cmd(uint8_t *out, size_t cap, const opl_model_cmd_t *v) {
  if (cap < OPL_MODEL_CMD_LEN || !float_ok(v->desired_curvature) || !float_ok(v->desired_accel) || !float_ok(v->v_ego_used) ||
      v->should_stop > 1 || v->valid > 1) return 0;
  put32(out, v->frame_id);
  putf(out + 4, v->desired_curvature);
  putf(out + 8, v->desired_accel);
  putf(out + 12, v->v_ego_used);
  out[16] = v->should_stop;
  out[17] = v->valid;
  put16(out + 18, v->age_ms);
  return OPL_MODEL_CMD_LEN;
}

bool opl_unpack_model_cmd(const uint8_t *p, size_t len, opl_model_cmd_t *out) {
  if (len != OPL_MODEL_CMD_LEN || !float_ok(getf(p + 4)) || !float_ok(getf(p + 8)) || !float_ok(getf(p + 12)) ||
      p[16] > 1 || p[17] > 1) return false;
  out->frame_id = get32(p);
  out->desired_curvature = getf(p + 4);
  out->desired_accel = getf(p + 8);
  out->v_ego_used = getf(p + 12);
  out->should_stop = p[16];
  out->valid = p[17];
  out->age_ms = get16(p + 18);
  return true;
}

size_t opl_pack_car_state(uint8_t *out, size_t cap, const opl_car_state_t *v) {
  if (cap < OPL_CAR_STATE_LEN || !float_ok(v->v_ego) || v->v_ego_valid > 1 || v->brake > 1 || v->gas > 1 ||
      v->cruise_engaged > 1) return 0;
  putf(out, v->v_ego);
  out[4] = v->v_ego_valid;
  out[5] = v->brake;
  out[6] = v->gas;
  out[7] = v->cruise_engaged;
  return OPL_CAR_STATE_LEN;
}

bool opl_unpack_car_state(const uint8_t *p, size_t len, opl_car_state_t *out) {
  if (len != OPL_CAR_STATE_LEN || !float_ok(getf(p)) || p[4] > 1 || p[5] > 1 || p[6] > 1 || p[7] > 1) return false;
  out->v_ego = getf(p);
  out->v_ego_valid = p[4];
  out->brake = p[5];
  out->gas = p[6];
  out->cruise_engaged = p[7];
  return true;
}

// ---- CAN lists ----
static bool can_frame_ok(uint32_t addr, bool extended, uint8_t flags, uint8_t len) {
  if (addr > (extended ? 0x1fffffffu : 0x7ffu) || flags > 7) return false;
  if (len <= 8) return true;
  return (flags & OPL_CAN_FD) && (len == 12 || len == 16 || len == 20 || len == 24 || len == 32 || len == 48 || len == 64);
}

bool opl_can_append(uint8_t *buf, size_t cap, size_t *used, const opl_can_frame_t *f) {
  const size_t at = *used ? *used : 1;
  if (!can_frame_ok(f->addr, f->extended, f->flags, f->len) || cap < at || cap - at < 7u + f->len) return false;
  if (*used && buf[0] == 255) return false;
  if (!*used) buf[0] = 0;
  put32(buf + at, f->addr | (f->extended ? 0x80000000u : 0u));
  buf[at + 4] = f->bus;
  buf[at + 5] = f->flags;
  buf[at + 6] = f->len;
  memcpy(buf + at + 7, f->data, f->len);
  buf[0]++;
  *used = at + 7u + f->len;
  return true;
}

static bool can_read(const uint8_t *p, size_t len, size_t *off, opl_can_frame_t *out) {
  const size_t at = *off;
  if (len - at < 7) return false;
  const uint32_t raw = get32(p + at);
  const bool extended = (raw >> 31) != 0;
  const uint32_t addr = raw & 0x7fffffffu;
  const uint8_t flags = p[at + 5], n = p[at + 6];
  if (!can_frame_ok(addr, extended, flags, n) || len - at - 7 < n) return false;
  if (out) {
    memset(out, 0, sizeof(*out));
    out->addr = addr;
    out->extended = extended;
    out->bus = p[at + 4];
    out->flags = flags;
    out->len = n;
    memcpy(out->data, p + at + 7, n);
  }
  *off = at + 7u + n;
  return true;
}

bool opl_can_begin(const uint8_t *payload, size_t len, opl_can_iter_t *it) {
  if (len < 1) return false;
  size_t off = 1;
  for (unsigned i = 0; i < payload[0]; i++) {
    if (!can_read(payload, len, &off, NULL)) return false;
  }
  if (off != len) return false;
  it->p = payload;
  it->len = len;
  it->off = 1;
  it->left = payload[0];
  return true;
}

bool opl_can_next(opl_can_iter_t *it, opl_can_frame_t *out) {
  if (it->left == 0 || !can_read(it->p, it->len, &it->off, out)) return false;
  it->left--;
  return true;
}

// ---- messages ----
static bool header_ok(uint8_t type, uint32_t session, uint32_t seq) {
  if (type == OPL_HELLO) return session == 0;
  return session != 0 && seq != 0;
}

static bool payload_ok(uint8_t type, uint32_t session, const uint8_t *p, size_t len) {
  union {
    uint32_t u32;
    opl_welcome_t welcome;
    opl_pong_t pong;
    opl_set_safety_t safety;
    opl_health_t health;
    opl_heartbeat_t beat;
    opl_model_cmd_t cmd;
    opl_car_state_t car;
    opl_can_iter_t it;
  } v;
  switch (type) {
    case OPL_HELLO: return opl_unpack_hello(p, len, &v.u32);
    case OPL_WELCOME: return opl_unpack_welcome(p, len, &v.welcome) && v.welcome.session == session;
    case OPL_PING: return len == OPL_PING_LEN;
    case OPL_PONG: return opl_unpack_pong(p, len, &v.pong);
    case OPL_HEARTBEAT: return opl_unpack_heartbeat(p, len, &v.beat);
    case OPL_SET_SAFETY: return opl_unpack_set_safety(p, len, &v.safety);
    case OPL_CAN_TX:
    case OPL_CAN_RX: return opl_can_begin(p, len, &v.it);
    case OPL_HEALTH: return opl_unpack_health(p, len, &v.health);
    case OPL_MODEL_CMD: return opl_unpack_model_cmd(p, len, &v.cmd);
    case OPL_CAR_STATE: return opl_unpack_car_state(p, len, &v.car);
    default: return false;
  }
}

// Header and tag around a payload that may already sit at out + OPL_HEADER_LEN. cap has been checked.
static size_t seal(uint8_t *out, uint8_t version, uint8_t type, uint32_t session, uint32_t seq, uint64_t t_us,
                   const uint8_t *payload, size_t len, const uint8_t key[OPL_KEY_LEN]) {
  if (len > 0) memmove(out + OPL_HEADER_LEN, payload, len);
  out[0] = 'O';
  out[1] = 'L';
  out[2] = version;
  out[3] = type;
  put32(out + 4, session);
  put32(out + 8, seq);
  put64(out + 12, t_us);
  put16(out + 20, (uint16_t)len);
  put16(out + 22, 0);
  uint8_t mac[32];
  opl_hmac_sha256(key, OPL_KEY_LEN, out, OPL_HEADER_LEN + len, mac);
  memcpy(out + OPL_HEADER_LEN + len, mac, OPL_TAG_LEN);
  return OPL_HEADER_LEN + len + OPL_TAG_LEN;
}

size_t opl_encode(uint8_t *out, size_t cap, uint8_t type, uint32_t session, uint32_t seq, uint64_t t_us,
                  const uint8_t *payload, size_t len, const uint8_t key[OPL_KEY_LEN]) {
  if (len > OPL_MAX_PAYLOAD || cap < OPL_HEADER_LEN + len + OPL_TAG_LEN) return 0;
  if (!header_ok(type, session, seq) || !payload_ok(type, session, payload, len)) return 0;
  return seal(out, OPL_VERSION, type, session, seq, t_us, payload, len, key);
}

static size_t nonce_only(uint8_t *out, size_t cap, uint8_t version, uint8_t type, uint64_t t_us, uint32_t nonce,
                         const uint8_t key[OPL_KEY_LEN]) {
  uint8_t p[4];
  if (cap < OPL_HEADER_LEN + sizeof(p) + OPL_TAG_LEN) return 0;
  put32(p, nonce);
  return seal(out, version, type, 0, 0, t_us, p, sizeof(p), key);
}

size_t opl_encode_hello_as(uint8_t *out, size_t cap, uint8_t version, uint64_t t_us, uint32_t nonce, const uint8_t key[OPL_KEY_LEN]) {
  return nonce_only(out, cap, version, OPL_HELLO, t_us, nonce, key);
}

size_t opl_encode_version_reply(uint8_t *out, size_t cap, uint64_t t_us, uint32_t nonce, const uint8_t key[OPL_KEY_LEN]) {
  return nonce_only(out, cap, OPL_VERSION, OPL_WELCOME, t_us, nonce, key);
}

uint8_t opl_peek_version(const uint8_t *buf, size_t len, const uint8_t key[OPL_KEY_LEN], uint8_t *type, uint32_t *nonce) {
  if (len < OPL_HEADER_LEN + 4 + OPL_TAG_LEN || len > OPL_MAX_DATAGRAM || buf[0] != 'O' || buf[1] != 'L' || buf[2] == OPL_VERSION ||
      (buf[3] != OPL_HELLO && buf[3] != OPL_WELCOME)) return 0;
  const size_t n = get16(buf + 20);
  if (n != len - OPL_HEADER_LEN - OPL_TAG_LEN) return 0;
  uint8_t mac[32];
  opl_hmac_sha256(key, OPL_KEY_LEN, buf, OPL_HEADER_LEN + n, mac);
  if (!opl_ct_equal(mac, buf + OPL_HEADER_LEN + n, OPL_TAG_LEN)) return 0;
  *type = buf[3];
  *nonce = get32(buf + OPL_HEADER_LEN);
  return buf[2];
}

opl_err_t opl_decode(const uint8_t *buf, size_t len, const uint8_t key[OPL_KEY_LEN], opl_msg_t *out) {
  if (len < OPL_HEADER_LEN + OPL_TAG_LEN || len > OPL_MAX_DATAGRAM) return OPL_ERR_LENGTH;
  if (buf[0] != 'O' || buf[1] != 'L') return OPL_ERR_MAGIC;
  if (buf[2] != OPL_VERSION) return OPL_ERR_VERSION;
  const size_t n = get16(buf + 20);
  if (n != len - OPL_HEADER_LEN - OPL_TAG_LEN) return OPL_ERR_LENGTH;
  uint8_t mac[32];
  opl_hmac_sha256(key, OPL_KEY_LEN, buf, OPL_HEADER_LEN + n, mac);
  if (!opl_ct_equal(mac, buf + OPL_HEADER_LEN + n, OPL_TAG_LEN)) return OPL_ERR_TAG;
  const uint8_t type = buf[3];
  const uint32_t session = get32(buf + 4), seq = get32(buf + 8);
  if (get16(buf + 22) != 0 || !header_ok(type, session, seq) || !payload_ok(type, session, buf + OPL_HEADER_LEN, n)) {
    return OPL_ERR_FORMAT;
  }
  out->type = type;
  out->session = session;
  out->seq = seq;
  out->t_us = get64(buf + 12);
  out->len = (uint16_t)n;
  out->payload = buf + OPL_HEADER_LEN;
  return OPL_OK;
}

void opl_rx_init(opl_rx_t *rx, opl_sender_t sender) {
  rx->session = 0;
  rx->last_seq = 0;
  rx->sender = (uint8_t)sender;
}

void opl_rx_start(opl_rx_t *rx, uint32_t session, uint32_t last_seq) {
  rx->session = session;
  rx->last_seq = last_seq;
}

static bool sends(uint8_t sender, uint8_t type) {
  switch (type) {
    case OPL_PING:
    case OPL_PONG: return true;
    case OPL_HEARTBEAT:
    case OPL_SET_SAFETY:
    case OPL_CAN_TX:
    case OPL_MODEL_CMD: return sender == OPL_FROM_PHONE;
    case OPL_WELCOME:
    case OPL_CAN_RX:
    case OPL_HEALTH:
    case OPL_CAR_STATE: return sender == OPL_FROM_BRIDGE;
    default: return false;
  }
}

opl_err_t opl_rx_check(opl_rx_t *rx, const opl_msg_t *m) {
  if (rx->session == 0 || m->session != rx->session) return OPL_ERR_SESSION;
  if (!sends(rx->sender, m->type)) return OPL_ERR_DIRECTION;
  if (m->seq <= rx->last_seq) return OPL_ERR_REPLAY;
  rx->last_seq = m->seq;
  return OPL_OK;
}
