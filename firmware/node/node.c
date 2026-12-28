// See node.h and README.md.
#include <string.h>

#include "node.h"

#define MODE_SILENT 0U                  // SAFETY_SILENT
#define HEALTH_PERIOD_US 100000U
#define HEALTH_MIN_GAP_US 10000U        // between HEALTHs sent because something changed
#define CAN_FLUSH_US 5000U
#define HELLO_MEMORY 64U                // connection attempts whose HELLOs are remembered
#define MAX_AGE_US GATE_LINK_STALE_US   // how old a message may be
#define STALE_RESET_US 1000000U         // only old messages for this long: end the session
#define ECHO_AGE_MAX_US 2000000U        // the phone gives up a silent link after 1 s
#define CARRY_MAX_US 2000000U           // how long a heartbeat's age may build on the one before it
#define BEAT_RECENT_US 1000000U         // how long a heartbeat dates the phone's other messages

typedef struct {
  uint64_t level, at_us;  // level in millionths of a token
  uint32_t rate, burst;   // per second, tokens
} bucket_t;

struct node {
  node_hal_t hal;
  void *ctx;
  uint8_t key[OPL_KEY_LEN];
  uint8_t can_bus_count;

  opl_rx_t rx;            // session 0: none
  uint32_t tx_seq;
  bool welcome_pending;
  uint32_t welcome_nonce;

  struct { uint32_t nonce; uint64_t t_us; } seen[HELLO_MEMORY];
  uint32_t seen_count, seen_next;

  uint64_t welcome_t_us, last_tx_t_us, echo_t_us;   // our clock: WELCOME, newest message sent, newest echo accepted
  uint64_t beat_t_us, beat_rx_us, beat_age_us;      // newest accepted heartbeat: phone clock, our clock, its age then
  bool beat_seen;
  uint64_t beat_echo_us;  // our clock: when that age last came from an echo and not from the heartbeat before
  uint64_t stale_since_us, stale_last_us;

  uint64_t last_health_us, next_health_us, last_heartbeat_us;
  uint32_t link_release_us;
  gate_status_t shown;    // as in the last HEALTH

  uint64_t can_since_us;
  size_t can_used;
  uint8_t can_list[OPL_MAX_PAYLOAD];
  uint8_t out[OPL_MAX_DATAGRAM];

  bucket_t session_bucket, hello_bucket, can_bucket;
  node_info_t info;
};

size_t node_size(void) { return sizeof(struct node); }

static uint64_t now_us(const node_t *n) { return n->hal.now64_us(n->ctx); }

static void bucket_init(bucket_t *b, uint64_t now, uint32_t rate, uint32_t burst) {
  b->rate = rate;
  b->burst = burst;
  b->level = (uint64_t)burst * 1000000U;
  b->at_us = now;
}

static bool bucket_take(bucket_t *b, uint64_t now) {
  uint64_t dt = now - b->at_us;
  b->at_us = now;
  if (dt > 1000000U) dt = 1000000U;
  b->level += dt * b->rate;
  const uint64_t cap = (uint64_t)b->burst * 1000000U;
  if (b->level > cap) b->level = cap;
  if (b->level < 1000000U) return false;
  b->level -= 1000000U;
  return true;
}

static void end_session(node_t *n) {
  (void)gate_set_mode(MODE_SILENT, 0U);
  opl_rx_start(&n->rx, 0, 0);
  n->welcome_pending = false;
  n->can_used = 0;
  n->stale_since_us = 0;
}

static void send_msg(node_t *n, uint8_t type, const uint8_t *payload, size_t len) {
  if (n->rx.session == 0) return;
  if (n->tx_seq == UINT32_MAX) {
    end_session(n);
    return;
  }
  const uint64_t t = now_us(n);
  const size_t size = opl_encode(n->out, sizeof(n->out), type, n->rx.session, n->tx_seq + 1, t, payload, len, n->key);
  if (size) {
    n->tx_seq++;
    n->last_tx_t_us = t;
    n->hal.send_datagram(n->ctx, n->out, size);
  }
}

// Everything in HEALTH except the counters and the uptime.
static bool status_changed(const gate_status_t *a, const gate_status_t *b) {
  return a->mode != b->mode || a->param != b->param || a->alternative_experience != b->alternative_experience ||
         a->controls_allowed != b->controls_allowed || a->silent != b->silent || a->relay_intercept != b->relay_intercept ||
         a->heartbeat_lost != b->heartbeat_lost || a->link_stale != b->link_stale || a->estop != b->estop ||
         a->ignition != b->ignition || a->rx_checks_invalid != b->rx_checks_invalid || a->locked != b->locked ||
         a->faults != b->faults || a->release_reason != b->release_reason;
}

static void send_health(node_t *n, const gate_status_t *s) {
  const opl_health_t h = {
    .mode = s->mode, .param = s->param, .alternative_experience = s->alternative_experience,
    .controls_allowed = s->controls_allowed, .silent = s->silent, .relay_intercept = s->relay_intercept,
    .heartbeat_lost = s->heartbeat_lost, .link_stale = s->link_stale, .estop = s->estop, .ignition = s->ignition,
    .rx_checks_invalid = s->rx_checks_invalid, .locked = s->locked, .release_reason = s->release_reason,
    .fwd_failed = s->fwd_failed,
    .faults = s->faults, .tx_sent = s->tx_sent, .tx_blocked = s->tx_blocked, .rx_invalid = s->rx_invalid, .uptime_s = s->uptime_s,
    .link_rx_accepted = n->info.rx_accepted, .link_rx_bad = n->info.rx_bad, .link_rx_bad_session = n->info.rx_bad_session,
    .link_rx_replay = n->info.rx_replay, .link_heartbeats = n->info.heartbeats, .link_model_cmds = n->info.model_cmds};
  uint8_t p[OPL_HEALTH_LEN];
  const size_t len = opl_pack_health(p, sizeof(p), &h);
  const uint64_t now = now_us(n);
  n->shown = *s;
  n->last_health_us = now;
  n->next_health_us = now + HEALTH_PERIOD_US;
  send_msg(n, OPL_HEALTH, p, len);
}

static void flush_can(node_t *n) {
  if (n->can_used == 0) return;
  if (bucket_take(&n->can_bucket, now_us(n))) {
    send_msg(n, OPL_CAN_RX, n->can_list, n->can_used);
  } else {
    n->info.can_rx_dropped++;
  }
  n->can_used = 0;
}

static void queue_can(node_t *n, const gate_frame_t *f, uint8_t flags) {
  if (n->rx.session == 0 || n->welcome_pending || f->len > sizeof(f->data)) return;
  opl_can_frame_t c;
  c.addr = f->addr;
  c.extended = f->extended;
  c.bus = f->bus;
  c.flags = (uint8_t)(flags | (f->fd ? OPL_CAN_FD : 0));
  c.len = f->len;
  memcpy(c.data, f->data, f->len);
  if (!opl_can_append(n->can_list, sizeof(n->can_list), &n->can_used, &c)) {
    flush_can(n);  // full (or the frame is not encodable, and then this append fails too)
    if (!opl_can_append(n->can_list, sizeof(n->can_list), &n->can_used, &c)) return;
  }
  if (n->can_list[0] == 1) n->can_since_us = now_us(n);
}

void node_init(node_t *n, const node_hal_t *hal, void *ctx, const uint8_t key[32], uint8_t can_bus_count) {
  memset(n, 0, sizeof(*n));
  n->hal = *hal;
  n->ctx = ctx;
  memcpy(n->key, key, OPL_KEY_LEN);
  n->can_bus_count = can_bus_count;
  opl_rx_init(&n->rx, OPL_FROM_PHONE);
  const uint64_t now = now_us(n);
  bucket_init(&n->session_bucket, now, 1000U, 200U);
  bucket_init(&n->hello_bucket, now, 50U, 20U);
  bucket_init(&n->can_bucket, now, 1000U, 100U);
  gate_init(&n->hal.gate, ctx);
  gate_get_status(&n->shown);
}

void node_set_link_release_us(node_t *n, uint32_t us) { n->link_release_us = us; }

void node_get_info(const node_t *n, node_info_t *out) {
  *out = n->info;
  out->session = n->rx.session;
}

size_t node_version_reply(node_t *n, const uint8_t *buf, size_t len, uint8_t *out, size_t cap) {
  uint8_t type;
  uint32_t nonce;
  if (len > OPL_HEADER_LEN + 64 + OPL_TAG_LEN || len < OPL_HEADER_LEN + OPL_TAG_LEN || buf[2] == OPL_VERSION || buf[3] != OPL_HELLO ||
      !bucket_take(&n->hello_bucket, now_us(n))) return 0;
  return opl_peek_version(buf, len, n->key, &type, &nonce) ? opl_encode_version_reply(out, cap, now_us(n), nonce, n->key) : 0;
}

static bool on_hello(node_t *n, const opl_msg_t *m) {
  uint32_t nonce;
  if (!opl_unpack_hello(m->payload, m->len, &nonce)) {
    n->info.rx_bad++;
    return false;
  }
  // A HELLO with a nonce we know and a clock that is not newer is a copy, a recording, or a retry that was overtaken.
  uint32_t slot = 0;
  while (slot < n->seen_count && n->seen[slot].nonce != nonce) slot++;
  if (slot < n->seen_count) {
    if (m->t_us <= n->seen[slot].t_us) {
      n->info.rx_replay++;
      return false;
    }
  } else {
    slot = n->seen_next;
    n->seen_next = (n->seen_next + 1U) % HELLO_MEMORY;
    if (n->seen_count < HELLO_MEMORY) n->seen_count++;
  }
  n->seen[slot].nonce = nonce;
  n->seen[slot].t_us = m->t_us;

  const uint32_t old = n->rx.session;
  const bool takeover = old != 0 && !n->welcome_pending;
  uint32_t session = n->hal.random32(n->ctx);
  while (session == 0 || session == old) session++;

  (void)gate_set_mode(MODE_SILENT, 0U);
  if (takeover) {
    // The peer is still the old one here, so it hears that its session is over and the car is back to stock.
    gate_status_t s;
    gate_get_status(&s);
    n->info.takeovers++;
    send_health(n, &s);
  }

  opl_rx_start(&n->rx, session, 0);
  n->tx_seq = 0;
  n->welcome_pending = true;  // sent by node_poll, after the platform has adopted the sender
  n->welcome_nonce = nonce;
  n->can_used = 0;
  n->stale_since_us = 0;
  n->beat_seen = false;
  return true;
}

// Phone and bridge clocks are not synchronised and are never compared. A heartbeat names one of our own messages and says
// how long the phone has had it, so on our clock it was sent no earlier than echo_t_us + echo_age_us. The age this gives is
// the heartbeat's own delay plus that of the echoed message. Returns false if the echo cannot be true.
// The heartbeat before gives a second limit: its age, plus the time since it arrived, less the time between the two on the
// phone. The smaller one counts, so a short hold on the way down alone does not make a prompt heartbeat look old. Without a
// smaller echo age for CARRY_MAX_US the echo counts again, so a jump of the phone's clock cannot be carried on for long.
static bool beat_age(const node_t *n, const opl_heartbeat_t *h, uint64_t t_us, uint64_t now, uint64_t *age, bool *carried) {
  if (n->welcome_pending || h->echo_t_us < n->welcome_t_us || h->echo_t_us < n->echo_t_us || h->echo_t_us > n->last_tx_t_us ||
      h->echo_t_us > now || h->echo_age_us > ECHO_AGE_MAX_US) return false;
  // 1/1024 more, so that a phone clock running up to 976 ppm fast cannot make the heartbeat look newer than it is
  const uint64_t since_echo = now - h->echo_t_us + (h->echo_age_us >> 10);
  if (since_echo < h->echo_age_us) return false;
  *age = since_echo - h->echo_age_us;
  if (n->beat_seen && t_us > n->beat_t_us && now - n->beat_echo_us <= CARRY_MAX_US) {
    const uint64_t apart = t_us - n->beat_t_us;
    const uint64_t since_sent = n->beat_age_us + (now - n->beat_rx_us) + (apart >> 10);
    if (since_sent >= apart && since_sent - apart < *age) {
      *age = since_sent - apart;
      *carried = true;
    }
  }
  return true;
}

// Every other message is dated by the newest accepted heartbeat: the phone's clock is only used for the short time between
// the two. False without a recent heartbeat.
static bool dated_age(const node_t *n, uint64_t t_us, uint64_t now, uint64_t *age) {
  if (!n->beat_seen || now - n->beat_rx_us > BEAT_RECENT_US) return false;
  const int64_t after = (int64_t)(t_us - n->beat_t_us);
  if (after > (int64_t)BEAT_RECENT_US || after < -(int64_t)BEAT_RECENT_US) return false;
  const int64_t a = (int64_t)(n->beat_age_us + (now - n->beat_rx_us)) - after;
  *age = a > 0 ? (uint64_t)a : 0;
  return true;
}

// A message that is too old is dropped and changes nothing. After a second of only such messages the session ends.
static void drop_old(node_t *n, uint64_t now) {
  n->info.rx_replay++;
  n->info.stale++;
  if (n->stale_since_us == 0 || now - n->stale_last_us >= STALE_RESET_US) n->stale_since_us = now;
  n->stale_last_us = now;
  if (now - n->stale_since_us >= STALE_RESET_US) end_session(n);
}

static void on_set_safety(const opl_set_safety_t *v) {
  gate_status_t s;
  gate_get_status(&s);
  const int alt = v->alternative_experience;
  if (s.alternative_experience != alt && gate_set_alternative_experience(alt) != GATE_OK) {
    (void)gate_set_mode(MODE_SILENT, 0U);  // it can only change outside car modes
    (void)gate_set_alternative_experience(alt);
  }
  (void)gate_set_mode(v->mode, v->param);  // refused without a fresh heartbeat. A refusal ends in SILENT, which HEALTH shows
}

static void on_can_tx(node_t *n, const opl_msg_t *m) {
  opl_can_iter_t it;
  opl_can_frame_t c;
  if (!opl_can_begin(m->payload, m->len, &it)) return;
  while (opl_can_next(&it, &c)) {
    gate_frame_t f;
    memset(&f, 0, sizeof(f));
    f.addr = c.addr;
    f.extended = c.extended;
    f.fd = (c.flags & OPL_CAN_FD) != 0;
    f.bus = c.bus;
    f.len = c.len;
    memcpy(f.data, c.data, c.len);
    const gate_tx_t r = gate_can_tx(&f);
    if (r == GATE_TX_SENT) {
      queue_can(n, &f, OPL_CAN_RETURNED);
    } else if (r == GATE_TX_QUEUE_FULL) {
      n->info.tx_queue_full++;
    } else {
      queue_can(n, &f, OPL_CAN_REJECTED);
    }
  }
}

bool node_on_datagram(node_t *n, const uint8_t *buf, size_t len) {
  gate_tick();  // here too, so that a stream of datagrams cannot keep the gate from ticking
  const uint64_t now = now_us(n);

  // Cheap checks first, so that junk costs no HMAC.
  if (len < OPL_HEADER_LEN + OPL_TAG_LEN || len > OPL_MAX_DATAGRAM || buf[0] != 'O' || buf[1] != 'L' || buf[2] != OPL_VERSION) {
    n->info.rx_bad++;
    return false;
  }
  const bool hello = buf[3] == OPL_HELLO;
  const uint32_t session = (uint32_t)buf[4] | ((uint32_t)buf[5] << 8) | ((uint32_t)buf[6] << 16) | ((uint32_t)buf[7] << 24);
  if (!hello && (n->rx.session == 0 || session != n->rx.session)) {
    n->info.rx_bad_session++;
    return false;
  }
  if (!bucket_take(hello ? &n->hello_bucket : &n->session_bucket, now)) {
    n->info.rate_dropped++;
    return false;
  }
  opl_msg_t m;
  if (opl_decode(buf, len, n->key, &m) != OPL_OK) {
    n->info.rx_bad++;
    return false;
  }
  if (hello) return on_hello(n, &m);

  // The bridge never sends PING, so a PONG can only be its own, reflected. It must not move the sequence window.
  if (m.type == OPL_PONG) {
    n->info.rx_bad++;
    return false;
  }
  opl_rx_t rx = n->rx;
  const opl_err_t e = opl_rx_check(&rx, &m);
  if (e != OPL_OK) {
    if (e == OPL_ERR_REPLAY) n->info.rx_replay++;
    else if (e == OPL_ERR_SESSION) n->info.rx_bad_session++;
    else n->info.rx_bad++;
    return false;
  }
  opl_heartbeat_t beat = {0};
  uint64_t age = 0;
  bool carried = false;
  if (m.type == OPL_HEARTBEAT) {
    if (!opl_unpack_heartbeat(m.payload, m.len, &beat) || !beat_age(n, &beat, m.t_us, now, &age, &carried)) {
      n->info.rx_bad++;
      return false;
    }
  } else if (m.type != OPL_PING && !dated_age(n, m.t_us, now, &age)) {  // a PING changes nothing, so it needs no age
    n->info.rx_replay++;
    n->info.stale++;
    return false;
  }
  if (age >= MAX_AGE_US) {
    drop_old(n, now);
    return false;
  }
  if (m.type != OPL_PING) n->stale_since_us = 0;
  n->rx = rx;
  n->info.rx_accepted++;

  switch (m.type) {
    case OPL_PING: {
      const opl_pong_t pong = {m.seq, m.t_us};
      uint8_t p[OPL_PONG_LEN];
      send_msg(n, OPL_PONG, p, opl_pack_pong(p, sizeof(p), &pong));
      break;
    }
    case OPL_HEARTBEAT:
      n->echo_t_us = beat.echo_t_us;
      n->beat_seen = true;
      n->beat_t_us = m.t_us;
      n->beat_rx_us = now;
      n->beat_age_us = age;
      if (!carried) n->beat_echo_us = now;
      gate_heartbeat(beat.engaged, (uint32_t)age);
      n->info.heartbeats++;
      n->last_heartbeat_us = now - age;
      break;
    case OPL_SET_SAFETY: {
      opl_set_safety_t v;
      if (opl_unpack_set_safety(m.payload, m.len, &v)) {
        on_set_safety(&v);
      }
      break;
    }
    case OPL_CAN_TX:
      on_can_tx(n, &m);
      break;
    case OPL_MODEL_CMD: {
      opl_model_cmd_t cmd;
      if (opl_unpack_model_cmd(m.payload, m.len, &cmd)) {
        n->info.model_cmds++;
        if (n->hal.on_model_cmd != NULL) n->hal.on_model_cmd(n->ctx, &cmd);
      }
      break;
    }
    default:
      break;
  }
  return true;
}

void node_on_can_rx(node_t *n, const gate_frame_t *f) {
  gate_tick();
  gate_on_can_rx(f);
  queue_can(n, f, 0);
}

void node_poll(node_t *n) {
  gate_tick();
  const uint64_t now = now_us(n);
  gate_status_t s;
  gate_get_status(&s);
  if (n->link_release_us != 0 && s.relay_intercept && now - n->last_heartbeat_us >= n->link_release_us) {
    (void)gate_set_mode(MODE_SILENT, 0U);
    n->info.link_releases++;
    gate_get_status(&s);
  }
  if (n->rx.session == 0) return;

  if (n->welcome_pending) {
    const opl_welcome_t w = {.phone_nonce = n->welcome_nonce, .session = n->rx.session, .capabilities = 0,
                             .can_bus_count = n->can_bus_count, .locked = s.locked};
    uint8_t p[OPL_WELCOME_LEN];
    const size_t len = opl_pack_welcome(p, sizeof(p), &w);
    n->welcome_pending = false;
    n->next_health_us = now;
    n->welcome_t_us = now_us(n);
    send_msg(n, OPL_WELCOME, p, len);
  }
  if (now >= n->next_health_us || (status_changed(&s, &n->shown) && now - n->last_health_us >= HEALTH_MIN_GAP_US)) {
    send_health(n, &s);
  }
  if (n->can_used != 0 && now - n->can_since_us >= CAN_FLUSH_US) flush_can(n);
}
