#include "opl_client.h"
#include <stdlib.h>
#include <string.h>

struct opl_client {
  opl_client_config_t cfg;
  uint8_t key[OPL_KEY_LEN];
  opl_client_state_t state;
  opl_rx_t rx;
  uint32_t nonce, tx_seq;
  uint64_t next_hello_us, next_heartbeat_us, next_ping_us, last_rx_us, welcome_t_us;
  uint64_t alive_us;
  bool alive_set, engaged, pong_due, hb_held;
  opl_pong_t pong;
  uint32_t first_ping_seq;
  uint32_t rtt[OPL_RTT_WINDOW];
  uint32_t rtt_count, rtt_next, rtt_max, pings, pongs;
  opl_client_counters_t n;
};

opl_client_config_t opl_client_default_config(void) {
  opl_client_config_t c = {200000u, 1000000u, 50000u, 150000u, 100000u};
  return c;
}

size_t opl_client_size(void) { return sizeof(struct opl_client); }

void opl_client_init(opl_client_t *c, const opl_client_config_t *cfg, const uint8_t key[OPL_KEY_LEN]) {
  memset(c, 0, sizeof(*c));
  c->cfg = *cfg;
  memcpy(c->key, key, OPL_KEY_LEN);
  opl_rx_init(&c->rx, OPL_FROM_BRIDGE);
}

static void reconnect(opl_client_t *c, uint64_t now_us) {
  c->state = OPL_CLIENT_CONNECTING;
  opl_rx_start(&c->rx, 0, 0);
  c->nonce++;  // a WELCOME for an earlier attempt, or a recorded one, no longer matches
  c->next_hello_us = now_us;
  c->pong_due = false;
  c->hb_held = false;
}

void opl_client_start(opl_client_t *c, uint64_t now_us, uint32_t random) {
  memset(&c->n, 0, sizeof(c->n));
  c->rtt_count = c->rtt_next = c->rtt_max = c->pings = c->pongs = 0;
  c->alive_set = false;
  c->engaged = false;
  c->nonce = random;
  reconnect(c, now_us);
}

void opl_client_stop(opl_client_t *c) {
  c->state = OPL_CLIENT_STOPPED;
  c->alive_set = false;
  opl_rx_start(&c->rx, 0, 0);
}

opl_client_state_t opl_client_state(const opl_client_t *c) { return c->state; }

void opl_client_alive(opl_client_t *c, uint64_t at_us, bool engaged) {
  c->alive_us = at_us;
  c->alive_set = true;
  c->engaged = engaged;
  if (c->hb_held) {  // goes out at the next poll, not at the next period
    c->hb_held = false;
    c->next_heartbeat_us = at_us;
  }
}

// The one place that builds in-session datagrams. seq never wraps: a new session is made instead.
static size_t emit(opl_client_t *c, uint64_t now_us, uint8_t type, const uint8_t *payload, size_t len, uint8_t *out, size_t cap) {
  if (c->state != OPL_CLIENT_CONNECTED) return 0;
  if (c->tx_seq == UINT32_MAX) {
    reconnect(c, now_us);
    return 0;
  }
  const size_t n = opl_encode(out, cap, type, c->rx.session, c->tx_seq + 1, now_us, payload, len, c->key);
  if (n) {
    c->tx_seq++;
    c->n.tx++;
  }
  return n;
}

size_t opl_client_poll(opl_client_t *c, uint64_t now_us, uint8_t *out, size_t cap) {
  if (c->state == OPL_CLIENT_STOPPED) return 0;
  if (c->state == OPL_CLIENT_CONNECTED && now_us > c->last_rx_us && now_us - c->last_rx_us > c->cfg.link_timeout_us) {
    reconnect(c, now_us);
  }
  if (c->state == OPL_CLIENT_CONNECTING) {
    uint8_t p[OPL_HELLO_LEN];
    if (now_us < c->next_hello_us) return 0;
    opl_pack_hello(p, sizeof(p), c->nonce);
    const size_t n = opl_encode(out, cap, OPL_HELLO, 0, 0, now_us, p, sizeof(p), c->key);
    if (n) {
      c->next_hello_us = now_us + c->cfg.hello_retry_us;
      c->n.tx++;
    }
    return n;
  }
  if (c->pong_due) {
    uint8_t p[OPL_PONG_LEN];
    opl_pack_pong(p, sizeof(p), &c->pong);
    c->pong_due = false;
    return emit(c, now_us, OPL_PONG, p, sizeof(p), out, cap);
  }
  if (now_us >= c->next_heartbeat_us) {
    const uint64_t age = now_us > c->alive_us ? now_us - c->alive_us : c->alive_us - now_us;  // alive may be stamped just after now
    const bool fresh = c->alive_set && age <= c->cfg.alive_max_age_us;
    if (fresh) {
      uint8_t p[OPL_HEARTBEAT_LEN];
      opl_pack_heartbeat(p, sizeof(p), c->engaged);
      const size_t n = emit(c, now_us, OPL_HEARTBEAT, p, sizeof(p), out, cap);
      if (n) {
        // Keep the grid, but never send a burst to catch up.
        c->next_heartbeat_us += c->cfg.heartbeat_period_us;
        if (c->next_heartbeat_us <= now_us) c->next_heartbeat_us = now_us + c->cfg.heartbeat_period_us;
        c->n.heartbeats_sent++;
      }
      return n;
    }
    c->n.heartbeats_held++;
    c->hb_held = true;
    c->next_heartbeat_us = now_us + c->cfg.heartbeat_period_us;
  }
  if (c->cfg.ping_period_us && now_us >= c->next_ping_us) {
    const size_t n = emit(c, now_us, OPL_PING, NULL, 0, out, cap);
    if (n) {
      if (c->first_ping_seq == 0) c->first_ping_seq = c->tx_seq;
      c->next_ping_us = now_us + c->cfg.ping_period_us;
      c->pings++;
    }
    return n;
  }
  return 0;
}

static void accept_welcome(opl_client_t *c, uint64_t now_us, const opl_msg_t *m, opl_event_t *ev) {
  opl_welcome_t w;
  if (!opl_unpack_welcome(m->payload, m->len, &w) || w.phone_nonce != c->nonce) {
    ev->error = OPL_ERR_SESSION;
    return;
  }
  // HELLO retries reuse the nonce, and each one makes the bridge start a new session. Follow the newest.
  if (c->state == OPL_CLIENT_CONNECTED && (w.session == c->rx.session || m->t_us <= c->welcome_t_us)) {
    ev->error = OPL_ERR_REPLAY;
    return;
  }
  opl_rx_start(&c->rx, w.session, m->seq);
  c->state = OPL_CLIENT_CONNECTED;
  c->tx_seq = 0;
  c->welcome_t_us = m->t_us;
  c->last_rx_us = now_us;
  c->next_heartbeat_us = now_us;
  c->next_ping_us = now_us;
  c->first_ping_seq = 0;
  c->pong_due = false;
  c->n.sessions++;
  c->n.rx_accepted++;
  ev->kind = OPL_EV_CONNECTED;
  ev->welcome = w;
}

void opl_client_on_datagram(opl_client_t *c, uint64_t now_us, const uint8_t *buf, size_t len, opl_event_t *ev) {
  opl_msg_t m;
  memset(ev, 0, sizeof(*ev));
  if (c->state == OPL_CLIENT_STOPPED) return;
  ev->error = opl_decode(buf, len, c->key, &m);
  if (ev->error == OPL_OK && m.type == OPL_WELCOME) {
    accept_welcome(c, now_us, &m, ev);
  } else if (ev->error == OPL_OK) {
    ev->error = opl_rx_check(&c->rx, &m);
    if (ev->error == OPL_OK) {
      c->last_rx_us = now_us;
      c->n.rx_accepted++;
      switch (m.type) {
        case OPL_PING:
          c->pong.ping_seq = m.seq;
          c->pong.ping_t_us = m.t_us;
          c->pong_due = true;
          break;
        case OPL_PONG: {
          opl_pong_t p;
          if (opl_unpack_pong(m.payload, m.len, &p) && c->first_ping_seq != 0 && p.ping_seq >= c->first_ping_seq &&
              p.ping_seq <= c->tx_seq && p.ping_t_us <= now_us && now_us - p.ping_t_us <= UINT32_MAX) {
            const uint32_t rtt = (uint32_t)(now_us - p.ping_t_us);
            c->rtt[c->rtt_next] = rtt;
            c->rtt_next = (c->rtt_next + 1) % OPL_RTT_WINDOW;
            if (c->rtt_count < OPL_RTT_WINDOW) c->rtt_count++;
            if (rtt > c->rtt_max) c->rtt_max = rtt;
            c->pongs++;
            ev->kind = OPL_EV_RTT;
            ev->rtt_us = rtt;
          }
          break;
        }
        case OPL_HEALTH:
          if (opl_unpack_health(m.payload, m.len, &ev->health)) ev->kind = OPL_EV_HEALTH;
          break;
        case OPL_CAR_STATE:
          if (opl_unpack_car_state(m.payload, m.len, &ev->car_state)) ev->kind = OPL_EV_CAR_STATE;
          break;
        case OPL_CAN_RX:
          if (opl_can_begin(m.payload, m.len, &ev->can)) ev->kind = OPL_EV_CAN_RX;
          break;
        default:
          break;
      }
    }
  }
  if (ev->error != OPL_OK) c->n.rx_dropped++;
}

size_t opl_client_model_cmd(opl_client_t *c, uint64_t now_us, const opl_model_cmd_t *cmd, uint8_t *out, size_t cap) {
  uint8_t p[OPL_MODEL_CMD_LEN];
  if (!opl_pack_model_cmd(p, sizeof(p), cmd)) return 0;
  return emit(c, now_us, OPL_MODEL_CMD, p, sizeof(p), out, cap);
}

size_t opl_client_set_safety(opl_client_t *c, uint64_t now_us, const opl_set_safety_t *s, uint8_t *out, size_t cap) {
  uint8_t p[OPL_SET_SAFETY_LEN];
  if (!opl_pack_set_safety(p, sizeof(p), s)) return 0;
  return emit(c, now_us, OPL_SET_SAFETY, p, sizeof(p), out, cap);
}

size_t opl_client_can_tx(opl_client_t *c, uint64_t now_us, const uint8_t *payload, size_t len, uint8_t *out, size_t cap) {
  return emit(c, now_us, OPL_CAN_TX, payload, len, out, cap);
}

static int cmp_u32(const void *a, const void *b) {
  const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

void opl_client_rtt(const opl_client_t *c, opl_rtt_stats_t *out) {
  uint32_t s[OPL_RTT_WINDOW];
  memset(out, 0, sizeof(*out));
  out->pings = c->pings;
  out->pongs = c->pongs;
  out->window = c->rtt_count;
  out->max_us = c->rtt_max;
  if (c->rtt_count == 0) return;
  memcpy(s, c->rtt, c->rtt_count * sizeof(s[0]));
  qsort(s, c->rtt_count, sizeof(s[0]), cmp_u32);
  out->median_us = s[(c->rtt_count - 1) / 2];
  out->p99_us = s[(c->rtt_count * 99 + 99) / 100 - 1];  // nearest rank
}

void opl_client_get_counters(const opl_client_t *c, opl_client_counters_t *out) {
  *out = c->n;
}
