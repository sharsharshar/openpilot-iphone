// opl_client against a simulated bridge, on a simulated clock.
#include "opl_client.h"
#include "test_util.h"

static uint8_t KEY[32];
static opl_client_t *C;
static uint64_t now;

typedef struct {
  opl_rx_t rx;
  uint32_t session, seq, hellos, heartbeats, pings, models;
  opl_heartbeat_t hb;
  uint64_t hb_t_us;
  bool engaged, ping_due;
  opl_pong_t ping;
  uint64_t last_hb_us;
} peer_t;
static peer_t P;

static size_t peer_send(uint8_t type, const uint8_t *p, size_t len, uint8_t *out) {
  return opl_encode(out, OPL_MAX_DATAGRAM, type, P.session, ++P.seq, now, p, len, KEY);
}

static void give(const uint8_t *b, size_t n, opl_event_t *ev) { opl_client_on_datagram(C, now, b, n, ev); }

// Returns the reply length, if any.
static size_t peer_on(const uint8_t *b, size_t n, uint8_t *reply) {
  if (b[2] != OPL_VERSION) return 0;  // the version 1 probe
  opl_msg_t m;
  CHECK(opl_decode(b, n, KEY, &m) == OPL_OK);
  uint8_t p[64];
  if (m.type == OPL_HELLO) {
    uint32_t nonce;
    CHECK(opl_unpack_hello(m.payload, m.len, &nonce));
    P.hellos++;
    P.session = 1000 + P.hellos;
    P.seq = 0;
    opl_rx_start(&P.rx, P.session, 0);
    opl_welcome_t w = {nonce, P.session, 0, 1, 1};
    opl_pack_welcome(p, sizeof(p), &w);
    return peer_send(OPL_WELCOME, p, OPL_WELCOME_LEN, reply);
  }
  CHECK(opl_rx_check(&P.rx, &m) == OPL_OK);
  if (m.type == OPL_HEARTBEAT) {
    opl_heartbeat_t hb;
    CHECK(opl_unpack_heartbeat(m.payload, m.len, &hb));
    P.engaged = hb.engaged;
    P.hb = hb;
    P.hb_t_us = m.t_us;
    P.heartbeats++;
    P.last_hb_us = now;
  } else if (m.type == OPL_MODEL_CMD) {
    P.models++;
  } else if (m.type == OPL_PING) {
    P.pings++;
    P.ping.ping_seq = m.seq;
    P.ping.ping_t_us = m.t_us;
    P.ping_due = true;
  }
  return 0;
}

static void reset(void) {
  memset(&P, 0, sizeof(P));
  opl_rx_init(&P.rx, OPL_FROM_PHONE);
  opl_client_config_t cfg = opl_client_default_config();
  now = 1000000;
  opl_client_init(C, &cfg, KEY);
  opl_client_start(C, now, 41);
}

// Run 1 ms steps. alive_every 0 means a hung pipeline. up false drops everything both ways. PONGs arrive 3 ms late.
static void run(uint32_t ms, uint32_t alive_every, bool up) {
  // the peer builds a PONG when it sends it, so that its sequence numbers stay in send order
  static opl_pong_t late[8];
  static uint64_t late_at[8];
  for (uint32_t i = 0; i < ms; i++) {
    now += 1000;
    if (alive_every && i % alive_every == 0) opl_client_alive(C, now, true);
    uint8_t out[OPL_MAX_DATAGRAM], reply[OPL_MAX_DATAGRAM];
    size_t n;
    opl_event_t ev;
    while ((n = opl_client_poll(C, now, out, sizeof(out))) > 0) {
      if (!up) continue;
      size_t r = peer_on(out, n, reply);
      if (r) give(reply, r, &ev);
      if (P.ping_due) {
        P.ping_due = false;
        for (int s = 0; s < 8; s++) {
          if (!late_at[s]) {
            late[s] = P.ping;
            late_at[s] = now + 3000;
            break;
          }
        }
      }
    }
    for (int s = 0; s < 8; s++) {
      if (late_at[s] && now >= late_at[s]) {
        if (up) {
          uint8_t p[OPL_PONG_LEN];
          opl_pack_pong(p, sizeof(p), &late[s]);
          const size_t r = peer_send(OPL_PONG, p, sizeof(p), reply);
          give(reply, r, &ev);
        }
        late_at[s] = 0;
      }
    }
    if (up && P.session && i % 100 == 0) {
      opl_health_t h;
      uint8_t p[OPL_HEALTH_LEN];
      memset(&h, 0, sizeof(h));
      h.silent = true;
      opl_pack_health(p, sizeof(p), &h);
      const size_t r = peer_send(OPL_HEALTH, p, sizeof(p), reply);
      give(reply, r, &ev);
    }
  }
}

static void handshake_and_heartbeat(void) {
  reset();
  run(100, 0, false);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTING);
  opl_client_counters_t k;
  opl_client_get_counters(C, &k);
  CHECK(k.tx == 1);
  run(1000, 0, false);
  opl_client_get_counters(C, &k);
  CHECK(k.tx >= 5 && k.tx <= 7);  // HELLO every 200 ms

  run(500, 0, true);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTED);
  CHECK(P.heartbeats == 0);  // connected, but nothing ever confirmed the pipeline
  run(2000, 50, true);
  CHECK(P.heartbeats >= 39 && P.heartbeats <= 41 && P.engaged);  // 20 Hz

  // the pipeline hangs: at most alive_max_age of further heartbeats, then none
  const uint64_t hang = now;
  run(2000, 0, true);
  CHECK(P.last_hb_us <= hang + 150000);
  const uint32_t held_at = P.heartbeats;
  run(1000, 0, true);
  CHECK(P.heartbeats == held_at);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTED);  // the link itself is fine

  const uint64_t resume = now;
  run(3, 50, true);
  CHECK(P.heartbeats == held_at + 1 && P.last_hb_us <= resume + 2000);  // immediately

  opl_rtt_stats_t st;
  opl_client_rtt(C, &st);
  CHECK(st.pongs > 40 && st.pings >= st.pongs && st.median_us == 3000 && st.p99_us == 3000 && st.max_us == 3000);
}

static void link_loss_and_replay(void) {
  reset();
  run(500, 50, true);
  const uint32_t first = P.session;
  uint8_t health[OPL_MAX_DATAGRAM], p[OPL_HEALTH_LEN];
  opl_health_t h;
  memset(&h, 0, sizeof(h));
  opl_pack_health(p, sizeof(p), &h);
  const size_t hn = peer_send(OPL_HEALTH, p, sizeof(p), health);
  opl_event_t ev;
  give(health, hn, &ev);
  CHECK(ev.kind == OPL_EV_HEALTH && ev.error == OPL_OK);
  give(health, hn, &ev);
  CHECK(ev.kind == OPL_EV_NONE && ev.error == OPL_ERR_REPLAY);

  run(1500, 50, false);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTING);
  give(health, hn, &ev);
  CHECK(ev.error == OPL_ERR_SESSION);
  uint8_t cmd_out[OPL_MAX_DATAGRAM];
  opl_model_cmd_t cmd = {1, 0, 0, 15, 0, 1, 10};
  CHECK(opl_client_model_cmd(C, now, &cmd, cmd_out, sizeof(cmd_out)) == 0);

  run(500, 50, true);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTED && P.session != first);
  give(health, hn, &ev);
  CHECK(ev.error == OPL_ERR_SESSION);  // previous session
  const size_t n = opl_client_model_cmd(C, now, &cmd, cmd_out, sizeof(cmd_out));
  CHECK(n != 0);
  uint8_t reply[OPL_MAX_DATAGRAM];
  peer_on(cmd_out, n, reply);
  CHECK(P.models == 1);

  // a reflected phone message is not accepted as a bridge message
  give(cmd_out, n, &ev);
  CHECK(ev.error == OPL_ERR_DIRECTION);
}

static void welcomes(void) {
  reset();
  uint8_t hello[OPL_MAX_DATAGRAM], w1[OPL_MAX_DATAGRAM], w2[OPL_MAX_DATAGRAM];
  opl_event_t ev;
  size_t n = opl_client_poll(C, now, hello, sizeof(hello));
  const size_t n1 = peer_on(hello, n, w1);
  now += 200000;
  n = opl_client_poll(C, now, hello, sizeof(hello));  // retry, the first WELCOME is slow
  const size_t n2 = peer_on(hello, n, w2);
  give(w1, n1, &ev);
  CHECK(ev.kind == OPL_EV_CONNECTED && ev.welcome.session == 1001 && ev.welcome.locked == 1);
  give(w2, n2, &ev);
  CHECK(ev.kind == OPL_EV_CONNECTED && ev.welcome.session == 1002);  // the bridge's newer session wins
  give(w1, n1, &ev);
  CHECK(ev.kind == OPL_EV_NONE && ev.error == OPL_ERR_REPLAY);
  give(w2, n2, &ev);
  CHECK(ev.kind == OPL_EV_NONE && ev.error == OPL_ERR_REPLAY);

  // a WELCOME recorded before a restart carries an old nonce
  opl_client_stop(C);
  give(w2, n2, &ev);
  CHECK(ev.kind == OPL_EV_NONE && opl_client_state(C) == OPL_CLIENT_STOPPED);
  CHECK(opl_client_poll(C, now, hello, sizeof(hello)) == 0);
  opl_client_start(C, now, 900000);
  give(w2, n2, &ev);
  CHECK(ev.error == OPL_ERR_SESSION && opl_client_state(C) == OPL_CLIENT_CONNECTING);
}

// The heartbeat names the newest bridge message and how long this side has had it.
static void echo(void) {
  reset();
  run(500, 50, true);
  CHECK(P.hb.echo_t_us + P.hb.echo_age_us == P.hb_t_us && P.hb.echo_age_us < 101000);  // the peer's clock is ours here

  // held back on the way: the age counts from the arrival, not from the send
  uint8_t health[OPL_MAX_DATAGRAM], p[OPL_HEALTH_LEN], out[OPL_MAX_DATAGRAM], reply[OPL_MAX_DATAGRAM];
  opl_health_t h;
  memset(&h, 0, sizeof(h));
  opl_pack_health(p, sizeof(p), &h);
  const uint64_t sent = now;
  const size_t hn = peer_send(OPL_HEALTH, p, sizeof(p), health);
  now += 40000;
  opl_event_t ev;
  give(health, hn, &ev);
  CHECK(ev.kind == OPL_EV_HEALTH);
  now += 7000;
  opl_client_alive(C, now, false);
  size_t n;
  const uint32_t before = P.heartbeats;
  while ((n = opl_client_poll(C, now, out, sizeof(out))) > 0) (void)peer_on(out, n, reply);
  CHECK(P.heartbeats == before + 1 && P.hb.echo_t_us == sent && P.hb.echo_age_us == 7000);

  // a dropped datagram is not echoed
  give(health, hn, &ev);
  CHECK(ev.error == OPL_ERR_REPLAY);
  now += 50000;
  opl_client_alive(C, now, false);
  while ((n = opl_client_poll(C, now, out, sizeof(out))) > 0) (void)peer_on(out, n, reply);
  CHECK(P.hb.echo_t_us == sent && P.hb.echo_age_us == 57000);
}

// Poll for ms and answer every HELLO of 'version' with that version's WELCOME, as an old bridge does.
static uint32_t old_bridge(uint32_t ms, uint8_t version, uint32_t *others) {
  uint32_t answered = 0;
  for (uint32_t i = 0; i < ms; i++) {
    now += 1000;
    uint8_t out[OPL_MAX_DATAGRAM], reply[OPL_MAX_DATAGRAM], type;
    uint32_t nonce;
    size_t n;
    while ((n = opl_client_poll(C, now, out, sizeof(out))) > 0) {
      if (out[2] != version || opl_peek_version(out, n, KEY, &type, &nonce) != version) {
        (*others)++;
        continue;
      }
      CHECK(type == OPL_HELLO);
      // the version 1 WELCOME: the nonce, a session and the rest, with a header session
      const opl_welcome_t w = {nonce, 77, 0, 3, 1};
      uint8_t p[OPL_WELCOME_LEN];
      opl_pack_welcome(p, sizeof(p), &w);
      const size_t r = opl_encode(reply, sizeof(reply), OPL_WELCOME, 77, 1, now, p, sizeof(p), KEY);
      reply[2] = version;
      uint8_t mac[32];
      opl_hmac_sha256(KEY, OPL_KEY_LEN, reply, r - OPL_TAG_LEN, mac);
      memcpy(reply + r - OPL_TAG_LEN, mac, OPL_TAG_LEN);
      opl_event_t ev;
      give(reply, r, &ev);
      CHECK(ev.kind == OPL_EV_VERSION && ev.error == OPL_ERR_VERSION);
      answered++;
    }
  }
  return answered;
}

static void other_version(void) {
  reset();
  uint32_t others = 0;
  CHECK(old_bridge(700, 1, &others) == 0 && opl_client_state(C) == OPL_CLIENT_CONNECTING && opl_client_peer_version(C) == 0);
  CHECK(old_bridge(400, 1, &others) == 1);  // the fifth HELLO is the version 1 probe
  CHECK(opl_client_state(C) == OPL_CLIENT_VERSION_MISMATCH && opl_client_peer_version(C) == 1);
  CHECK(old_bridge(10000, 1, &others) >= 9 && opl_client_state(C) == OPL_CLIENT_VERSION_MISMATCH);
  opl_model_cmd_t cmd = {1, 0, 0, 15, 0, 1, 10};
  uint8_t out[OPL_MAX_DATAGRAM];
  CHECK(opl_client_model_cmd(C, now, &cmd, out, sizeof(out)) == 0);

  // the bridge is updated: the state clears as soon as it answers in our version
  run(300, 50, true);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTED && opl_client_peer_version(C) == 0);

  // and with nothing answering, the state does not stay
  reset();
  others = 0;
  CHECK(old_bridge(1100, 1, &others) == 1);
  run(2000, 0, false);
  CHECK(opl_client_state(C) == OPL_CLIENT_VERSION_MISMATCH);
  run(1000, 0, false);
  CHECK(opl_client_state(C) == OPL_CLIENT_CONNECTING);

  // an answer with the wrong nonce, or one made with another key, says nothing
  uint8_t reply[64], type;
  uint32_t nonce;
  opl_event_t ev;
  size_t n = 0;
  while (!(n = opl_client_poll(C, now, out, sizeof(out)))) now += 1000;
  CHECK(opl_peek_version(out, n, KEY, &type, &nonce) || (nonce = 41, true));
  uint8_t other[OPL_KEY_LEN] = {0};
  for (int which = 0; which < 2; which++) {
    const size_t r = opl_encode_version_reply(reply, sizeof(reply), now, 12345, which ? other : KEY);
    reply[2] = 9;
    uint8_t mac[32];
    opl_hmac_sha256(which ? other : KEY, OPL_KEY_LEN, reply, r - OPL_TAG_LEN, mac);
    memcpy(reply + r - OPL_TAG_LEN, mac, OPL_TAG_LEN);
    give(reply, r, &ev);
    CHECK(ev.kind == OPL_EV_NONE && opl_client_state(C) == OPL_CLIENT_CONNECTING);
  }
}

static void rtt_window(void) {
  reset();
  run(100, 50, true);
  run(130000, 50, true);  // more pings than the window holds
  opl_rtt_stats_t st;
  opl_client_rtt(C, &st);
  CHECK(st.window == OPL_RTT_WINDOW && st.pongs > OPL_RTT_WINDOW && st.median_us == 3000);
}

int main(void) {
  for (int i = 0; i < 32; i++) KEY[i] = (uint8_t)(200 - i);
  C = malloc(opl_client_size());
  handshake_and_heartbeat();
  link_loss_and_replay();
  welcomes();
  rtt_window();
  echo();
  other_version();
  free(C);
  printf("test_client: %lu checks passed\n", checks);
  return 0;
}
