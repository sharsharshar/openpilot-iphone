// Stand-in for a bridge: the codec and session rules only, no safety gate and no CAN. For testing the phone side on a desk.
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include "udp_util.h"

int main(int argc, char **argv) {
  const char *key_path = NULL;
  int port = OPL_UDP_PORT, o;
  double seconds = 0;
  int old = 0;
  while ((o = getopt(argc, argv, "k:p:t:o")) != -1) {
    if (o == 'k') key_path = optarg;
    else if (o == 'p') port = atoi(optarg);
    else if (o == 't') seconds = atof(optarg);
    else if (o == 'o') old = 1;  // a version 1 bridge: it answers a version 1 HELLO and nothing else
    else { fprintf(stderr, "usage: opl_fakebridge -k KEYFILE [-p PORT] [-t SECONDS] [-o]\n"); return 2; }
  }
  uint8_t key[OPL_KEY_LEN];
  load_key(key_path, key);
  setvbuf(stdout, NULL, _IOLBF, 0);
  const int fd = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in me;
  memset(&me, 0, sizeof(me));
  me.sin_family = AF_INET;
  me.sin_port = htons((uint16_t)port);
  me.sin_addr.s_addr = htonl(INADDR_ANY);
  if (fd < 0 || bind(fd, (struct sockaddr *)&me, sizeof(me)) != 0) { perror("bind"); return 1; }

  opl_rx_t rx;
  opl_rx_init(&rx, OPL_FROM_PHONE);
  struct sockaddr_storage peer;
  socklen_t peer_len = 0;
  uint32_t seq = 0, heartbeats = 0, models = 0, bad = 0;
  const uint64_t start = mono_us();
  uint64_t next_health = start, next_print = start + 1000000, last_hb = 0, max_gap = 0;
  int alive = 0;

  for (;;) {
    const uint64_t now = mono_us();
    if (seconds > 0 && now - start >= (uint64_t)(seconds * 1e6)) break;
    uint8_t in[OPL_MAX_DATAGRAM + 1], out[OPL_MAX_DATAGRAM], p[OPL_HEALTH_LEN];
    struct pollfd pf = {fd, POLLIN, 0};
    if (poll(&pf, 1, 5) > 0) {
      struct sockaddr_storage from;
      socklen_t from_len = sizeof(from);
      const ssize_t r = recvfrom(fd, in, sizeof(in), 0, (struct sockaddr *)&from, &from_len);
      opl_msg_t m;
      uint8_t type;
      uint32_t nonce;
      if (old) {
        if (r >= 0 && opl_peek_version(in, (size_t)r, key, &type, &nonce) == 1 && type == OPL_HELLO) {
          opl_welcome_t w = {.phone_nonce = nonce, .session = 1, .locked = 1};
          opl_pack_welcome(p, sizeof(p), &w);
          const size_t n = opl_encode(out, sizeof(out), OPL_WELCOME, w.session, 1, mono_us(), p, OPL_WELCOME_LEN, key);
          uint8_t mac[32];
          out[2] = 1;
          opl_hmac_sha256(key, OPL_KEY_LEN, out, n - OPL_TAG_LEN, mac);
          memcpy(out + n - OPL_TAG_LEN, mac, OPL_TAG_LEN);
          (void)sendto(fd, out, n, 0, (struct sockaddr *)&from, from_len);
          printf("answered a version 1 HELLO\n");
        }
      } else if (r >= 0 && opl_decode(in, (size_t)r, key, &m) == OPL_OK) {
        const uint64_t t = mono_us();
        if (m.type == OPL_HELLO) {
          opl_welcome_t w;
          memset(&w, 0, sizeof(w));
          opl_unpack_hello(m.payload, m.len, &w.phone_nonce);
          do w.session = random_u32(); while (w.session == 0);
          w.locked = 1;
          opl_rx_start(&rx, w.session, 0);
          seq = 0;
          last_hb = 0;
          alive = 0;
          peer = from;
          peer_len = from_len;
          opl_pack_welcome(p, sizeof(p), &w);
          const size_t n = opl_encode(out, sizeof(out), OPL_WELCOME, rx.session, ++seq, t, p, OPL_WELCOME_LEN, key);
          (void)sendto(fd, out, n, 0, (struct sockaddr *)&peer, peer_len);
          printf("%7.3f new session %08x\n", (t - start) / 1e6, rx.session);
        } else if (opl_rx_check(&rx, &m) == OPL_OK) {
          peer = from;
          peer_len = from_len;
          if (m.type == OPL_PING) {
            const opl_pong_t po = {m.seq, m.t_us};
            opl_pack_pong(p, sizeof(p), &po);
            const size_t n = opl_encode(out, sizeof(out), OPL_PONG, rx.session, ++seq, t, p, OPL_PONG_LEN, key);
            (void)sendto(fd, out, n, 0, (struct sockaddr *)&peer, peer_len);
          } else if (m.type == OPL_HEARTBEAT) {
            if (last_hb && t - last_hb > max_gap) max_gap = t - last_hb;
            if (!alive) printf("%7.3f heartbeats started\n", (t - start) / 1e6);
            alive = 1;
            last_hb = t;
            heartbeats++;
          } else if (m.type == OPL_MODEL_CMD) {
            models++;
          }
        } else {
          bad++;
        }
      } else if (r >= 0) {
        bad++;
      }
    }
    const uint64_t t = mono_us();
    if (alive && t - last_hb > 300000) {  // the gate's GATE_LINK_STALE_US
      printf("%7.3f heartbeats stopped (last at %.3f)\n", (t - start) / 1e6, (last_hb - start) / 1e6);
      alive = 0;
      last_hb = 0;
    }
    if (rx.session && t >= next_health) {
      next_health = t + 100000;
      opl_health_t h;
      memset(&h, 0, sizeof(h));
      h.silent = h.locked = true;
      h.uptime_s = (uint32_t)((t - start) / 1000000);
      h.link_heartbeats = heartbeats;
      h.link_model_cmds = models;
      h.link_rx_bad = bad;
      opl_pack_health(p, sizeof(p), &h);
      const size_t n = opl_encode(out, sizeof(out), OPL_HEALTH, rx.session, ++seq, t, p, OPL_HEALTH_LEN, key);
      (void)sendto(fd, out, n, 0, (struct sockaddr *)&peer, peer_len);
    }
    if (t >= next_print) {
      next_print += 1000000;
      printf("%7.3f heartbeats %u model_cmds %u dropped %u max heartbeat gap %.1f ms\n",
             (t - start) / 1e6, heartbeats, models, bad, max_gap / 1000.0);
    }
  }
  close(fd);
  return 0;
}
