// Bench client: talks to a bridge over UDP and prints round-trip statistics. It never selects a safety mode, never sends CAN,
// and its heartbeats (-a) always say not engaged.
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include "opl_client.h"
#include "udp_util.h"

static void usage(void) {
  fprintf(stderr,
          "usage: opl_bench -k KEYFILE [options] HOST\n"
          "  -p PORT     bridge UDP port (default %d)\n"
          "  -t SECONDS  run time (default 10)\n"
          "  -i MS       ping period (default 100)\n"
          "  -a          act as a live pipeline: heartbeats and a 20 Hz MODEL_CMD with valid=0\n"
          "  -s SECONDS  with -a, hang the pretend pipeline after this long (heartbeats must stop)\n"
          "  -I IFNAME   send through this interface only (e.g. en0 for Wi-Fi)\n",
          OPL_UDP_PORT);
  exit(2);
}

static void bind_interface(int fd, int family, const char *name) {
#if defined(__APPLE__)
  const unsigned index = if_nametoindex(name);
  const int level = family == AF_INET6 ? IPPROTO_IPV6 : IPPROTO_IP;
  const int opt = family == AF_INET6 ? IPV6_BOUND_IF : IP_BOUND_IF;
  if (index == 0 || setsockopt(fd, level, opt, &index, sizeof(index)) != 0) { perror(name); exit(1); }
#else
  (void)family;
  if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, name, (socklen_t)strlen(name)) != 0) { perror(name); exit(1); }
#endif
}

static void print_stats(const opl_client_t *c) {
  opl_rtt_stats_t r;
  opl_client_counters_t k;
  opl_client_rtt(c, &r);
  opl_client_get_counters(c, &k);
  printf("rtt median %.3f ms  p99 %.3f ms  max %.3f ms | pings %u pongs %u | tx %u rx %u dropped %u heartbeats %u held %u sessions %u\n",
         r.median_us / 1000.0, r.p99_us / 1000.0, r.max_us / 1000.0, r.pings, r.pongs, k.tx, k.rx_accepted, k.rx_dropped,
         k.heartbeats_sent, k.heartbeats_held, k.sessions);
}

int main(int argc, char **argv) {
  const char *key_path = NULL, *port = NULL, *ifname = NULL;
  double seconds = 10, stall = 0;
  int ping_ms = 100, alive = 0, o;
  while ((o = getopt(argc, argv, "k:p:t:i:as:I:")) != -1) {
    switch (o) {
      case 'k': key_path = optarg; break;
      case 'p': port = optarg; break;
      case 't': seconds = atof(optarg); break;
      case 'i': ping_ms = atoi(optarg); break;
      case 'a': alive = 1; break;
      case 's': stall = atof(optarg); break;
      case 'I': ifname = optarg; break;
      default: usage();
    }
  }
  if (optind + 1 != argc || ping_ms < 1) usage();
  uint8_t key[OPL_KEY_LEN];
  load_key(key_path, key);

  char default_port[8];
  snprintf(default_port, sizeof(default_port), "%d", OPL_UDP_PORT);
  struct addrinfo hints, *ai = NULL;
  memset(&hints, 0, sizeof(hints));
  hints.ai_socktype = SOCK_DGRAM;
  const int err = getaddrinfo(argv[optind], port ? port : default_port, &hints, &ai);
  if (err) { fprintf(stderr, "%s: %s\n", argv[optind], gai_strerror(err)); return 1; }
  const int fd = socket(ai->ai_family, SOCK_DGRAM, 0);
  if (fd < 0) { perror("socket"); return 1; }
  if (ifname) bind_interface(fd, ai->ai_family, ifname);
  if (connect(fd, ai->ai_addr, ai->ai_addrlen) != 0) { perror("connect"); return 1; }
  freeaddrinfo(ai);

  opl_client_config_t cfg = opl_client_default_config();
  cfg.ping_period_us = (uint32_t)ping_ms * 1000u;
  opl_client_t *c = malloc(opl_client_size());
  if (!c) return 1;
  opl_client_init(c, &cfg, key);
  const uint64_t start = mono_us();
  opl_client_start(c, start, random_u32());

  uint64_t next_model = start, next_print = start + 1000000;
  uint32_t frame = 0;
  int last_state = -1;
  for (;;) {
    uint64_t now = mono_us();
    if (now - start >= (uint64_t)(seconds * 1e6)) break;
    uint8_t buf[OPL_MAX_DATAGRAM + 1];
    size_t n;
    if (alive && now >= next_model && (stall <= 0 || now - start < (uint64_t)(stall * 1e6))) {
      next_model = now + 50000;
      opl_client_alive(c, now, false);
      opl_model_cmd_t cmd;
      memset(&cmd, 0, sizeof(cmd));
      cmd.frame_id = ++frame;
      n = opl_client_model_cmd(c, now, &cmd, buf, sizeof(buf));
      if (n) (void)send(fd, buf, n, 0);
    }
    while ((n = opl_client_poll(c, now, buf, sizeof(buf))) > 0) (void)send(fd, buf, n, 0);  // a lost send is a lost datagram
    if ((int)opl_client_state(c) != last_state) {
      last_state = (int)opl_client_state(c);
      printf("%7.3f %s\n", (now - start) / 1e6, last_state == OPL_CLIENT_CONNECTED ? "connected"
             : last_state == OPL_CLIENT_VERSION_MISMATCH ? "bridge firmware and app do not match" : "connecting");
    }
    if (now >= next_print) {
      next_print += 1000000;
      print_stats(c);
    }
    struct pollfd p = {fd, POLLIN, 0};
    if (poll(&p, 1, 2) > 0) {
      const ssize_t r = recv(fd, buf, sizeof(buf), 0);
      if (r < 0) {
        usleep(2000);  // typically ICMP port unreachable: nothing listens yet
        continue;
      }
      opl_event_t ev;
      opl_client_on_datagram(c, mono_us(), buf, (size_t)r, &ev);
      if (ev.kind == OPL_EV_CONNECTED) {
        printf("session %08x, %u CAN bus(es), %s\n", ev.welcome.session, ev.welcome.can_bus_count,
               ev.welcome.locked ? "car modes locked" : "CAR MODES UNLOCKED");
      }
    }
  }
  fputs("final: ", stdout);
  print_stats(c);
  const int ok = opl_client_state(c) == OPL_CLIENT_CONNECTED;
  close(fd);
  free(c);
  return ok ? 0 : 1;
}
