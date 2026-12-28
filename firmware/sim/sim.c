// Virtual ESP32: node + gate (car modes allowed) behind a UDP socket, with a simulated car on in-process CAN buses.
// Times are CLOCK_MONOTONIC microseconds, the same clock the test scripts read. See README.md.
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include <arpa/inet.h>
#include <getopt.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "car.h"
#include "node.h"

#define NET_SLOTS 2048
#define CAN_SLOTS 512
#define DIR_IN 0   // phone -> bridge
#define DIR_OUT 1  // bridge -> phone

typedef struct {
  bool used;
  uint8_t dir;
  uint64_t due_us, order;
  struct sockaddr_in addr;  // IN: sender. OUT: destination
  size_t len;
  uint8_t data[OPL_MAX_DATAGRAM + 1];
} packet_t;

typedef struct {
  gate_frame_t q[CAN_SLOTS];
  uint32_t head, tail, dropped;
} can_queue_t;

static struct {
  // options
  double loss, dup, reorder;
  uint64_t delay_us, jitter_us, reorder_us;
  // network
  int fd;
  struct sockaddr_in peer;
  bool have_peer;
  packet_t net[NET_SLOTS];
  uint64_t order, last_due[2], freeze_until, stall_until, cut_until;
  uint32_t net_in, net_out, net_lost, net_full;
  uint64_t rng;
  // board
  bool relay, silent, relay_stuck, from_car, cannot_intercept, send_fails;
  bool dead[3];           // bus 0 or 2: nothing is received there any more
  uint64_t down_until, hang_until;
  can_queue_t tx;  // what the bridge put on its CAN controllers
  uint32_t tx_phone, tx_fwd;
  uint64_t last_tx_phone_us, last_tx_fwd_us;
  uint32_t model_cmds;
  uint32_t heartbeats_seen;
  uint64_t last_heartbeat_us, heartbeat_gap_max_us;
  // car
  car_t car;
} sim;

static node_t *node;
static uint8_t key[OPL_KEY_LEN];

static uint64_t mono_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}

static void event(const char *fmt, ...) {
  va_list a;
  va_start(a, fmt);
  printf("ev %llu ", (unsigned long long)mono_us());
  vprintf(fmt, a);
  putchar('\n');
  va_end(a);
}

// Impairment randomness only (splitmix64), so that a --seed repeats the same pattern of losses.
static double chance(void) {
  uint64_t z = (sim.rng += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return (double)((z ^ (z >> 31)) >> 11) / 9007199254740992.0;
}

// ---- network with impairments ----
static void net_queue(uint8_t dir, const uint8_t *buf, size_t len, const struct sockaddr_in *addr) {
  const uint64_t now = mono_us();
  if (now < sim.cut_until || (dir == DIR_IN && now < sim.freeze_until) || chance() < sim.loss) {
    sim.net_lost++;
    return;
  }
  const int copies = chance() < sim.dup ? 2 : 1;
  for (int c = 0; c < copies; c++) {
    uint64_t due = now + sim.delay_us + (uint64_t)(chance() * (double)sim.jitter_us);
    if (chance() < sim.reorder) {
      due += sim.reorder_us;  // held back, so that later ones overtake it
    } else {
      if (due < sim.last_due[dir]) due = sim.last_due[dir];  // jitter alone keeps the order, as a queue does
      sim.last_due[dir] = due;
    }
    if (dir == DIR_IN && due < sim.stall_until) due = sim.stall_until;
    int i = 0;
    while (i < NET_SLOTS && sim.net[i].used) i++;
    if (i == NET_SLOTS) {
      sim.net_full++;
      return;
    }
    packet_t *p = &sim.net[i];
    p->used = true;
    p->dir = dir;
    p->due_us = due;
    p->order = sim.order++;
    p->addr = *addr;
    p->len = len;
    memcpy(p->data, buf, len);
  }
}

static void check_state(void);

static void net_deliver(void) {
  for (int n = 0; n < 64; n++) {
    const uint64_t now = mono_us();
    packet_t *best = NULL;
    for (int i = 0; i < NET_SLOTS; i++) {
      packet_t *p = &sim.net[i];
      if (p->used && p->due_us <= now && (!best || p->due_us < best->due_us || (p->due_us == best->due_us && p->order < best->order))) {
        best = p;
      }
    }
    if (!best) return;
    if (best->dir == DIR_OUT) {
      (void)sendto(sim.fd, best->data, best->len, 0, (const struct sockaddr *)&best->addr, sizeof(best->addr));
      sim.net_out++;
    } else {
      sim.net_in++;
      if (now >= sim.down_until && now >= sim.hang_until) {
        sim.from_car = false;
        if (node_on_datagram(node, best->data, best->len)) {
          if (!sim.have_peer || best->addr.sin_port != sim.peer.sin_port || best->addr.sin_addr.s_addr != sim.peer.sin_addr.s_addr) {
            event("peer %u", ntohs(best->addr.sin_port));
          }
          sim.peer = best->addr;
          sim.have_peer = true;
        } else {
          uint8_t reply[64];
          const size_t len = node_version_reply(node, best->data, best->len, reply, sizeof(reply));
          if (len) net_queue(DIR_OUT, reply, len, &best->addr);
        }
        check_state();
      }
    }
    best->used = false;
  }
}

// ---- HAL ----
static uint32_t h_now(void *ctx) { (void)ctx; return (uint32_t)mono_us(); }
static uint64_t h_now64(void *ctx) { (void)ctx; return mono_us(); }

static uint32_t h_random(void *ctx) {
  (void)ctx;
  uint32_t v = 0;
  FILE *f = fopen("/dev/urandom", "rb");
  if (!f || fread(&v, sizeof(v), 1, f) != 1) {
    fprintf(stderr, "cannot read /dev/urandom\n");
    exit(1);
  }
  fclose(f);
  return v;
}

static bool h_can_send(void *ctx, const gate_frame_t *f) {
  (void)ctx;
  if (sim.silent || sim.send_fails) return false;
  if (sim.tx.head - sim.tx.tail >= CAN_SLOTS) {
    sim.tx.dropped++;
    return false;
  }
  sim.tx.q[sim.tx.head++ % CAN_SLOTS] = *f;
  if (sim.from_car) {
    sim.tx_fwd++;
    sim.last_tx_fwd_us = mono_us();
  } else {
    sim.tx_phone++;
    sim.last_tx_phone_us = mono_us();
  }
  return true;
}

static void set_relay_line(bool intercept) {
  if (intercept != sim.relay) {
    sim.relay = intercept;
    event("relay %d", intercept);
  }
}

static void h_set_relay(void *ctx, bool intercept) {
  (void)ctx;
  if (!sim.relay_stuck) set_relay_line(intercept);
}

static void h_set_silent(void *ctx, bool silent) {
  (void)ctx;
  sim.silent = silent;
  if (silent) sim.tx.tail = sim.tx.head;  // listen-only also drops what was queued
}

static void h_send_datagram(void *ctx, const uint8_t *buf, size_t len) {
  (void)ctx;
  if (sim.have_peer) net_queue(DIR_OUT, buf, len, &sim.peer);
}

static void h_model_cmd(void *ctx, const opl_model_cmd_t *cmd) {
  (void)ctx;
  (void)cmd;
  sim.model_cmds++;
}

static bool h_can_intercept(void *ctx) {
  (void)ctx;
  return !sim.cannot_intercept;
}

static const node_hal_t HAL = {.gate = {h_now, h_can_send, h_set_relay, h_set_silent, h_can_intercept},
                               .now64_us = h_now64,
                               .random32 = h_random,
                               .send_datagram = h_send_datagram,
                               .on_model_cmd = h_model_cmd};

// ---- state events ----
static struct {
  gate_status_t s;
  uint32_t session, takeovers;
  bool valid;
} shown;

static void check_state(void) {
  if (mono_us() < sim.down_until) return;
  gate_status_t s;
  node_info_t i;
  gate_get_status(&s);
  node_get_info(node, &i);
  if (i.heartbeats != sim.heartbeats_seen) {
    const uint64_t now = mono_us();
    if (sim.last_heartbeat_us && now - sim.last_heartbeat_us > sim.heartbeat_gap_max_us) {
      sim.heartbeat_gap_max_us = now - sim.last_heartbeat_us;
    }
    sim.last_heartbeat_us = now;
    sim.heartbeats_seen = i.heartbeats;
  }
#define CHANGED(field, name) \
  if (!shown.valid || s.field != shown.s.field) event(name " %u", (unsigned)s.field)
  CHANGED(controls_allowed, "controls");
  CHANGED(mode, "mode");
  CHANGED(faults, "faults");
  CHANGED(estop, "estop");
  CHANGED(link_stale, "stale");
  CHANGED(heartbeat_lost, "heartbeat_lost");
  CHANGED(release_reason, "reason");
#undef CHANGED
  if (i.session != shown.session || i.takeovers != shown.takeovers) event("session %08x takeovers %u", i.session, i.takeovers);
  shown.s = s;
  shown.session = i.session;
  shown.takeovers = i.takeovers;
  shown.valid = true;
}

// ---- virtual CAN ----
static void to_bridge(gate_frame_t f, uint8_t bus) {
  if (sim.dead[bus]) return;
  f.bus = bus;
  sim.from_car = true;
  node_on_can_rx(node, &f);
  sim.from_car = false;
}

// A frame put on the wire by the car or its camera. With the relay released both are on one pair of wires.
static void from_wire(void *ctx, const gate_frame_t *f, bool from_camera) {
  (void)ctx;
  const uint64_t now = mono_us();
  if (from_camera && !sim.relay) car_on_frame(&sim.car, now, f);
  if (now < sim.down_until || now < sim.hang_until) return;  // nobody is reading the controllers
  if (!sim.relay) {
    to_bridge(*f, 0);
    to_bridge(*f, 2);
  } else {
    to_bridge(*f, from_camera ? 2 : 0);
  }
  check_state();
}

static void drain_tx(void) {
  // only what is queued now: with joined wires every frame sent comes back and is forwarded again
  for (uint32_t n = sim.tx.head - sim.tx.tail; n != 0 && sim.tx.tail != sim.tx.head; n--) {
    const gate_frame_t f = sim.tx.q[sim.tx.tail++ % CAN_SLOTS];
    // bus 0 reaches the car. With the relay released the two sides are joined.
    if (f.bus == 0 || (f.bus == 2 && !sim.relay)) car_on_frame(&sim.car, mono_us(), &f);
    // and the other controller on the same pair of wires hears it (a controller does not hear itself)
    if (!sim.relay && (f.bus == 0 || f.bus == 2) && mono_us() >= sim.down_until && mono_us() >= sim.hang_until) {
      to_bridge(f, (uint8_t)(2 - f.bus));
      check_state();
    }
  }
}

// ---- board reset ----
static void boot(void) {
  node_init(node, &HAL, NULL, key, 3);
  shown.valid = false;
}

static uint32_t link_release_us;

static void reset_board(uint64_t down_ms) {
  event("reboot %llu", (unsigned long long)down_ms);
  sim.down_until = mono_us() + down_ms * 1000u + 1u;
  sim.silent = true;
  sim.tx.tail = sim.tx.head;
  set_relay_line(false);  // an unpowered relay is the stock wiring; the hardware has to guarantee this
  sim.have_peer = false;
  event("controls 0");
}

// ---- commands on stdin ----
static void print_stats(void) {
  gate_status_t s;
  node_info_t i;
  memset(&s, 0, sizeof(s));
  if (mono_us() >= sim.down_until) gate_get_status(&s);
  node_get_info(node, &i);
  printf("stats %llu", (unsigned long long)mono_us());
#define P(name, value) printf(" %s=%llu", name, (unsigned long long)(value))
  P("relay", sim.relay);
  P("controls", s.controls_allowed);
  P("mode", s.mode);
  P("faults", s.faults);
  P("estop", s.estop);
  P("heartbeat_lost", s.heartbeat_lost);
  P("release_reason", s.release_reason);
  P("fwd_failed", s.fwd_failed);
  P("rx_checks_invalid", s.rx_checks_invalid);
  P("gate_tx_sent", s.tx_sent);
  P("gate_tx_blocked", s.tx_blocked);
  P("gate_rx_invalid", s.rx_invalid);
  P("tx_phone", sim.tx_phone);
  P("tx_fwd", sim.tx_fwd);
  P("last_tx_phone_us", sim.last_tx_phone_us);
  P("last_tx_fwd_us", sim.last_tx_fwd_us);
  P("session", i.session);
  P("rx_accepted", i.rx_accepted);
  P("rx_bad", i.rx_bad);
  P("rx_bad_session", i.rx_bad_session);
  P("rx_replay", i.rx_replay);
  P("stale_dropped", i.stale);
  P("rate_dropped", i.rate_dropped);
  P("takeovers", i.takeovers);
  P("heartbeats", i.heartbeats);
  P("model_cmds", i.model_cmds);
  P("link_releases", i.link_releases);
  P("heartbeat_gap_max_us", sim.heartbeat_gap_max_us);
  P("net_in", sim.net_in);
  P("net_lost", sim.net_lost);
  P("car_steer_rx", sim.car.steer_rx);
  P("car_steer_active_rx", sim.car.steer_active_rx);
  P("car_acc_rx", sim.car.acc_rx);
  P("car_steer_gap_max_us", sim.car.steer_gap_max_us);
  P("car_cruise", sim.car.cruise_engaged);
#undef P
  printf(" car_v=%.3f car_yaw=%.5f car_accel=%.3f\n", sim.car.v, sim.car.yaw_rate, sim.car.accel);
}

static void command(char *line) {
  char *name = strtok(line, " \t\r\n");
  const char *arg = strtok(NULL, " \t\r\n");
  const double v = arg ? atof(arg) : 0;
  const uint64_t now = mono_us();
  if (!name) return;
  if (!strcmp(name, "cruise")) car_set_cruise(&sim.car, v != 0);
  else if (!strcmp(name, "brake")) car_set_brake(&sim.car, v != 0);
  else if (!strcmp(name, "gas")) sim.car.gas = v != 0;
  else if (!strcmp(name, "speed")) sim.car.v = v;
  else if (!strcmp(name, "estop")) gate_set_estop(v != 0);
  else if (!strcmp(name, "ignition")) gate_set_ignition_line(v != 0);
  else if (!strcmp(name, "loss")) sim.loss = v;
  else if (!strcmp(name, "freeze")) sim.freeze_until = now + (uint64_t)(v * 1000);
  else if (!strcmp(name, "stall")) sim.stall_until = now + (uint64_t)(v * 1000);
  else if (!strcmp(name, "cut")) sim.cut_until = now + (uint64_t)(v * 1000);
  else if (!strcmp(name, "hang")) sim.hang_until = now + (uint64_t)(v * 1000);
  else if (!strcmp(name, "reboot")) reset_board((uint64_t)v);
  else if (!strcmp(name, "cannot")) sim.cannot_intercept = v != 0;
  else if (!strcmp(name, "sendfail")) sim.send_fails = v != 0;
  else if (!strcmp(name, "dead0")) sim.dead[0] = v != 0;
  else if (!strcmp(name, "dead2")) sim.dead[2] = v != 0;
  else if (!strcmp(name, "relaystuck")) {
    sim.relay_stuck = v != 0;
    if (sim.relay_stuck) set_relay_line(false);
  } else if (!strcmp(name, "mark")) {
    car_mark(&sim.car, now);
    sim.heartbeat_gap_max_us = 0;
  }
  else if (!strcmp(name, "stats")) print_stats();
  else if (!strcmp(name, "quit")) exit(0);
  else fprintf(stderr, "unknown command: %s\n", name);
  event("did %s", name);
  if (mono_us() >= sim.down_until) check_state();
}

static void usage(void) {
  fprintf(stderr,
          "usage: sim -k KEYFILE [-p PORT] [--loss P] [--delay MS] [--jitter MS] [--dup P] [--reorder P] [--reorder-ms MS]\n"
          "           [--freeze-at S --freeze-for S] [--link-release-ms MS] [--ignition 0|1] [--speed M/S] [--seed N]\n"
          "           [--seconds S]\n");
  exit(2);
}

int main(int argc, char **argv) {
  static const struct option opts[] = {
    {"loss", 1, 0, 'L'}, {"delay", 1, 0, 'D'}, {"jitter", 1, 0, 'J'}, {"dup", 1, 0, 'U'}, {"reorder", 1, 0, 'R'},
    {"reorder-ms", 1, 0, 'M'}, {"freeze-at", 1, 0, 'A'}, {"freeze-for", 1, 0, 'F'}, {"link-release-ms", 1, 0, 'Q'},
    {"ignition", 1, 0, 'I'}, {"speed", 1, 0, 'V'}, {"seed", 1, 0, 'S'}, {"seconds", 1, 0, 'T'}, {0, 0, 0, 0}};
  const char *key_path = NULL;
  int port = OPL_UDP_PORT, ignition = 1, o;
  double freeze_at = -1, freeze_for = 0, speed = 20, seconds = 0;
  sim.reorder_us = 30000;
  sim.rng = 1;
  while ((o = getopt_long(argc, argv, "k:p:", opts, NULL)) != -1) {
    switch (o) {
      case 'k': key_path = optarg; break;
      case 'p': port = atoi(optarg); break;
      case 'L': sim.loss = atof(optarg); break;
      case 'D': sim.delay_us = (uint64_t)(atof(optarg) * 1000); break;
      case 'J': sim.jitter_us = (uint64_t)(atof(optarg) * 1000); break;
      case 'U': sim.dup = atof(optarg); break;
      case 'R': sim.reorder = atof(optarg); break;
      case 'M': sim.reorder_us = (uint64_t)(atof(optarg) * 1000); break;
      case 'A': freeze_at = atof(optarg); break;
      case 'F': freeze_for = atof(optarg); break;
      case 'Q': link_release_us = (uint32_t)(atof(optarg) * 1000); break;
      case 'I': ignition = atoi(optarg); break;
      case 'V': speed = atof(optarg); break;
      case 'S': sim.rng = strtoull(optarg, NULL, 0); break;
      case 'T': seconds = atof(optarg); break;
      default: usage();
    }
  }
  uint8_t file[128];
  FILE *f = key_path ? fopen(key_path, "rb") : NULL;
  const size_t n = f ? fread(file, 1, sizeof(file), f) : 0;
  if (f) fclose(f);
  if (!f || !opl_key_parse(file, n, key)) {
    fprintf(stderr, "a key file is required: -k FILE (32 raw bytes or 64 hex digits)\n");
    usage();
  }
  setvbuf(stdout, NULL, _IOLBF, 0);

  sim.fd = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in me;
  memset(&me, 0, sizeof(me));
  me.sin_family = AF_INET;
  me.sin_port = htons((uint16_t)port);
  me.sin_addr.s_addr = htonl(INADDR_ANY);
  if (sim.fd < 0 || bind(sim.fd, (struct sockaddr *)&me, sizeof(me)) != 0) {
    perror("bind");
    return 1;
  }
  node = calloc(1, node_size());
  if (!node) return 1;

  const uint64_t start = mono_us();
  car_init(&sim.car, start);
  sim.car.v = speed;
  boot();
  node_set_link_release_us(node, link_release_us);
  gate_set_ignition_line(ignition != 0);
  event("ready %d", port);
  check_state();

  bool stdin_open = true;
  char line[256];
  size_t fill = 0;
  for (;;) {
    struct pollfd pf[2] = {{sim.fd, POLLIN, 0}, {stdin_open ? 0 : -1, POLLIN, 0}};
    (void)poll(pf, 2, 1);
    const uint64_t now = mono_us();
    if (seconds > 0 && now - start >= (uint64_t)(seconds * 1e6)) break;
    if (freeze_at >= 0 && now - start >= (uint64_t)(freeze_at * 1e6)) {
      sim.freeze_until = now + (uint64_t)(freeze_for * 1e6);
      freeze_at = -1;
      event("freeze");
    }
    if (pf[1].revents) {
      const ssize_t r = read(0, line + fill, sizeof(line) - 1 - fill);
      if (r <= 0) {
        stdin_open = false;
      } else {
        fill += (size_t)r;
        char *nl;
        while ((nl = memchr(line, '\n', fill)) != NULL) {
          *nl = '\0';
          const size_t used = (size_t)(nl - line) + 1;
          command(line);
          memmove(line, line + used, fill - used);
          fill -= used;
        }
        if (fill == sizeof(line) - 1) fill = 0;
      }
    }
    // A bounded number of datagrams per pass, so that a flood cannot keep node_poll from running.
    for (int i = 0; i < 32; i++) {
      uint8_t in[OPL_MAX_DATAGRAM + 1];
      struct sockaddr_in from;
      socklen_t from_len = sizeof(from);
      const ssize_t r = recvfrom(sim.fd, in, sizeof(in), MSG_DONTWAIT, (struct sockaddr *)&from, &from_len);
      if (r < 0) break;
      net_queue(DIR_IN, in, (size_t)r, &from);
    }
    if (sim.down_until != 0 && mono_us() >= sim.down_until) {
      sim.down_until = 0;
      boot();
      node_set_link_release_us(node, link_release_us);
      gate_set_ignition_line(ignition != 0);
      event("booted");
    }
    net_deliver();
    car_step(&sim.car, mono_us(), from_wire, NULL);
    drain_tx();
    if (sim.down_until == 0 && mono_us() >= sim.hang_until) {
      node_poll(node);
      check_state();
    }
    drain_tx();
    net_deliver();
  }
  print_stats();
  return 0;
}
