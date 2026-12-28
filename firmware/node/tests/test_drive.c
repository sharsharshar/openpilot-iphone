// Long drives with the phone's real link code (opl_client.c) against node.c and gate.c, the phone on a clock of its own and
// a network with delay, stalls and queues. Checks that controls are kept while the network allows it, and that they never
// outlive the newest heartbeat that reached the bridge by more than 300 ms from when the phone sent it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "car.h"
#include "node.h"
#include "opl_client.h"

#define FORD 6
#define MS 1000ULL
#define STEP (5 * MS)
#define S (1000 * MS)

typedef struct {
  const char *name;
  int ppm;                     // the phone's clock against the bridge's, positive: the phone's runs fast
  uint32_t seconds;
  uint32_t stall_ms;           // every 20 s nothing gets through, either way, for this long, then all of it does
  uint32_t step_up_ms, step_down_ms, step_at_s;    // the delay grows by this from step_at_s on
  uint32_t creep_up_us_per_s, creep_down_us_per_s; // or grows steadily
  uint32_t build_ms;           // a queue towards the bridge that builds up over the last 500 ms before the phone dies
  uint32_t die_s;              // the phone stops here
  uint32_t hold_at_s, hold_ms; // once: everything held this long
  uint32_t deaf_at_s, deaf_ms; // once: nothing from the bridge reaches the phone
  uint32_t stall_down_ms;      // every 20 s the bridge's messages alone are held this long
  uint32_t down_gap_us;        // and the phone gets them at least this far apart
  uint32_t loss_permille;      // each way, at random
  uint32_t jump_at_s, jump_ms; // once: the phone's clock jumps ahead, which it must not
  bool keeps;                  // controls must be there until the phone dies (or the end)
} scenario_t;

typedef struct { uint64_t due, sent; size_t len; uint8_t data[OPL_MAX_DATAGRAM]; } packet_t;
#define SLOTS 1024
typedef struct { packet_t p[SLOTS]; uint32_t head, tail; uint64_t last_due; } queue_t;

static queue_t up, down;
static uint64_t now, start_us;
static const scenario_t *sc;
static uint32_t rng, failures, randoms;
static bool relay;
static node_t *node;
static car_t car;
static uint8_t key[32];

static uint32_t rnd(uint32_t n) { rng = rng * 1664525U + 1013904223U; return (rng >> 8) % n; }
static uint32_t h_now(void *c) { (void)c; return (uint32_t)now; }
static uint64_t h_now64(void *c) { (void)c; return now; }
static uint32_t h_random(void *c) { (void)c; return 0x1000U + 7U * ++randoms; }
static bool h_send(void *c, const gate_frame_t *f) { (void)c; (void)f; return true; }
static void h_relay(void *c, bool on) { (void)c; relay = on; }
static void h_silent(void *c, bool on) { (void)c; (void)on; }
static bool h_intercept(void *c) { (void)c; return true; }

static uint64_t phone_time(uint64_t t) {
  const uint64_t jump = sc->jump_ms && t - start_us >= sc->jump_at_s * S ? sc->jump_ms * MS : 0;
  return 5 * S + jump + (uint64_t)((int64_t)(t - start_us) * (1000000 + sc->ppm) / 1000000);
}

static void push(queue_t *q, bool to_bridge, const uint8_t *buf, size_t len) {
  const uint64_t t = now - start_us;
  if (!to_bridge && sc->deaf_ms && t >= sc->deaf_at_s * S && t < sc->deaf_at_s * S + sc->deaf_ms * MS) return;
  if (sc->loss_permille && t > 5 * S && rnd(1000) < sc->loss_permille) return;
  if (len > sizeof(q->p[0].data) || q->tail - q->head == SLOTS) {
    printf("FAIL %s: the simulated network cannot hold this datagram\n", sc->name);
    failures++;
    return;
  }
  uint64_t delay = (3 + rnd(11)) * MS;
  if (sc->step_at_s && t >= sc->step_at_s * S) delay += (to_bridge ? sc->step_up_ms : sc->step_down_ms) * MS;
  delay += t / S * (to_bridge ? sc->creep_up_us_per_s : sc->creep_down_us_per_s);
  if (to_bridge && sc->build_ms && t + 500 * MS > sc->die_s * S) delay += (t + 500 * MS - sc->die_s * S) * sc->build_ms / 500;
  uint64_t due = now + delay;
  if (sc->stall_ms && t > 5 * S && t % (20 * S) < sc->stall_ms * MS) {
    const uint64_t end = now - t % (20 * S) + sc->stall_ms * MS;
    if (due < end) due = end;
  }
  if (sc->hold_ms && t >= sc->hold_at_s * S && t < sc->hold_at_s * S + sc->hold_ms * MS) {
    const uint64_t end = start_us + sc->hold_at_s * S + sc->hold_ms * MS;
    if (due < end) due = end;
  }
  if (!to_bridge && sc->stall_down_ms && t > 5 * S && t % (20 * S) < sc->stall_down_ms * MS) {
    const uint64_t end = now - t % (20 * S) + sc->stall_down_ms * MS;
    if (due < end) due = end;
  }
  if (!to_bridge && due < q->last_due + sc->down_gap_us) due = q->last_due + sc->down_gap_us;
  if (due < q->last_due) due = q->last_due;  // a queue keeps the order
  q->last_due = due;
  packet_t *p = &q->p[q->tail++ % SLOTS];
  p->due = due;
  p->sent = now;
  p->len = len;
  memcpy(p->data, buf, len);
}
static void h_datagram(void *c, const uint8_t *buf, size_t len) { (void)c; push(&down, false, buf, len); }
static const node_hal_t HAL = {{h_now, h_send, h_relay, h_silent, h_intercept}, h_now64, h_random, h_datagram, NULL};

static void emit_car(void *ctx, const gate_frame_t *f, bool from_camera) {
  (void)ctx;
  gate_frame_t g = *f;
  if (!relay || !from_camera) {
    g.bus = 0;
    node_on_can_rx(node, &g);
  }
  if (!relay || from_camera) {
    g.bus = 2;
    node_on_can_rx(node, &g);
  }
}

static void run(const scenario_t *s, opl_client_t *phone) {
  sc = s;
  rng = 1;
  now = start_us = 10 * S;
  relay = false;
  memset(&up, 0, sizeof(up));
  memset(&down, 0, sizeof(down));
  car_init(&car, now);
  node_init(node, &HAL, NULL, key, 3);
  gate_set_ignition_line(true);
  const opl_client_config_t cfg = opl_client_default_config();
  opl_client_init(phone, &cfg, key);
  opl_client_start(phone, phone_time(now), 7);

  uint64_t newest_beat_sent = 0, last_sent = 0, next_can = 0, lost_at = 0, died_at = 0, off_at = 0;
  int64_t worst = 0;
  bool engaged = false, set = false, stale = true;
  uint32_t accepted = 0;
  uint8_t out[OPL_MAX_DATAGRAM], list[64];
  size_t used = 0;
  list[0] = 0;
  const opl_can_frame_t idle = {.addr = 0x3CA, .bus = 0, .len = 8};  // an inactive lane message, which Ford mode accepts
  (void)opl_can_append(list, sizeof(list), &used, &idle);

  while (now - start_us < s->seconds * S) {
    now += STEP;
    const uint64_t t = now - start_us;
    car_step(&car, now, emit_car, NULL);
    const bool dead = s->die_s && t >= s->die_s * S;

    while (up.head != up.tail && up.p[up.head % SLOTS].due <= now) {
      const packet_t *p = &up.p[up.head++ % SLOTS];
      node_info_t before, after;
      node_get_info(node, &before);
      (void)node_on_datagram(node, p->data, p->len);
      node_get_info(node, &after);
      if (after.heartbeats != before.heartbeats) {
        newest_beat_sent = p->sent;
        accepted++;
      }
    }
    node_poll(node);
    while (down.head != down.tail && down.p[down.head % SLOTS].due <= now) {
      const packet_t *p = &down.p[down.head++ % SLOTS];
      if (dead) continue;
      opl_event_t ev;
      opl_client_on_datagram(phone, phone_time(now), p->data, p->len, &ev);
      if (ev.kind == OPL_EV_HEALTH) stale = ev.health.link_stale;
    }
    if (!dead) {
      opl_client_alive(phone, phone_time(now), car.cruise_engaged);
      size_t n;
      while ((n = opl_client_poll(phone, phone_time(now), out, sizeof(out))) > 0) {
        push(&up, true, out, n);
        if (out[3] == OPL_HEARTBEAT) last_sent = now;
      }
      if (!stale && !set) {
        const opl_set_safety_t mode = {FORD, 0, 0};
        n = opl_client_set_safety(phone, phone_time(now), &mode, out, sizeof(out));
        if (n) push(&up, true, out, n);
        set = true;
      }
      if (t >= next_can) {
        n = opl_client_can_tx(phone, phone_time(now), list, used, out, sizeof(out));
        if (n) push(&up, true, out, n);
        next_can = t + 20 * MS;
      }
    } else if (!died_at) {
      died_at = now;
    }
    if (t > 2 * S && !car.cruise_engaged && !engaged) car_set_cruise(&car, true);

    gate_status_t g;
    gate_get_status(&g);
    if (g.controls_allowed) {
      engaged = true;
      const int64_t age = (int64_t)(now - newest_beat_sent);
      if (age > worst) worst = age;
    } else if (engaged && !lost_at) {
      lost_at = now;
    }
    if (died_at && !g.controls_allowed && !off_at) off_at = now;
    if (lost_at && (!s->die_s || off_at)) break;
  }

  node_info_t info;
  node_get_info(node, &info);
  bool ok = engaged && worst <= (int64_t)(300 * MS);
  if (s->keeps) ok = ok && (!lost_at || (s->die_s && lost_at >= start_us + s->die_s * S)) && info.stale == 0 && info.rx_bad == 0;
  if (s->die_s && died_at) ok = ok && off_at && off_at <= last_sent + 300 * MS + STEP;
  printf("%s %s: %u heartbeats, newest at most %lld ms old with controls", ok ? "ok  " : "FAIL", s->name, accepted,
         (long long)(worst / (int64_t)MS));
  if (lost_at && !(died_at && lost_at >= died_at)) printf(", controls lost at %.1f s", (double)(lost_at - start_us) / (double)S);
  if (died_at) printf(", off %lld ms after the phone's last heartbeat", off_at > last_sent ? (long long)((off_at - last_sent) / MS) : 0LL);
  printf("\n");
  failures += !ok;
}

#define HOURS(h) ((h) * 3600U)
static const scenario_t SCENARIOS[] = {
  {.name = "delay 3..13 ms, phone dies", .seconds = 20, .die_s = 10, .keeps = true},
  {.name = "queue builds to 245 ms in the last 500 ms", .seconds = 20, .die_s = 10, .build_ms = 245},
  {.name = "queue builds to 2 s in the last 500 ms", .seconds = 20, .die_s = 10, .build_ms = 2000},
  {.name = "uplink delay grows 1 ms/s for 600 s", .seconds = 610, .die_s = 600, .creep_up_us_per_s = 1000},
  {.name = "uplink delay grows 1 ms/s for 1800 s, then 245 ms", .seconds = 1810, .die_s = 1800, .creep_up_us_per_s = 1000, .build_ms = 245},
  {.name = "downlink delay grows 1 ms/s for 600 s", .seconds = 610, .die_s = 600, .creep_down_us_per_s = 1000},
  {.name = "phone 50 ppm fast, delay +200 ms up from 10 min", .seconds = HOURS(2) + 20, .die_s = HOURS(2), .ppm = 50,
   .step_up_ms = 200, .step_at_s = 600, .keeps = true},
  {.name = "same clocks, delay +200 ms up from 10 min", .seconds = HOURS(1) + 20, .die_s = HOURS(1), .step_up_ms = 200,
   .step_at_s = 600, .keeps = true},
  {.name = "delay +200 ms down from 1 min", .seconds = 130, .die_s = 120, .step_down_ms = 200, .step_at_s = 60, .keeps = true},
  {.name = "delay +150 ms each way from 1 min: too slow", .seconds = 130, .die_s = 120, .step_up_ms = 150, .step_down_ms = 150,
   .step_at_s = 60},
  {.name = "phone 50 ppm fast, delay grows 45 us/s for 4 h", .seconds = HOURS(4) + 20, .die_s = HOURS(4), .ppm = 50,
   .creep_up_us_per_s = 45},
  {.name = "phone 20 ppm fast, delay +200 ms up from 10 min, 4 h", .seconds = HOURS(4) + 20, .die_s = HOURS(4), .ppm = 20,
   .step_up_ms = 200, .step_at_s = 600, .keeps = true},
  {.name = "phone 20 ppm fast, delay grows 15 us/s for 4 h", .seconds = HOURS(4) + 20, .die_s = HOURS(4), .ppm = 20,
   .creep_up_us_per_s = 15},
  {.name = "1 s network hold", .seconds = 40, .die_s = 30, .hold_at_s = 10, .hold_ms = 1000},
  {.name = "bridge messages lost for 700 ms", .seconds = 40, .die_s = 30, .deaf_at_s = 10, .deaf_ms = 700, .keeps = true},
  {.name = "200 ms stall every 20 s, phone 100 ppm fast, 5 h", .seconds = HOURS(5), .stall_ms = 200, .ppm = 100, .keeps = true},
  {.name = "200 ms stall every 20 s, phone 100 ppm slow, 5 h", .seconds = HOURS(5), .stall_ms = 200, .ppm = -100, .keeps = true},
  {.name = "200 ms stall every 20 s, phone 50 ppm slow, 5 h", .seconds = HOURS(5), .stall_ms = 200, .ppm = -50, .keeps = true},
  {.name = "bridge messages alone held 400 ms every 20 s, then 1 ms apart", .seconds = 1200, .stall_down_ms = 400,
   .down_gap_us = 1000, .ppm = 50, .keeps = true},
  {.name = "bridge messages alone held 300 ms every 20 s, then 2 ms apart", .seconds = 1200, .stall_down_ms = 300,
   .down_gap_us = 2000, .ppm = -50, .keeps = true},
  {.name = "phone clock jumps 150 ms ahead with 200 ms up, phone dies 3 s later", .seconds = 20, .die_s = 13,
   .step_up_ms = 200, .step_at_s = 1, .jump_at_s = 10, .jump_ms = 150},
  {.name = "2 % lost each way, 100 ms more round trip", .seconds = 1200, .step_up_ms = 50, .step_down_ms = 50,
   .step_at_s = 1, .loss_permille = 20, .keeps = true},
  {.name = "5 % lost each way", .seconds = 1200, .loss_permille = 50, .keeps = true},
  {.name = "100 ms stall every 20 s, phone 20 ppm slow, 5 h", .seconds = HOURS(5), .stall_ms = 100, .ppm = -20, .keeps = true},
};

// Usage: test_drive [FIRST STEP]: every STEPth scenario from FIRST, so that the long ones can run side by side.
int main(int argc, char **argv) {
  for (int i = 0; i < 32; i++) key[i] = (uint8_t)(i + 1);
  node = calloc(1, node_size());
  opl_client_t *phone = malloc(opl_client_size());
  const size_t first = argc > 2 ? (size_t)atoi(argv[1]) : 0, step = argc > 2 ? (size_t)atoi(argv[2]) : 1;
  setvbuf(stdout, NULL, _IOLBF, 0);
  for (size_t i = first; i < sizeof(SCENARIOS) / sizeof(SCENARIOS[0]); i += step) run(&SCENARIOS[i], phone);
  free(phone);
  free(node);
  printf("%u failures\n", failures);
  return failures != 0;
}
