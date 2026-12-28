// Safety gate, see gate.h. What this rebuilds from panda (commit ef55610) is listed line by line in PANDA_PARITY.md.
// One translation unit: the vendored opendbc safety headers define their own globals.
#include <stddef.h>
#include <string.h>

#include "gate.h"
#include "opendbc/safety/safety.h"
#include "opendbc/safety/ignition.h"

#ifdef ALLOW_DEBUG
#error "gate.c is release only: ALLOW_DEBUG adds debug safety modes and ALLOUTPUT"
#endif
// Upstream builds the safety code this way for the MCU. Host builds pass the flag too (clang has no equivalent).
#if defined(__XTENSA__) || defined(__riscv)
_Static_assert(sizeof(1.0) == sizeof(float), "build gate.c with -fsingle-precision-constant");
#endif

#define GATE_ALLOUTPUT_MODE 17U            // SAFETY_ALLOUTPUT is only declared with ALLOW_DEBUG
#define GATE_TICK_LATE_US 375000U          // panda's loop watchdog, 3/8 s
#define GATE_1HZ_US 1000000U
#define GATE_HEARTBEAT_IGNITION_CNT_ON 5U  // seconds, as panda
#define GATE_HEARTBEAT_IGNITION_CNT_OFF 2U
#define GATE_HEARD_SLOTS 64U               // frames remembered for the joined wire check: 5 ms of two full classic buses

typedef struct {
  uint32_t hash, addr, us;
  uint8_t side;                            // 1: bus 0, 2: bus 2, 0: empty
} heard_t;

static struct {
  gate_hal_t hal;
  void *ctx;
  bool ready, silent, relay;
  bool heartbeat_fresh, heartbeat_lost, estop_pressed, estop_latched, ignition_line, host_refused;
  uint32_t last_tick_us, last_1hz_us, last_heartbeat_us;
  uint32_t heartbeat_counter, faults, tx_sent, tx_blocked, rx_invalid, uptime_s;
  uint32_t fwd_failed;
  uint16_t release_reason;
  // while the relay intercepts
  uint32_t closed_us, host_us, refused_us, rx_us[2], fwd_fail_run[3];   // rx_us: bus 0, bus 2
  heard_t heard[GATE_HEARD_SLOTS];
  struct { uint32_t us, addr; } match[GATE_ECHO_COUNT];
  uint32_t heard_next, match_next, matches;
  // what the safety state held when the gate last left it, to catch writes from elsewhere
  bool controls_shadow;
  uint16_t mode_shadow;
} g;

uint32_t microsecond_timer_get(void) {
  return g.hal.now_us(g.ctx);
}

static bool is_car_mode(uint16_t mode) {
  return (mode != SAFETY_SILENT) && (mode != SAFETY_NOOUTPUT) && (mode != GATE_ALLOUTPUT_MODE) && (mode != SAFETY_ELM327);
}

static void snapshot(void) {
  g.controls_shadow = safety_a.state.controls_allowed;
  g.mode_shadow = safety_a.setup.current_safety_mode;
}

static bool state_untouched(void) {
  return (safety_a.state.controls_allowed == g.controls_shadow) && (safety_b.state.controls_allowed == g.controls_shadow) &&
         (safety_a.setup.current_safety_mode == g.mode_shadow) && (safety_b.setup.current_safety_mode == g.mode_shadow);
}

// called just before the relay closes
static void start_intercept_clocks(void) {
  const uint32_t now = g.hal.now_us(g.ctx);
  g.closed_us = now;
  g.host_us = now;
  g.rx_us[0] = now;
  g.rx_us[1] = now;
  (void)memset(g.fwd_fail_run, 0, sizeof(g.fwd_fail_run));
  (void)memset(g.heard, 0, sizeof(g.heard));
  g.matches = 0U;
}

// the only way the safety mode changes. reason: recorded if this releases the relay. False: can_intercept said no.
static bool apply_mode(uint16_t mode, uint16_t param, uint16_t reason) {
  uint16_t applied = mode;
  if (set_safety_hooks(applied, param) == -1) {
    applied = SAFETY_SILENT;
    if (set_safety_hooks(applied, 0U) != 0) {
      g.faults |= GATE_FAULT_INTERNAL;
    }
  }
  g.tx_blocked = 0U;
  g.rx_invalid = 0U;

  const bool car = is_car_mode(applied);
  g.silent = applied == SAFETY_SILENT;
  // panda also restarts the heartbeat count here. Not done: only a heartbeat may keep the relay closed.
  if (car) {
    g.heartbeat_lost = false;
  }

  // Leaving a car mode, the relay releases before the controllers go quiet; entering, they are live before it takes over.
  // The pass through set_silent(true) discards anything still queued, as panda's can_init_all does.
  if (!car) {
    if (g.relay) {
      g.release_reason = reason;
      g.relay = false;
    }
    g.hal.set_relay(g.ctx, false);
  }
  g.hal.set_silent(g.ctx, true);
  if (!g.silent) {
    g.hal.set_silent(g.ctx, false);
  }
  if (car) {
    // asked again here: opening the controllers may have shown that one of them is not there
    if (!g.hal.can_intercept(g.ctx)) {
      (void)apply_mode(SAFETY_SILENT, 0U, GATE_REL_HARDWARE);
      return false;
    }
    if (!g.relay) {
      start_intercept_clocks();
      g.relay = true;
    }
    g.hal.set_relay(g.ctx, true);
  }
  snapshot();
  return true;
}

static void latch_fault(uint32_t fault) {
  if ((g.faults & fault) == 0U) {
    g.faults |= fault;
    safety_heartbeat(false);
    (void)apply_mode(SAFETY_SILENT, 0U, GATE_REL_FAULT);
  }
}

static void release(uint16_t reason) {
  (void)apply_mode(SAFETY_SILENT, 0U, reason);
}

// a limit of 0 turns its rule off
static bool reached(uint32_t value, uint32_t limit) {
  return (limit != 0U) && (value >= limit);
}

// the reasons to stop intercepting that show up as time passing
static void check_intercept(uint32_t now) {
  if (g.relay && (reached(now - g.rx_us[0], GATE_BUS_QUIET_US) || reached(now - g.rx_us[1], GATE_BUS_QUIET_US))) {
    release(GATE_REL_BUS_QUIET);
  }
  // dropped here, at every entry, so that the 32-bit clock cannot make it look recent again
  if (g.host_refused && reached(now - g.refused_us, GATE_HOST_QUIET_US)) {
    g.host_refused = false;
  }
  if (g.relay && reached(now - g.host_us, GATE_HOST_QUIET_US) &&
      (!g.host_refused || ((now - g.host_us) >= GATE_HOST_REFUSED_US))) {
    release(GATE_REL_HOST_QUIET);
  }
}

// A frame the safety mode refused, for the host quiet rule: "the mode says no" is not "the host is gone". Only a well formed
// frame of the mode's transmit list says so. safety_fwd_hook only reads the safety state.
static void note_refused(const CANPacket_t *pkt, uint32_t now) {
  const safety_config *cfg = &safety_a.setup.current_safety_config;
  for (int i = 0; i < cfg->tx_msgs_len; i++) {
    const CanMsg *m = &cfg->tx_msgs[i];
    if (msg_matches(pkt, m->addr, m->bus, m->len)) {
      // the mode replaces this camera message but lets it through at the moment, so the car has it from the camera
      if (m->check_relay && (m->bus == 0U) && (safety_fwd_hook(2, (int)m->addr) == 0)) {
        g.host_us = now;
      } else {
        g.host_refused = true;
        g.refused_us = now;
      }
      break;
    }
  }
}

static void drop_controls_if_link_stale(void) {
  if (!g.heartbeat_fresh && (safety_a.state.controls_allowed || safety_b.state.controls_allowed)) {
    safety_a.state.controls_allowed = false;
    safety_b.state.controls_allowed = false;
    snapshot();
  }
}

// after every call into the safety code that can change its state
static void after_safety(void) {
  snapshot();
  if (safety_redundancy_fault) {
    latch_fault(GATE_FAULT_SAFETY_REDUNDANCY);
  }
  if (safety_a.state.relay_malfunction || safety_b.state.relay_malfunction) {
    latch_fault(GATE_FAULT_RELAY_MALFUNCTION);
  }
  drop_controls_if_link_stale();
}

// every entry point starts here, so a stalled tick or a silent phone is acted on by whichever call comes next
static bool enter(uint32_t *now) {
  if (!g.ready) {
    return false;
  }
  *now = g.hal.now_us(g.ctx);
  if (!state_untouched()) {
    latch_fault(GATE_FAULT_INTERNAL);
  }
  if ((*now - g.last_tick_us) > GATE_TICK_LATE_US) {
    latch_fault(GATE_FAULT_TICK_LATE);
  }
  if (g.heartbeat_fresh && ((*now - g.last_heartbeat_us) >= GATE_LINK_STALE_US)) {
    g.heartbeat_fresh = false;
  }
  drop_controls_if_link_stale();
  check_intercept(*now);
  return true;
}

static bool frame_valid(const gate_frame_t *f) {
  bool valid = false;
  if ((f != NULL) && (f->bus <= 2U) && (f->addr <= (f->extended ? 0x1FFFFFFFU : 0x7FFU))) {
    if (!f->fd) {
      valid = f->len <= 8U;
    } else {
      for (uint32_t i = 0U; i < sizeof(dlc_to_len); i++) {
        valid = valid || (dlc_to_len[i] == f->len);
      }
    }
  }
  return valid;
}

// f must have passed frame_valid
static void to_packet(const gate_frame_t *f, CANPacket_t *p) {
  uint8_t dlc = 0U;
  while (dlc_to_len[dlc] != f->len) {
    dlc++;
  }
  (void)memset(p, 0, sizeof(*p));
  p->fd = f->fd ? 1U : 0U;
  p->bus = f->bus;
  p->data_len_code = dlc;
  p->extended = f->extended ? 1U : 0U;
  p->addr = f->addr;
  (void)memcpy(p->data, f->data, f->len);
}

static void from_packet(const CANPacket_t *p, uint8_t bus, gate_frame_t *f) {
  (void)memset(f, 0, sizeof(*f));
  f->addr = p->addr;
  f->extended = p->extended != 0U;
  f->fd = p->fd != 0U;
  f->bus = bus;
  f->len = dlc_to_len[p->data_len_code];
  (void)memcpy(f->data, p->data, f->len);
}

// FNV-1a over everything that makes two frames the same frame
static uint32_t frame_hash(const gate_frame_t *f) {
  const uint8_t head[7] = {(uint8_t)f->addr, (uint8_t)(f->addr >> 8), (uint8_t)(f->addr >> 16), (uint8_t)(f->addr >> 24),
                           f->extended ? 1U : 0U, f->fd ? 1U : 0U, f->len};
  uint32_t h = 2166136261U;
  for (uint32_t i = 0U; i < sizeof(head); i++) {
    h = (h ^ head[i]) * 16777619U;
  }
  for (uint32_t i = 0U; i < f->len; i++) {
    h = (h ^ f->data[i]) * 16777619U;
  }
  return h;
}

// True when the received frames show that bus 0 and bus 2 are still one pair of wires. f: valid, bus 0 or 2, relay closed.
static bool wires_joined(const gate_frame_t *f, uint32_t now) {
  if ((now - g.closed_us) < GATE_SPLIT_GRACE_US) {
    return false;
  }
  const uint8_t side = (f->bus == 0U) ? 1U : 2U;
  const uint32_t hash = frame_hash(f);
  bool found = false;
  for (uint32_t i = 0U; (i < GATE_HEARD_SLOTS) && !found; i++) {
    heard_t *h = &g.heard[i];
    if ((h->side != 0U) && (h->side != side) && (h->hash == hash) && ((now - h->us) < GATE_ECHO_US)) {
      h->side = 0U;   // one frame answers for one frame
      found = true;
    }
  }
  if (!found) {
    g.heard[g.heard_next] = (heard_t){.hash = hash, .addr = f->addr, .us = now, .side = side};
    g.heard_next = (g.heard_next + 1U) % GATE_HEARD_SLOTS;
    return false;
  }

  g.match[g.match_next].us = now;
  g.match[g.match_next].addr = f->addr;
  g.match_next = (g.match_next + 1U) % GATE_ECHO_COUNT;
  if (g.matches < GATE_ECHO_COUNT) {
    g.matches++;
  }
  // the oldest of the last GATE_ECHO_COUNT matches is at match_next
  if ((g.matches < GATE_ECHO_COUNT) || ((now - g.match[g.match_next].us) >= GATE_ECHO_SPAN_US)) {
    return false;
  }
  uint32_t ids = 0U;
  for (uint32_t i = 0U; i < GATE_ECHO_COUNT; i++) {
    bool seen = false;
    for (uint32_t j = 0U; j < i; j++) {
      seen = seen || (g.match[j].addr == g.match[i].addr);
    }
    ids += seen ? 0U : 1U;
  }
  return ids >= GATE_ECHO_ADDRS;
}

void gate_init(const gate_hal_t *hal, void *ctx) {
  (void)memset(&g, 0, sizeof(g));
  g.silent = true;
  g.ctx = ctx;
  if (hal != NULL) {
    g.hal = *hal;
  }
  if ((g.hal.now_us == NULL) || (g.hal.can_send == NULL) || (g.hal.set_relay == NULL) || (g.hal.set_silent == NULL) ||
      (g.hal.can_intercept == NULL)) {
    g.faults = GATE_FAULT_INTERNAL;
    if (g.hal.set_relay != NULL) {
      g.hal.set_relay(ctx, false);
    }
    if (g.hal.set_silent != NULL) {
      g.hal.set_silent(ctx, true);
    }
    return;
  }

  (void)memset(&safety_a, 0, sizeof(safety_a));
  (void)memset(&safety_b, 0, sizeof(safety_b));
  safety_a.setup.current_hooks = &nooutput_hooks;
  safety_b.setup.current_hooks = &nooutput_hooks;
  current_copy = &safety_a;
  safety_redundancy_fault = false;
  ignition_can_reset();

  g.ready = true;
  const uint32_t now = g.hal.now_us(g.ctx);
  g.last_tick_us = now;
  g.last_1hz_us = now - GATE_1HZ_US;  // the first tick does the 1 Hz work, as panda's does
  (void)apply_mode(SAFETY_SILENT, 0U, GATE_REL_NONE);
}

// panda main.c tick_handler, the 1 Hz part, in its order
static void tick_1hz(void) {
  const bool started = g.ignition_line || ignition_can;
  if (g.heartbeat_counter < UINT32_MAX) {
    g.heartbeat_counter++;
  }

  safety_heartbeat_check();
  snapshot();

  if (g.heartbeat_counter >= (started ? GATE_HEARTBEAT_IGNITION_CNT_ON : GATE_HEARTBEAT_IGNITION_CNT_OFF)) {
    if (is_car_mode(safety_a.setup.current_safety_mode)) {
      g.heartbeat_lost = true;
    }
    safety_heartbeat(false);
    g.heartbeat_fresh = false;
    if (safety_a.setup.current_safety_mode != SAFETY_SILENT) {
      release(GATE_REL_HEARTBEAT);
    }
  }

  if (ignition_can_cnt > 2U) {
    ignition_can = false;
  }
  g.uptime_s++;
  ignition_can_cnt++;

  safety_tick();
  after_safety();
}

void gate_tick(void) {
  uint32_t now;
  if (!enter(&now)) {
    return;
  }
  g.last_tick_us = now;
  if (g.relay && !g.hal.can_intercept(g.ctx)) {
    release(GATE_REL_HARDWARE);
  }
  if ((now - g.last_1hz_us) >= GATE_1HZ_US) {
    g.last_1hz_us += GATE_1HZ_US;
    if ((now - g.last_1hz_us) >= GATE_1HZ_US) {
      g.last_1hz_us = now;  // no burst of catch-ups after a stall
    }
    tick_1hz();
  }
}

// panda fdcan.h can_rx: forwarding decision, rx hook, forward, ignition hook
void gate_on_can_rx(const gate_frame_t *f) {
  uint32_t now;
  if (!enter(&now)) {
    return;
  }
  if (!frame_valid(f)) {
    g.rx_invalid++;
    return;
  }
  if (f->bus != 1U) {
    g.rx_us[f->bus / 2U] = now;
    if (g.relay && wires_joined(f, now)) {
      latch_fault(GATE_FAULT_RELAY_MALFUNCTION);
    }
  }
  CANPacket_t pkt;
  to_packet(f, &pkt);

  const int fwd_bus = safety_fwd_hook(f->bus, (int)f->addr);
  g.rx_invalid += safety_rx_hook(&pkt) ? 0U : 1U;
  after_safety();

  // a fault raised by this frame has already released the relay, so there is nothing to forward then
  if ((fwd_bus >= 0) && !g.silent) {
    gate_frame_t out;
    from_packet(&pkt, (uint8_t)fwd_bus, &out);
    if (g.hal.can_send(g.ctx, &out)) {
      g.fwd_fail_run[fwd_bus] = 0U;
    } else {
      g.fwd_failed++;
      g.fwd_fail_run[fwd_bus]++;
      if (g.relay && reached(g.fwd_fail_run[fwd_bus], GATE_FWD_FAIL_MAX)) {
        release(GATE_REL_FWD_FAIL);
      }
    }
  }

  ignition_can_hook(&pkt);
}

gate_tx_t gate_can_tx(const gate_frame_t *f) {
  uint32_t now;
  if (!enter(&now)) {
    return GATE_TX_SILENT;
  }
  if (!frame_valid(f)) {
    g.tx_blocked++;
    return GATE_TX_BAD_FRAME;
  }
  if (g.silent) {
    g.tx_blocked++;
    return GATE_TX_SILENT;
  }
  CANPacket_t pkt;
  to_packet(f, &pkt);

  const bool allowed = safety_tx_hook(&pkt);
  if (!allowed) {
    note_refused(&pkt, now);
  }
  after_safety();
  if (!allowed || g.silent) {
    g.tx_blocked++;
    return GATE_TX_BLOCKED;
  }

  gate_frame_t out;
  from_packet(&pkt, f->bus, &out);
  if (!g.hal.can_send(g.ctx, &out)) {
    return GATE_TX_QUEUE_FULL;
  }
  g.host_us = now;
  g.tx_sent++;
  return GATE_TX_SENT;
}

// panda main_comms.h 0xf3
void gate_heartbeat(bool engaged, uint32_t age_us) {
  uint32_t now;
  if (!enter(&now)) {
    return;
  }
  g.last_heartbeat_us = now - age_us;
  g.heartbeat_fresh = age_us < GATE_LINK_STALE_US;
  g.heartbeat_counter = 0U;
  g.heartbeat_lost = false;
  safety_heartbeat(engaged);
  drop_controls_if_link_stale();
}

// panda main_comms.h 0xdc
gate_err_t gate_set_mode(uint16_t mode, uint16_t param) {
  uint32_t now;
  if (!enter(&now)) {
    return GATE_ERR_FAULT;
  }
  if (mode != SAFETY_SILENT) {
    if (g.faults != 0U) {
      return GATE_ERR_FAULT;
    }
    if (g.estop_pressed) {
      return GATE_ERR_ESTOP;
    }
  }

  gate_err_t err = GATE_OK;
  // BODY is for comma's robot: bus 0 only, nothing forwarded, so the bus quiet rule could never let it keep the relay
  if ((mode == SAFETY_ELM327) || (mode == SAFETY_BODY) || (mode == GATE_ALLOUTPUT_MODE)) {
    err = GATE_ERR_MODE;
  } else if ((GATE_CAR_TX_ENABLED == 0) && is_car_mode(mode)) {
    err = GATE_ERR_LOCKED;
  } else if (is_car_mode(mode) && !g.hal.can_intercept(g.ctx)) {
    err = GATE_ERR_HARDWARE;
  } else if (is_car_mode(mode) && !g.heartbeat_fresh) {
    err = GATE_ERR_HEARTBEAT;
  } else {
    // allowed to try
  }

  // a refused request ends in SILENT, as panda does for a mode it does not have
  uint16_t reason = GATE_REL_HOST;
  if (err == GATE_ERR_HARDWARE) {
    reason = GATE_REL_HARDWARE;
  } else if (err == GATE_ERR_HEARTBEAT) {
    reason = GATE_REL_HEARTBEAT;
  } else {
    // asked for
  }
  if (!apply_mode((err == GATE_OK) ? mode : SAFETY_SILENT, (err == GATE_OK) ? param : 0U, reason)) {
    err = GATE_ERR_HARDWARE;
  } else if ((err == GATE_OK) && (safety_a.setup.current_safety_mode != mode)) {
    err = GATE_ERR_MODE;
  }
  if ((err == GATE_OK) && !g.estop_pressed) {
    g.estop_latched = false;
  }
  after_safety();
  return err;
}

// panda main_comms.h 0xdf
gate_err_t gate_set_alternative_experience(int v) {
  uint32_t now;
  if (!enter(&now)) {
    return GATE_ERR_FAULT;
  }
  // panda takes a uint16 and ignores the request in a car mode
  if (is_car_mode(safety_a.setup.current_safety_mode) || (v < 0) || (v > 0xFFFF)) {
    return GATE_ERR_MODE;
  }
  safety_alternative_experience(v);
  return GATE_OK;
}

void gate_set_ignition_line(bool on) {
  g.ignition_line = on;
}

void gate_set_estop(bool pressed) {
  uint32_t now;
  if (!enter(&now)) {
    return;
  }
  g.estop_pressed = pressed;
  if (pressed) {
    g.estop_latched = true;
    safety_heartbeat(false);
    g.heartbeat_fresh = false;   // a car mode needs a heartbeat from after the button
    if (!g.silent) {
      release(GATE_REL_ESTOP);
    }
  }
}

void gate_get_status(gate_status_t *out) {
  uint32_t now;
  const bool ready = enter(&now);
  *out = (gate_status_t){.silent = true, .link_stale = true, .locked = GATE_CAR_TX_ENABLED == 0, .faults = g.faults};
  if (!ready) {
    return;
  }
  out->mode = safety_a.setup.current_safety_mode;
  out->param = safety_a.setup.current_safety_param;
  out->alternative_experience = safety_a.setup.alternative_experience;
  out->controls_allowed = safety_a.state.controls_allowed;
  out->silent = g.silent;
  out->relay_intercept = g.relay;
  out->heartbeat_lost = g.heartbeat_lost;
  out->link_stale = !g.heartbeat_fresh;
  out->estop = g.estop_latched;
  out->ignition = g.ignition_line || ignition_can;
  out->rx_checks_invalid = safety_a.state.safety_rx_checks_invalid;
  out->tx_sent = g.tx_sent;
  out->tx_blocked = g.tx_blocked;
  out->rx_invalid = g.rx_invalid;
  out->uptime_s = g.uptime_s;
  out->fwd_failed = g.fwd_failed;
  out->release_reason = g.release_reason;
}
