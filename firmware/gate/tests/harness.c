// Test HAL for gate.c: a settable clock, a record of what reached the bus and of every relay and silent call.
#include <string.h>

#include "gate.h"
#include "opendbc/safety/declarations.h"

#define TH_MAX_SENT 1024
#define TH_MAX_EVENTS 256

static uint32_t now_us;
static bool send_ok, relay, silent, bad_ctx;
static int intercept;       // can_intercept: 0 no, 1 yes, 2 only while silent (the controllers fail when they are opened)
static unsigned fail_mask;  // bit n: queueing on bus n fails
static gate_frame_t sent[TH_MAX_SENT];
static int n_sent, n_events;
static char events[TH_MAX_EVENTS + 1];
static int cookie;

static void check_ctx(void *ctx) { bad_ctx = bad_ctx || (ctx != &cookie); }
static void event(char c) {
  if (n_events < TH_MAX_EVENTS) {
    events[n_events++] = c;
    events[n_events] = '\0';
  }
}
static uint32_t h_now(void *ctx) { check_ctx(ctx); return now_us; }
static bool h_send(void *ctx, const gate_frame_t *f) {
  check_ctx(ctx);
  const bool ok = send_ok && ((fail_mask & (1U << f->bus)) == 0U);
  if (ok && (n_sent < TH_MAX_SENT)) {
    sent[n_sent++] = *f;
  }
  return ok;
}
static void h_relay(void *ctx, bool on) { check_ctx(ctx); relay = on; event(on ? 'R' : 'r'); }
static void h_silent(void *ctx, bool s) { check_ctx(ctx); silent = s; event(s ? 'S' : 's'); }

static bool h_intercept(void *ctx) { check_ctx(ctx); return (intercept == 2) ? silent : (intercept != 0); }

// missing: 0 none, 1 now_us, 2 can_send, 3 set_relay, 4 set_silent, 5 no HAL at all, 6 can_intercept
void th_init(uint32_t start_us, int missing) {
  gate_hal_t hal = {h_now, h_send, h_relay, h_silent, h_intercept};
  intercept = 1;
  fail_mask = 0U;
  now_us = start_us;
  send_ok = true;
  relay = true;   // so that a test sees gate_init release it
  silent = false;
  bad_ctx = false;
  n_sent = 0;
  n_events = 0;
  events[0] = '\0';
  if (missing == 1) hal.now_us = NULL;
  if (missing == 2) hal.can_send = NULL;
  if (missing == 3) hal.set_relay = NULL;
  if (missing == 4) hal.set_silent = NULL;
  if (missing == 6) hal.can_intercept = NULL;
  gate_init((missing == 5) ? NULL : &hal, &cookie);
}

void th_set_now(uint32_t t) { now_us = t; }
void th_set_send_ok(bool ok) { send_ok = ok; }
void th_set_fail_mask(unsigned mask) { fail_mask = mask; }
void th_set_intercept(int v) { intercept = v; }
int th_sent_count(void) { return n_sent; }
void th_sent_get(int i, gate_frame_t *out) { *out = sent[i]; }
void th_sent_clear(void) { n_sent = 0; }
bool th_relay(void) { return relay; }
bool th_silent(void) { return silent; }
bool th_bad_ctx(void) { return bad_ctx; }
const char *th_events(void) { return events; }
void th_events_clear(void) { n_events = 0; events[0] = '\0'; }
int th_sizeof_frame(void) { return (int)sizeof(gate_frame_t); }
int th_sizeof_status(void) { return (int)sizeof(gate_status_t); }

// stand-ins for memory corruption
void th_corrupt_controls(int copy) {
  SafetyCopy *c = (copy == 0) ? &safety_a : &safety_b;
  c->state.controls_allowed = !c->state.controls_allowed;
}
void th_corrupt_mode(int copy, uint16_t mode) { ((copy == 0) ? &safety_a : &safety_b)->setup.current_safety_mode = mode; }
void th_corrupt_redundant(void) { safety_b.state.gas_pressed_prev = !safety_b.state.gas_pressed_prev; }

// The one call the host quiet rule makes into the safety code for a refused frame, for every entry of the transmit list.
int th_tx_list_len(void) { return safety_a.setup.current_safety_config.tx_msgs_len; }
bool th_fwd_probe_is_pure(int i) {
  const SafetyCopy a = safety_a, b = safety_b;
  const bool fault = safety_redundancy_fault;
  (void)safety_fwd_hook(2, (int)safety_a.setup.current_safety_config.tx_msgs[i].addr);
  return (memcmp(&a, &safety_a, sizeof(a)) == 0) && (memcmp(&b, &safety_b, sizeof(b)) == 0) && (fault == safety_redundancy_fault);
}
