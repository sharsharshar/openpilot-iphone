// Feeds the recorded calls to gate.c and compares every result with what the host build produced.
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "gate.h"
#include "trace.h"

static uint32_t now_us, frames_sent;
static uint8_t last_bus;
static uint32_t fail_mask;
static bool intercept = true;

static uint32_t h_now(void *ctx) { return now_us; }
static bool h_send(void *ctx, const gate_frame_t *f) {
  if ((fail_mask & (1U << f->bus)) != 0U) return false;
  frames_sent++;
  last_bus = f->bus;
  return true;
}
static void h_relay(void *ctx, bool on) {}
static void h_silent(void *ctx, bool s) {}
static bool h_intercept(void *ctx) { return intercept; }

void app_main(void) {
  static const gate_hal_t hal = {h_now, h_send, h_relay, h_silent, h_intercept};
  uint32_t mismatches = 0, ops = sizeof(trace) / sizeof(trace[0]), scenarios = 0;

  for (uint32_t i = 0; i < ops; i++) {
    const trace_op_t *op = &trace[i];
    now_us = op->t;
    const uint32_t before = frames_sent;
    int ret = 0;
    gate_frame_t f = {.addr = op->addr, .extended = (op->flags & 1) != 0, .fd = (op->flags & 2) != 0, .bus = op->bus, .len = op->len};
    if ((op->op == OP_RX) || (op->op == OP_TX)) {
      memcpy(f.data, &trace_data[op->data], (op->len <= 64) ? op->len : 0);
    }
    switch (op->op) {
      case OP_INIT: fail_mask = 0; intercept = true; gate_init(&hal, NULL); scenarios++; break;
      case OP_TICK: gate_tick(); break;
      case OP_RX: gate_on_can_rx(&f); break;
      case OP_TX: ret = gate_can_tx(&f); break;
      case OP_HEARTBEAT: gate_heartbeat(op->arg != 0, (uint32_t)op->arg2); break;
      case OP_SET_MODE: ret = gate_set_mode((uint16_t)op->arg, (uint16_t)op->arg2); break;
      case OP_ALT_EXP: ret = gate_set_alternative_experience((int)op->arg); break;
      case OP_IGNITION: gate_set_ignition_line(op->arg != 0); break;
      case OP_ESTOP: gate_set_estop(op->arg != 0); break;
      case OP_FAIL_MASK: fail_mask = (uint32_t)op->arg; break;
      case OP_INTERCEPT: intercept = op->arg != 0; break;
      default: ret = -100; break;
    }
    gate_status_t st;
    gate_get_status(&st);
    const uint32_t sent = frames_sent - before;
    const bool same = (ret == op->ret) && (sent == op->sent) && ((sent == 0) || (last_bus == op->sent_bus)) &&
                      (st.controls_allowed == (op->controls != 0)) && (st.faults == op->faults) && (st.mode == op->mode) &&
                      (st.rx_checks_invalid == (op->rx_bad != 0)) && (st.release_reason == op->reason);
    if (!same) {
      mismatches++;
      if (mismatches <= 5) {
        printf("op %" PRIu32 " kind %d: ret %d/%d sent %" PRIu32 "/%d controls %d/%d faults %" PRIu32 "/%d mode %d/%d\n", i, op->op, ret,
               op->ret, sent, op->sent, st.controls_allowed, op->controls, st.faults, op->faults, st.mode, op->mode);
      }
    }
    if ((i % 500) == 499) {
      vTaskDelay(1);
    }
  }
  printf("GATE REPLAY ops=%" PRIu32 " scenarios=%" PRIu32 " mismatches=%" PRIu32 " frames=%" PRIu32 " stack_free=%u\n", ops, scenarios,
         mismatches, frames_sent, (unsigned)uxTaskGetStackHighWaterMark(NULL));
  while (true) {
    vTaskDelay(1000);
  }
}
