// Signal positions follow the parsing in firmware/gate/vendor/opendbc/safety/modes/ford.h.
#include <string.h>

#include "car.h"

#define COMMAND_HOLD_US 200000U  // the car stops acting on a command this long after it arrived

enum { M_SPEED, M_SPEED2, M_YAW, M_BRAKE, M_GAS, M_STANDSTILL, CAM_ACC, CAM_ACC3, CAM_LKA, CAM_STEER, CAM_IPMA,
       M_RCM2, M_PINION, M_EPAS, M_STALK, M_BODY, M_LAMP, M_CLUSTER, M_PANEL, CAM_ACC2, M_COUNT };

static const struct { uint32_t addr, period_us; bool camera; } MSG[M_COUNT] = {
  [M_SPEED] = {0x415U, 20000U, false},      // BrakeSysFeatures
  [M_SPEED2] = {0x202U, 20000U, false},     // EngVehicleSpThrottle2
  [M_YAW] = {0x091U, 10000U, false},        // Yaw_Data_FD1
  [M_BRAKE] = {0x165U, 100000U, false},     // EngBrakeData
  [M_GAS] = {0x204U, 10000U, false},        // EngVehicleSpThrottle
  [M_STANDSTILL] = {0x213U, 20000U, false}, // DesiredTorqBrk
  [CAM_ACC] = {CAR_ADDR_ACC, 20000U, true},
  [CAM_ACC3] = {0x18AU, 200000U, true},     // ACCDATA_3
  [CAM_LKA] = {0x3CAU, 30000U, true},       // Lane_Assist_Data1
  [CAM_STEER] = {CAR_ADDR_STEER, 50000U, true},
  [CAM_IPMA] = {0x3D8U, 1000000U, true},
  // not read by the safety code. opendbc's CarState wants to see them; their content is zero
  [M_RCM2] = {0x04CU, 100000U, false}, [M_PINION] = {0x07EU, 10000U, false}, [M_EPAS] = {0x082U, 20000U, false},
  [M_STALK] = {0x083U, 100000U, false}, [M_BODY] = {0x3B3U, 100000U, false}, [M_LAMP] = {0x3C3U, 100000U, false},
  [M_CLUSTER] = {0x430U, 100000U, false}, [M_PANEL] = {0x43AU, 100000U, false}, [CAM_ACC2] = {0x187U, 20000U, true},
};

static void put_be16(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v >> 8);
  p[1] = (uint8_t)v;
}

static uint32_t get_be16(const uint8_t *p) { return ((uint32_t)p[0] << 8) | p[1]; }

void car_init(car_t *c, uint64_t now_us) {
  memset(c, 0, sizeof(*c));
  c->v = 20.0;
  c->step_us = c->steer_at_us = now_us;
  for (int i = 0; i < M_COUNT; i++) c->due[i] = now_us;
}

static void build(car_t *c, int m, gate_frame_t *f) {
  memset(f, 0, sizeof(*f));
  f->addr = MSG[m].addr;
  f->bus = MSG[m].camera ? 2U : 0U;
  f->len = 8U;
  uint8_t *d = f->data;
  const uint32_t speed = (uint32_t)(c->v * 3.6 / 0.01 + 0.5);
  switch (m) {
    case M_SPEED: {
      const uint8_t cnt = c->counter[0]++ & 0xFU;
      put_be16(d, speed);
      d[2] = (uint8_t)(0xC0U | (cnt << 2));
      d[3] = (uint8_t)(0xFFU - (uint8_t)(d[0] + d[1] + 3U + cnt));
      break;
    }
    case M_SPEED2:
      d[4] = 3U << 5;
      put_be16(d + 6, speed);
      break;
    case M_YAW: {
      put_be16(d, 32768U);
      put_be16(d + 2, (uint32_t)((c->yaw_rate + 6.5) / 0.0002 + 0.5));
      d[5] = c->counter[1]++;
      d[6] = 0xF0U;
      d[4] = (uint8_t)(0xFFU - (uint8_t)(d[0] + d[1] + d[2] + d[3] + d[5] + 3U + 3U));
      break;
    }
    case M_BRAKE:
      d[0] = (uint8_t)((c->brake ? 2U : 1U) << 4);
      d[1] = c->cruise_engaged ? 5U : 3U;  // 5 active, 3 standby
      break;
    case M_GAS:
      put_be16(d, c->gas ? 200U : 0U);
      break;
    case M_STANDSTILL:
      d[3] = (uint8_t)((c->v > 0.01 ? 2U : 1U) << 3);
      break;
    case CAM_ACC:
      put_be16(d, 5128U);  // inactive acceleration
      put_be16(d + 6, 0U);
      break;
    case CAM_STEER:
      put_be16(d, 1000U << 5);  // no curvature
      break;
    default:
      break;
  }
}

static void integrate(car_t *c, uint64_t now_us) {
  const double dt = (double)(now_us - c->step_us) / 1e6;
  c->step_us = now_us;
  if (now_us - c->cmd_steer_us > COMMAND_HOLD_US) c->cmd_curvature = 0;
  if (now_us - c->cmd_accel_us > COMMAND_HOLD_US) c->cmd_accel = 0;
  double k = dt / 0.2;
  if (k > 1) k = 1;
  c->yaw_rate += (c->cmd_curvature * c->v - c->yaw_rate) * k;
  c->accel += (c->cmd_accel - c->accel) * k;
  c->v += c->accel * dt;
  if (c->v < 0) c->v = 0;
}

void car_step(car_t *c, uint64_t now_us, car_emit_t emit, void *ctx) {
  integrate(c, now_us);
  for (int i = 0; i < M_COUNT; i++) {
    if (now_us < c->due[i]) continue;
    c->due[i] += MSG[i].period_us;
    if (now_us >= c->due[i]) c->due[i] = now_us + MSG[i].period_us;  // no burst after a stall
    gate_frame_t f;
    build(c, i, &f);
    emit(ctx, &f, MSG[i].camera);
  }
}

void car_on_frame(car_t *c, uint64_t now_us, const gate_frame_t *f) {
  if (f->addr == CAR_ADDR_STEER) {
    const uint64_t gap = now_us - c->steer_at_us;
    if (gap > c->steer_gap_max_us) c->steer_gap_max_us = gap;
    c->steer_at_us = now_us;
    c->steer_rx++;
    if (((f->data[4] >> 2) & 7U) != 0U) {
      c->steer_active_rx++;
      c->cmd_curvature = ((double)(get_be16(f->data) >> 5) - 1000.0) / 50000.0;
      c->cmd_steer_us = now_us;
    } else {
      c->cmd_curvature = 0;
    }
  } else if (f->addr == CAR_ADDR_ACC) {
    c->acc_at_us = now_us;
    c->acc_rx++;
    const bool braking = ((f->data[6] >> 6) & 3U) != 0U;
    const uint32_t gas = get_be16(f->data + 6) & 0x3FFU;
    if (braking) c->cmd_accel = (double)(get_be16(f->data) & 0x1FFFU) * 0.0039 - 20.0;
    else if (gas != 0U) c->cmd_accel = gas * 0.01 - 5.0;
    else c->cmd_accel = 0;
    c->cmd_accel_us = now_us;
  }
}

void car_set_cruise(car_t *c, bool on) { c->cruise_engaged = on && !c->brake; }

void car_set_brake(car_t *c, bool on) {
  c->brake = on;
  if (on) c->cruise_engaged = false;
}

void car_mark(car_t *c, uint64_t now_us) {
  c->steer_gap_max_us = 0;
  c->steer_at_us = now_us;
}
