// Hostile input for the sanitizers: random bytes, wrong lengths, valid checksums on random payloads, NaN and
// huge numbers in every input. Checks the invariants that must hold whatever comes in.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "op_control.h"
#include "vw_mqb.h"

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
  rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
  return (uint32_t)(rng >> 16);
}
static float wild(float typical) {
  switch (rnd() % 40) {
    case 0: return NAN;
    case 1: return INFINITY;
    case 2: return -INFINITY;
    case 3: return 3e38f;
    case 4: return -3e38f;
    case 5: return 0.0f;
    default: return typical * ((float)(int32_t)rnd() / 2147483648.0f);
  }
}

int main(int argc, char **argv) {
  const long steps = argc > 1 ? atol(argv[1]) : 200000;
  static const uint32_t ADDRS[] = {0x09F, 0x086, 0x0B2, 0x106, 0x0FD, 0x120, 0x121, 0x3BE, 0x3DB, 0x3DC, 0x520, 0x30B,
                                   0x366, 0x12B, 0x30C, 0x122, 0x117, 0x30F, 0x126, 0x397, 0x001, 0x7FF};
  const int n_addr = (int)(sizeof(ADDRS) / sizeof(ADDRS[0]));
  long engaged = 0, frames = 0, torque_frames = 0;
  for (int round = 0; round < 8; round++) {
    vw_mqb_t car;
    const vw_mqb_config_t cfg = {round & 1, (round & 2) != 0, (round & 4) != 0, (round % 3) == 0 ? VW_TRANS_MANUAL : VW_TRANS_AUTOMATIC};
    vw_mqb_init(&car, &cfg);
    op_pipeline_t p;
    op_pipeline_init(&p, &vw_mqb_if, &car);
    p.upstream_timing = round % 2 != 0;
    op_inputs_t in;
    op_inputs_init(&in, &vw_mqb_jetta_mk7_params);
    uint8_t counter[32] = {0};
    uint64_t t = 0;
    int last_torque = 0;
    for (long k = 0; k < steps / 8; k++) {
      t += rnd() % 100 == 0 ? rnd() % 2000000000u : 10000000u;
      // mostly a plausible car so that engagement happens, sometimes garbage
      const bool calm = (k / 3000) % 2 == 0;
      for (int i = 0; i < n_addr; i++) {
        if (rnd() % (calm ? 500 : 4) == 0) continue;
        op_can_frame_t f = {0};
        f.addr = ADDRS[i];
        f.bus = (i >= 14 && i <= 17) ? (cfg.gateway_harness ? 2 : 0) : (i == 18 || i == 19) ? 2 : 0;
        f.len = 8;
        if (!calm) {
          for (int b = 0; b < 8; b++) f.data[b] = (uint8_t)rnd();
          if (rnd() % 20 == 0) { f.len = (uint8_t)(rnd() % 9); f.bus = (uint8_t)(rnd() % 4); }
        } else {
          if (f.addr == 0x3DC) f.data[5] = 8;                          // D
          if (f.addr == 0x520) f.data[5] = 3;                          // belt latched
          if (f.addr == 0x120) f.data[3] = (rnd() % 700) ? 3 : 2;      // cruise
          if (f.addr == 0x09F) { f.data[4] = 3; f.data[5] = (uint8_t)(rnd() % 100); }
          if (f.addr == 0x0B2) { for (int b = 1; b < 8; b += 2) f.data[b] = 0x10; }
          if (f.addr == 0x30C) f.data[4] = 0x60;
          if (f.addr == 0x086) f.data[2] = (uint8_t)(rnd() % 200);
        }
        counter[i] = (uint8_t)((counter[i] + 1u) & 15u);
        if (f.addr != 0x0B2 && f.addr != 0x3BE && f.addr != 0x3DB && f.addr != 0x3DC && f.addr != 0x520 && f.addr != 0x30B &&
            f.addr != 0x366 && f.addr != 0x397) {
          f.data[1] = (uint8_t)((f.data[1] & 0xF0u) | counter[i]);
          if (calm || rnd() % 4) f.data[0] = vw_mqb_crc(f.addr, f.data);
        }
        vw_mqb_if.rx(&car, &f, t);
      }
      in.desired_curvature = calm ? 0.01f : wild(1.0f);
      in.steer_ratio = calm ? 15.6f : wild(30.0f);
      in.stiffness_factor = calm ? 1.0f : wild(5.0f);
      in.angle_offset_deg = calm ? 0.0f : wild(20.0f);
      in.roll = calm ? 0.01f : wild(1.0f);
      in.imu_yaw_rate = calm ? 0.0f : wild(5.0f);
      in.imu_accel_x = calm ? 0.0f : wild(5.0f);
      in.vehicle_params_ok = in.model_ok = in.calibration_ok = in.localizer_ok = in.driver_monitoring_ok = calm || rnd() % 2;
      in.gate_controls_allowed = in.allow_auto_resume = true;
      in.imu_ok = rnd() % 2;
      in.take_over_requested = rnd() % 50 == 0;
      in.model_should_stop = rnd() % 2;
      op_can_frame_t tx[8];
      op_control_out_t out;
      op_car_state_t cs;
      const int n = op_pipeline_step(&p, t, &in, tx, 8, &out, &cs);
      assert(n >= 0 && n <= 4);
      assert(isfinite(out.cc.torque) && fabsf(out.cc.torque) <= 1.0f);
      assert(isfinite(out.cc.curvature) && fabsf(out.cc.curvature) <= 0.2f);
      assert(isfinite(p.ctrl.pid.i) && isfinite(p.ctrl.desired_curvature));
      engaged += out.enabled;
      for (int j = 0; j < n; j++) {
        frames++;
        assert(tx[j].len == 8);
        if (tx[j].addr == 0x126) {
          const int mag = tx[j].data[2] | ((tx[j].data[3] & 1) << 8);
          const int tq = (tx[j].data[3] & 0x80) ? -mag : mag;
          assert(mag <= 300);
          // rate limits: up 4, down 10 per frame, except the drop to zero when lateral control stops
          if (tq != 0 && abs(tq) > abs(last_torque)) assert(abs(tq) - abs(last_torque) <= 4 || last_torque * tq < 0);
          if (tq != 0) assert(abs(tq - last_torque) <= 10);
          last_torque = tq;
          torque_frames += tq != 0;
        }
      }
    }
  }
  printf("fuzz: %ld steps, %ld engaged, %ld frames sent, %ld with torque; all invariants held\n",
         steps / 8 * 8, engaged, frames, torque_frames);
  return 0;
}
