// A simulated Ford with classic CAN (powertrain on bus 0, camera on bus 2), enough for opendbc's Ford safety mode and its
// CarState and CarController. Ford was picked only because it is the simplest to simulate with upstream's own code
// (curvature and acceleration go on the bus as they are). It says nothing about the demo car.
#ifndef CAR_H
#define CAR_H
#include "gate.h"

#define CAR_ADDR_STEER 0x3D3U   // LateralMotionControl
#define CAR_ADDR_ACC 0x186U     // ACCDATA

typedef struct {
  // what the driver and the car do
  double v, yaw_rate, accel;              // m/s, rad/s with the sign the CAN signals use, m/s2
  bool cruise_engaged, brake, gas;
  // what arrived, from anyone
  uint64_t steer_at_us, acc_at_us;        // last LateralMotionControl and ACCDATA
  uint64_t steer_gap_max_us;              // longest time without LateralMotionControl since car_mark
  uint32_t steer_rx, acc_rx, steer_active_rx;
  double cmd_curvature, cmd_accel;        // last active command, else 0
  uint64_t cmd_steer_us, cmd_accel_us;
  // message schedule
  uint64_t step_us, due[24];
  uint8_t counter[2];
} car_t;

// from_camera: the frame comes from the camera, which sits on the other side of the relay.
typedef void (*car_emit_t)(void *ctx, const gate_frame_t *f, bool from_camera);

void car_init(car_t *c, uint64_t now_us);
void car_step(car_t *c, uint64_t now_us, car_emit_t emit, void *ctx);  // call every few ms
void car_on_frame(car_t *c, uint64_t now_us, const gate_frame_t *f);    // a frame that reaches the car's side
void car_set_cruise(car_t *c, bool on);
void car_set_brake(car_t *c, bool on);                                  // braking also ends cruise
void car_mark(car_t *c, uint64_t now_us);                               // restart steer_gap_max_us

#endif
