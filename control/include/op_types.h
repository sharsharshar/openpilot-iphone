// Car independent types for the step between the driving model and CAN frames.
// Portable C11: no allocation, no OS calls, one caller at a time.
//
// op_real is the type of internal state and arithmetic. The default is float (single precision FPU friendly).
// Build with -DOP_DOUBLE to use double: that build reproduces openpilot's Python arithmetic and is what
// the exact differential test uses.
//
// Struct fields are float even in the double build, because openpilot passes them as capnp Float32.
#ifndef OP_TYPES_H
#define OP_TYPES_H
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef OP_DOUBLE
typedef double op_real;
#define OP_R(x) (x)
#define op_fabs fabs
#define op_isfinite isfinite
#else
typedef float op_real;
#define OP_R(x) ((float)(x))
#define op_fabs fabsf
#define op_isfinite isfinite
#endif

#define OP_DT_CTRL OP_R(0.01)                  // control loop period, s. Every op_*_step below is one such period.
#define OP_GRAVITY OP_R(9.81)
#define OP_DEG_TO_RAD OP_R(0.017453292519943295)
#define OP_RAD_TO_DEG OP_R(57.29577951308232)

static inline op_real op_min(op_real a, op_real b) { return b < a ? b : a; }
static inline op_real op_max(op_real a, op_real b) { return b > a ? b : a; }
static inline op_real op_clip(op_real v, op_real lo, op_real hi) { return op_min(op_max(v, lo), hi); }

typedef struct {
  uint32_t addr;
  uint8_t bus, len;
  uint8_t data[8];                             // classic CAN only
} op_can_frame_t;

typedef enum {
  OP_GEAR_UNKNOWN = 0, OP_GEAR_PARK, OP_GEAR_DRIVE, OP_GEAR_NEUTRAL, OP_GEAR_REVERSE,
  OP_GEAR_SPORT, OP_GEAR_LOW, OP_GEAR_BRAKE, OP_GEAR_ECO, OP_GEAR_MANUMATIC,
} op_gear_t;

typedef struct {
  float v_ego_raw, v_ego, a_ego;
  float steering_angle_deg, steering_rate_deg;
  float steering_torque;                       // driver torque, car units (VW MQB: 0.01 Nm)
  float cruise_speed;                          // stock ACC set speed, m/s. 0 = none
  bool standstill, steering_pressed, steer_fault_temporary, steer_fault_permanent;
  bool gas_pressed, brake_pressed, parking_brake, door_open, seatbelt_unlatched;
  bool esp_active, esp_disabled, stock_fcw, stock_aeb, car_faulted_non_critical;
  bool cruise_available, cruise_enabled, cruise_standstill, cruise_non_adaptive, acc_faulted;
  bool left_blinker, right_blinker, left_blindspot, right_blindspot;
  bool cancel_button_event;                    // the cancel button changed state in this step (press or release)
  op_gear_t gear;
  bool can_valid, can_timeout;
} op_car_state_t;

typedef struct {
  bool enabled, lat_active, cancel, resume;
  float torque;                                // -1..1 of the car's maximum assist torque, positive = left
  float curvature;                             // limited desired curvature, 1/m
  float steering_angle_desired_deg;
  bool steer_required;                         // show "take over steering"
  bool left_lane_visible, right_lane_visible, left_lane_depart, right_lane_depart;
} op_car_control_t;

// The numbers of one car that openpilot's CarParams carries and the lateral path uses.
typedef struct {
  float wheelbase, steer_ratio, center_to_front, rotational_inertia_per_mass;
  float tire_stiffness_front_per_mass, tire_stiffness_rear_per_mass;
  float min_steer_speed, steer_actuator_delay, steer_limit_timer;
  float pid_kp, pid_ki, pid_kf;                // MQB: speed independent PID on steering angle
  uint32_t drivable_gears;                     // bit (1 << op_gear_t)
} op_car_params_t;

// What a car has to provide. Everything car specific is behind this.
typedef struct {
  const op_car_params_t *(*params)(const void *car);
  void (*rx)(void *car, const op_can_frame_t *f, uint64_t t_ns);             // every received frame
  void (*state_update)(void *car, uint64_t t_ns, op_car_state_t *out);       // once per 10 ms
  // Once per 10 ms, after state_update. Returns the number of frames written to out (at most max).
  // *torque_out is the torque really commanded after the car's limits, -1..1.
  int (*control)(void *car, const op_car_control_t *cc, op_can_frame_t *out, int max, float *torque_out);
} op_car_if_t;

#endif
