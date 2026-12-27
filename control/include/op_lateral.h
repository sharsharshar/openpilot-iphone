// openpilot 1.0 lateral path: vehicle model, curvature limiting, PID on steering angle, saturation.
#ifndef OP_LATERAL_H
#define OP_LATERAL_H
#include "op_types.h"

typedef struct {
  op_real j, l, af, ar, cf_orig, cr_orig;      // fixed
  op_real cf, cr, sr;                          // updated from the learned parameters
} op_vehicle_model_t;

void op_vm_init(op_vehicle_model_t *vm, const op_car_params_t *cp);
void op_vm_update(op_vehicle_model_t *vm, op_real stiffness_factor, op_real steer_ratio);
op_real op_vm_calc_curvature(const op_vehicle_model_t *vm, op_real steer_wheel_rad, op_real u, op_real roll);
op_real op_vm_steer_from_curvature(const op_vehicle_model_t *vm, op_real curvature, op_real u, op_real roll);

// drive_helpers.clip_curvature
op_real op_clip_curvature(op_real v_ego, op_real prev, op_real next, op_real roll, bool *limited);

typedef struct {
  op_real i, p, f;                             // PID terms. i persists over disengagement, as upstream
  op_real sat_time;
} op_latpid_t;

typedef struct {
  op_real torque, angle_desired_deg;
  bool saturated;
} op_latpid_out_t;

void op_latpid_reset(op_latpid_t *s);          // LatControl.reset: clears the saturation timer only
op_latpid_out_t op_latpid_update(op_latpid_t *s, const op_car_params_t *cp, const op_vehicle_model_t *vm,
                                 bool active, const op_car_state_t *cs, op_real roll, op_real angle_offset_deg,
                                 bool steer_limited_by_safety, op_real desired_curvature, bool curvature_limited);
#endif
