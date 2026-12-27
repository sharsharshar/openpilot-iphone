// Port of opendbc/car/vehicle_model.py, openpilot selfdrive/controls/lib/{drive_helpers,latcontrol,latcontrol_pid}.py
// and common/pid.py, at openpilot v1.0 (opendbc 66b4002). Operation order follows the Python, so that the
// -DOP_DOUBLE build gives the same numbers.
#include "op_lateral.h"

#define MIN_SPEED OP_R(1.0)
#define MAX_CURVATURE OP_R(0.2)
#define MAX_LATERAL_JERK OP_R(5.0)
#define MAX_LATERAL_ACCEL_NO_ROLL OP_R(3.0)

void op_vm_init(op_vehicle_model_t *vm, const op_car_params_t *cp) {
  vm->j = cp->rotational_inertia_per_mass;
  vm->l = cp->wheelbase;
  vm->af = cp->center_to_front;
  vm->ar = (op_real)cp->wheelbase - (op_real)cp->center_to_front;
  vm->cf_orig = cp->tire_stiffness_front_per_mass;
  vm->cr_orig = cp->tire_stiffness_rear_per_mass;
  op_vm_update(vm, OP_R(1.0), cp->steer_ratio);
}

void op_vm_update(op_vehicle_model_t *vm, op_real stiffness_factor, op_real steer_ratio) {
  vm->cf = stiffness_factor * vm->cf_orig;
  vm->cr = stiffness_factor * vm->cr_orig;
  vm->sr = steer_ratio;
}

static op_real slip_factor(const op_vehicle_model_t *vm) {
  return (vm->cf * vm->af - vm->cr * vm->ar) / (vm->l * vm->l * vm->cf * vm->cr);
}

static op_real curvature_factor(const op_vehicle_model_t *vm, op_real u) {
  op_real sf = slip_factor(vm);
  return OP_R(1.0) / (OP_R(1.0) - sf * (u * u)) / vm->l;
}

static op_real roll_compensation(const op_vehicle_model_t *vm, op_real roll, op_real u) {
  op_real sf = slip_factor(vm);
  if (op_fabs(sf) < OP_R(1e-6)) return 0;
  return (OP_GRAVITY * roll) / ((OP_R(1.0) / sf) - u * u);
}

op_real op_vm_calc_curvature(const op_vehicle_model_t *vm, op_real sa, op_real u, op_real roll) {
  return (curvature_factor(vm, u) * sa / vm->sr) + roll_compensation(vm, roll, u);
}

op_real op_vm_steer_from_curvature(const op_vehicle_model_t *vm, op_real curv, op_real u, op_real roll) {
  return (curv - roll_compensation(vm, roll, u)) * vm->sr * OP_R(1.0) / curvature_factor(vm, u);
}

static op_real clamp_flag(op_real v, op_real lo, op_real hi, bool *limited) {
  op_real c = op_clip(v, lo, hi);
  if (c != v) *limited = true;
  return c;
}

op_real op_clip_curvature(op_real v_ego, op_real prev, op_real next, op_real roll, bool *limited) {
  v_ego = op_max(v_ego, MIN_SPEED);
  op_real max_rate = MAX_LATERAL_JERK / (v_ego * v_ego);
  next = op_clip(next, prev - max_rate * OP_DT_CTRL, prev + max_rate * OP_DT_CTRL);

  op_real roll_comp = roll * OP_GRAVITY;
  op_real max_accel = MAX_LATERAL_ACCEL_NO_ROLL + roll_comp;
  op_real min_accel = -MAX_LATERAL_ACCEL_NO_ROLL + roll_comp;
  *limited = false;
  next = clamp_flag(next, min_accel / (v_ego * v_ego), max_accel / (v_ego * v_ego), limited);
  return clamp_flag(next, -MAX_CURVATURE, MAX_CURVATURE, limited);
}

void op_latpid_reset(op_latpid_t *s) { s->sat_time = 0; }

op_latpid_out_t op_latpid_update(op_latpid_t *s, const op_car_params_t *cp, const op_vehicle_model_t *vm,
                                 bool active, const op_car_state_t *cs, op_real roll, op_real angle_offset_deg,
                                 bool steer_limited_by_safety, op_real desired_curvature, bool curvature_limited) {
  op_latpid_out_t out = {0, 0, false};
  const op_real v = cs->v_ego;
  const op_real no_offset = op_vm_steer_from_curvature(vm, -desired_curvature, v, roll) * OP_RAD_TO_DEG;
  out.angle_desired_deg = no_offset + angle_offset_deg;
  const op_real error = out.angle_desired_deg - (op_real)cs->steering_angle_deg;
  if (!active) return out;

  const op_real ff = (op_real)cp->pid_kf * (no_offset * (v * v));
  const bool freeze = steer_limited_by_safety || cs->steering_pressed || v < OP_R(5.0);
  const op_real pos = OP_R(1.0), neg = OP_R(-1.0);

  s->p = (op_real)cp->pid_kp * error;
  s->f = ff;
  if (!freeze) {
    op_real i = s->i + (op_real)cp->pid_ki * OP_R(0.01) * error;
    // no windup while already clipping
    op_real test = s->p + i + s->f;
    op_real upper = test > pos ? s->i : pos;
    op_real lower = test < neg ? s->i : neg;
    s->i = op_clip(i, lower, upper);
  }
  out.torque = op_clip(s->p + s->i + s->f, neg, pos);

  // LatControl._check_saturation
  const bool sat = OP_R(1.0) - op_fabs(out.torque) < OP_R(1e-3);
  if ((sat || curvature_limited) && v > OP_R(10.0) && !steer_limited_by_safety && !cs->steering_pressed) {
    s->sat_time += OP_DT_CTRL;
  } else {
    s->sat_time -= OP_DT_CTRL;
  }
  s->sat_time = op_clip(s->sat_time, 0, cp->steer_limit_timer);
  out.saturated = s->sat_time > ((op_real)cp->steer_limit_timer - OP_R(1e-3));
  return out;
}
