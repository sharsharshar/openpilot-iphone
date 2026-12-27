// Port of the parts of openpilot v1.0 selfdrived.py, state.py, car_events.py, selfdrived/helpers.py
// (ExcessiveActuationCheck) and controlsd.py that apply to a torque steered car with stock ACC.
#include <string.h>
#include "op_control.h"

#define BIT(e) (1ull << (e))
#define SOFT_DISABLE_FRAMES 300u                 // 3 s
#define MAX_CTRL_SPEED (OP_R(149.0) * OP_R(0.2777777777777778))   // 149 km/h, opendbc interfaces.MAX_CTRL_SPEED
#define ISO_LATERAL_ACCEL OP_R(3.0)
#define MIN_ENGAGE_BUFFER 100u                   // 1 s
#define MIN_EXCESSIVE_COUNT 25u                  // 0.25 s
#define STEER_ALERT_FRAMES 200u                  // the steerSaturated alert stays 2 s

// openpilot events.py: which event types each event carries.
#define ET_ENABLE (BIT(OP_EV_pcmEnable))
#define ET_PRE_ENABLE (BIT(OP_EV_preEnableStandstill))
#define ET_OVERRIDE (BIT(OP_EV_gasPressedOverride) | BIT(OP_EV_steerOverride))
#define ET_USER_DISABLE (BIT(OP_EV_pcmDisable) | BIT(OP_EV_buttonCancel) | BIT(OP_EV_pedalPressed) | BIT(OP_EV_reverseGear) | \
                         BIT(OP_EV_wrongCarMode) | BIT(OP_EV_wrongCruiseMode) | BIT(OP_EV_parkBrake))
#define ET_SOFT_DISABLE (BIT(OP_EV_doorOpen) | BIT(OP_EV_seatbeltNotLatched) | BIT(OP_EV_wrongGear) | BIT(OP_EV_espDisabled) | \
                         BIT(OP_EV_espActive) | BIT(OP_EV_steerTempUnavailable) | BIT(OP_EV_calibrationIncomplete) | \
                         BIT(OP_EV_commIssue) | BIT(OP_EV_posenetInvalid) | BIT(OP_EV_paramsdTemporaryError) | \
                         BIT(OP_EV_excessiveActuation))
#define ET_IMMEDIATE_DISABLE (BIT(OP_EV_accFaulted) | BIT(OP_EV_steerUnavailable) | BIT(OP_EV_canError) | \
                              BIT(OP_EV_canBusMissing) | BIT(OP_EV_controlsMismatch) | BIT(OP_EV_relayMalfunction))
#define ET_NO_ENTRY (BIT(OP_EV_buttonCancel) | BIT(OP_EV_pedalPressed) | BIT(OP_EV_doorOpen) | BIT(OP_EV_seatbeltNotLatched) | \
                     BIT(OP_EV_wrongGear) | BIT(OP_EV_reverseGear) | BIT(OP_EV_wrongCarMode) | BIT(OP_EV_espDisabled) | \
                     BIT(OP_EV_espActive) | BIT(OP_EV_stockAeb) | BIT(OP_EV_speedTooHigh) | BIT(OP_EV_wrongCruiseMode) | \
                     BIT(OP_EV_parkBrake) | BIT(OP_EV_accFaulted) | BIT(OP_EV_steerUnavailable) | \
                     BIT(OP_EV_steerTempUnavailable) | BIT(OP_EV_calibrationIncomplete) | BIT(OP_EV_tooDistracted) | \
                     BIT(OP_EV_canError) | BIT(OP_EV_canBusMissing) | BIT(OP_EV_commIssue) | BIT(OP_EV_controlsMismatch) | \
                     BIT(OP_EV_relayMalfunction) | BIT(OP_EV_posenetInvalid) | BIT(OP_EV_paramsdTemporaryError) | \
                     BIT(OP_EV_excessiveActuation))

void op_inputs_init(op_inputs_t *in, const op_car_params_t *cp) {
  memset(in, 0, sizeof(*in));
  in->steer_ratio = cp->steer_ratio;
  in->stiffness_factor = 1.0f;
}

void op_control_init(op_control_t *c, const op_car_params_t *cp) {
  memset(c, 0, sizeof(*c));
  c->silent_steer_warning = true;
  op_vm_init(&c->vm, cp);
}

static uint64_t car_events(op_control_t *c, const op_car_params_t *cp, const op_car_state_t *cs) {
  uint64_t e = 0;
  if (cs->door_open) e |= BIT(OP_EV_doorOpen);
  if (cs->seatbelt_unlatched) e |= BIT(OP_EV_seatbeltNotLatched);
  if (cs->gear != OP_GEAR_DRIVE && !(cp->drivable_gears & (1u << cs->gear))) e |= BIT(OP_EV_wrongGear);
  if (cs->gear == OP_GEAR_REVERSE) e |= BIT(OP_EV_reverseGear);
  if (!cs->cruise_available) e |= BIT(OP_EV_wrongCarMode);
  if (cs->esp_disabled) e |= BIT(OP_EV_espDisabled);
  if (cs->esp_active) e |= BIT(OP_EV_espActive);
  if (cs->stock_fcw) e |= BIT(OP_EV_stockFcw);
  if (cs->stock_aeb) e |= BIT(OP_EV_stockAeb);
  if ((op_real)cs->v_ego > MAX_CTRL_SPEED) e |= BIT(OP_EV_speedTooHigh);
  if (cs->cruise_non_adaptive) e |= BIT(OP_EV_wrongCruiseMode);
  if (cs->parking_brake) e |= BIT(OP_EV_parkBrake);
  if (cs->acc_faulted) e |= BIT(OP_EV_accFaulted);
  if (cs->steering_pressed) e |= BIT(OP_EV_steerOverride);
  if (cs->brake_pressed && cs->standstill) e |= BIT(OP_EV_preEnableStandstill);
  if (cs->gas_pressed) e |= BIT(OP_EV_gasPressedOverride);
  if (cs->cancel_button_event) e |= BIT(OP_EV_buttonCancel);

  c->steering_unpressed = cs->steering_pressed ? 0 : c->steering_unpressed + 1;
  if (cs->steer_fault_temporary) {
    if (cs->steering_pressed && (!c->prev_steer_fault_temporary || c->no_steer_warning)) {
      c->no_steer_warning = true;
    } else {
      c->no_steer_warning = false;
      if (c->silent_steer_warning || cs->standstill || c->steering_unpressed < 150u) {
        c->silent_steer_warning = true;
        e |= BIT(OP_EV_steerTempUnavailableSilent);
      } else {
        e |= BIT(OP_EV_steerTempUnavailable);
      }
    }
  } else {
    c->no_steer_warning = false;
    c->silent_steer_warning = false;
  }
  if (cs->steer_fault_permanent) e |= BIT(OP_EV_steerUnavailable);

  // stock ACC: engagement follows the car's cruise state
  if (cs->cruise_enabled && !c->prev_cruise_enabled) {
    e |= BIT(OP_EV_pcmEnable);
  } else if (!cs->cruise_enabled) {
    e |= BIT(OP_EV_pcmDisable);
  }
  return e;
}

static bool excessive_actuation(op_control_t *c, const op_inputs_t *in, const op_car_state_t *cs) {
  if (!in->imu_ok) return false;                 // upstream skips the check until it has a pose
  const op_real roll_lat = (op_real)sin((double)(op_real)in->roll) * OP_GRAVITY;
  const op_real v = cs->v_ego;
  const op_real compensated = (v * (op_real)in->imu_yaw_rate) - roll_lat;
  const op_real steering = (v * v * c->curvature) - roll_lat;
  const bool agrees = compensated * steering > 0 && op_fabs(steering) > ISO_LATERAL_ACCEL;
  c->lat_engaged_counter = (c->lat_active_prev && !cs->steering_pressed && in->vehicle_params_ok) ? c->lat_engaged_counter + 1 : 0;
  bool excessive = c->lat_engaged_counter > MIN_ENGAGE_BUFFER &&
                   op_fabs(compensated) > ISO_LATERAL_ACCEL * 2 && agrees;
  const bool imu_plausible = op_fabs((op_real)cs->a_ego - (op_real)in->imu_accel_x) < 2;
  c->excessive_counter = (imu_plausible && excessive) ? c->excessive_counter + 1 : 0;
  return c->excessive_counter > MIN_EXCESSIVE_COUNT;
}

// Stricter than upstream, which only checks the outputs: a number that is not finite never enters the
// controller's state. It is replaced and the matching "ok" flag is dropped.
static op_inputs_t sanitize(const op_control_t *c, const op_car_params_t *cp, const op_inputs_t *in) {
  op_inputs_t s = *in;
  if (!isfinite(s.desired_curvature)) { s.desired_curvature = (float)c->desired_curvature; s.model_ok = false; }
  if (!isfinite(s.steer_ratio) || !isfinite(s.stiffness_factor) || !isfinite(s.angle_offset_deg) || !isfinite(s.roll)) {
    s.steer_ratio = cp->steer_ratio;
    s.stiffness_factor = 1.0f;
    s.angle_offset_deg = 0.0f;
    s.roll = 0.0f;
    s.vehicle_params_ok = false;
  }
  if (!isfinite(s.imu_yaw_rate) || !isfinite(s.imu_accel_x)) { s.imu_yaw_rate = s.imu_accel_x = 0.0f; s.imu_ok = false; }
  return s;
}

static void state_machine(op_control_t *c, uint64_t e) {
  if (c->soft_disable_timer > 0) c->soft_disable_timer--;
  if (c->state != OP_STATE_disabled) {
    if (e & (ET_IMMEDIATE_DISABLE | ET_USER_DISABLE)) {
      c->state = OP_STATE_disabled;
    } else if (c->state == OP_STATE_enabled) {
      if (e & ET_SOFT_DISABLE) {
        c->state = OP_STATE_softDisabling;
        c->soft_disable_timer = SOFT_DISABLE_FRAMES;
      } else if (e & ET_OVERRIDE) {
        c->state = OP_STATE_overriding;
      }
    } else if (c->state == OP_STATE_softDisabling) {
      if (!(e & ET_SOFT_DISABLE)) c->state = OP_STATE_enabled;
      else if (c->soft_disable_timer == 0) c->state = OP_STATE_disabled;
    } else if (c->state == OP_STATE_preEnabled) {
      if (!(e & ET_PRE_ENABLE)) c->state = OP_STATE_enabled;
    } else {  // overriding
      if (e & ET_SOFT_DISABLE) {
        c->state = OP_STATE_softDisabling;
        c->soft_disable_timer = SOFT_DISABLE_FRAMES;
      } else if (!(e & ET_OVERRIDE)) {
        c->state = OP_STATE_enabled;
      }
    }
  } else if ((e & ET_ENABLE) && !(e & ET_NO_ENTRY)) {
    if (e & ET_PRE_ENABLE) c->state = OP_STATE_preEnabled;
    else if (e & ET_OVERRIDE) c->state = OP_STATE_overriding;
    else c->state = OP_STATE_enabled;
  }
}

void op_control_update(op_control_t *c, const op_car_params_t *cp, const op_inputs_t *in,
                       const op_car_state_t *cs, op_control_out_t *out) {
  const op_inputs_t clean = sanitize(c, cp, in);
  in = &clean;
  memset(out, 0, sizeof(*out));
  const uint32_t frame = c->frame++;           // selfdrived's sm.frame
  const bool was_enabled = c->state != OP_STATE_disabled;

  // ---- events (selfdrived.py) ----
  if (!was_enabled) c->mismatch_counter = 0;
  if (was_enabled && !in->gate_controls_allowed) c->mismatch_counter++;

  uint64_t e = 0;
  if (!in->driver_monitoring_ok) e |= BIT(OP_EV_tooDistracted);
  if (cs->can_valid) {
    e |= car_events(c, cp, cs);
    if ((cs->gas_pressed && !c->prev_gas && in->disengage_on_accelerator) ||
        (cs->brake_pressed && (!c->prev_brake || !cs->standstill))) {
      e |= BIT(OP_EV_pedalPressed);
    }
  }
  if (!in->calibration_ok) e |= BIT(OP_EV_calibrationIncomplete);
  if (in->left_lane_depart || in->right_lane_depart) e |= BIT(OP_EV_ldw);
  if (excessive_actuation(c, in, cs)) c->excessive_actuation = true;    // latched
  if (c->excessive_actuation) e |= BIT(OP_EV_excessiveActuation);
  if (in->gate_rx_invalid || c->mismatch_counter >= 200u) e |= BIT(OP_EV_controlsMismatch);
  if (in->relay_malfunction) e |= BIT(OP_EV_relayMalfunction);
  const uint64_t before_can = e;
  if (cs->can_timeout) e |= BIT(OP_EV_canBusMissing);
  else if (!cs->can_valid) e |= BIT(OP_EV_canError);
  // upstream adds commIssue only when no more specific system error explains it
  const bool disabling = (e & ET_NO_ENTRY) && (e & (ET_SOFT_DISABLE | ET_IMMEDIATE_DISABLE));
  if (!in->model_ok && (!disabling || e == before_can)) e |= BIT(OP_EV_commIssue);
  if (!in->localizer_ok) e |= BIT(OP_EV_posenetInvalid);
  if (!in->vehicle_params_ok && in->calibration_ok) e |= BIT(OP_EV_paramsdTemporaryError);

  c->cruise_mismatch_counter = (cs->cruise_enabled && !was_enabled) ? c->cruise_mismatch_counter + 1 : 0;
  if (c->cruise_mismatch_counter > 600u) e |= BIT(OP_EV_cruiseMismatch);

  if (cs->steering_pressed) c->last_steering_pressed_frame = frame;
  const bool recent_press = frame - c->last_steering_pressed_frame < 200u;
  if (c->lat_active_prev && !recent_press) {
    const op_real speed = op_max(cs->v_ego, OP_R(0.3));
    const op_real actual = (float)c->curvature * (speed * speed);
    const op_real desired = (op_real)in->desired_curvature * (speed * speed);
    const bool undershooting = op_fabs(desired) / op_fabs(OP_R(1e-3) + actual) > OP_R(1.2);
    if (undershooting && op_fabs(desired) > OP_R(1.0) && c->lat_saturated_prev) e |= BIT(OP_EV_steerSaturated);
  }

  state_machine(c, e);
  const bool enabled = c->state != OP_STATE_disabled;
  const bool active = enabled && c->state != OP_STATE_preEnabled;

  // ---- controls (controlsd.py) ----
  const op_real stiffness = op_max(in->stiffness_factor, OP_R(0.1));
  op_vm_update(&c->vm, stiffness, op_max(in->steer_ratio, OP_R(0.1)));
  const op_real angle_rad = ((op_real)cs->steering_angle_deg - (op_real)in->angle_offset_deg) * OP_DEG_TO_RAD;
  c->curvature = -op_vm_calc_curvature(&c->vm, angle_rad, cs->v_ego, in->roll);

  const bool standstill = op_fabs(cs->v_ego) <= op_max(cp->min_steer_speed, OP_R(0.3)) || cs->standstill;
  op_car_control_t *cc = &out->cc;
  cc->enabled = enabled;
  cc->lat_active = active && !cs->steer_fault_temporary && !cs->steer_fault_permanent && !standstill;
  if (!cc->lat_active) op_latpid_reset(&c->pid);

  // reset the desired curvature to the current one while inactive, so that engaging does not jump
  const op_real wanted = cc->lat_active ? (op_real)in->desired_curvature : c->curvature;
  bool limited = false;
  op_real next = op_clip_curvature(cs->v_ego, c->desired_curvature, wanted, in->roll, &limited);
  if (op_isfinite(next)) c->desired_curvature = next;
  cc->curvature = (float)c->desired_curvature;

  const op_latpid_out_t lat = op_latpid_update(&c->pid, cp, &c->vm, cc->lat_active, cs, in->roll, in->angle_offset_deg,
                                               c->steer_limited_by_safety, c->desired_curvature, limited);
  cc->torque = (float)lat.torque;
  cc->steering_angle_desired_deg = (float)lat.angle_desired_deg;
  if (!op_isfinite(cc->torque)) { cc->torque = 0; c->pid.i = 0; }
  if (!op_isfinite(cc->curvature)) cc->curvature = 0;

  cc->cancel = cs->cruise_enabled && !enabled;
  cc->resume = enabled && cs->cruise_standstill && !in->model_should_stop && in->allow_auto_resume;

  if (e & BIT(OP_EV_steerSaturated)) c->steer_alert_hold = STEER_ALERT_FRAMES;
  else if (c->steer_alert_hold) c->steer_alert_hold--;
  cc->steer_required = c->steer_alert_hold > 0 || c->state == OP_STATE_softDisabling || in->take_over_requested ||
                       (was_enabled && (e & ET_IMMEDIATE_DISABLE)) || (e & BIT(OP_EV_ldw));
  cc->left_lane_visible = true;
  cc->right_lane_visible = true;
  cc->left_lane_depart = in->left_lane_depart;
  cc->right_lane_depart = in->right_lane_depart;

  out->state = c->state;
  out->enabled = enabled;
  out->active = active;
  out->curvature_limited = limited;
  out->saturated = lat.saturated;
  out->events = e;

  c->prev_gas = cs->gas_pressed;
  c->prev_brake = cs->brake_pressed;
  c->prev_steer_fault_temporary = cs->steer_fault_temporary;
  c->prev_cruise_enabled = cs->cruise_enabled;
  c->lat_active_prev = cc->lat_active;
  c->lat_saturated_prev = cc->lat_active && lat.saturated;
}

void op_control_feedback(op_control_t *c, const op_car_control_t *cc, bool active, float torque_out) {
  if (active) c->steer_limited_by_safety = op_fabs((op_real)cc->torque - (op_real)torque_out) > OP_R(1e-2);
}

void op_pipeline_init(op_pipeline_t *p, const op_car_if_t *iface, void *car) {
  memset(p, 0, sizeof(*p));
  p->iface = iface;
  p->car = car;
  op_control_init(&p->ctrl, iface->params(car));
}

int op_pipeline_step(op_pipeline_t *p, uint64_t t_ns, const op_inputs_t *in, op_can_frame_t *tx, int max,
                     op_control_out_t *out, op_car_state_t *cs_out) {
  op_car_state_t cs;
  p->iface->state_update(p->car, t_ns, &cs);
  const float published = p->last_torque_out;
  int n = 0;
  if (p->upstream_timing) n = p->iface->control(p->car, &p->pending, tx, max, &p->last_torque_out);
  op_control_update(&p->ctrl, p->iface->params(p->car), in, &cs, out);
  op_control_feedback(&p->ctrl, &out->cc, out->active, published);
  if (p->upstream_timing) p->pending = out->cc;
  else n = p->iface->control(p->car, &out->cc, tx, max, &p->last_torque_out);
  if (cs_out) *cs_out = cs;
  return n;
}
