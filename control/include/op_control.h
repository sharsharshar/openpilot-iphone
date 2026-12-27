// The whole step for one 10 ms period: CAN frames in, engagement, lateral control, CAN frames out.
//
// Stock ACC only: the car controls speed, this code only steers, cancels and resumes. desired_accel from
// the model is not an input here on purpose.
#ifndef OP_CONTROL_H
#define OP_CONTROL_H
#include "op_lateral.h"
#include "op_types.h"

// Names follow openpilot's EventName. Bit (1 << name) in op_control_out_t.events.
typedef enum {
  OP_EV_pcmEnable, OP_EV_pcmDisable, OP_EV_buttonCancel, OP_EV_pedalPressed, OP_EV_preEnableStandstill,
  OP_EV_gasPressedOverride, OP_EV_steerOverride, OP_EV_doorOpen, OP_EV_seatbeltNotLatched, OP_EV_wrongGear,
  OP_EV_reverseGear, OP_EV_wrongCarMode, OP_EV_espDisabled, OP_EV_espActive, OP_EV_stockFcw, OP_EV_stockAeb,
  OP_EV_speedTooHigh, OP_EV_wrongCruiseMode, OP_EV_parkBrake, OP_EV_accFaulted, OP_EV_steerUnavailable,
  OP_EV_steerTempUnavailable, OP_EV_steerTempUnavailableSilent, OP_EV_calibrationIncomplete, OP_EV_tooDistracted,
  OP_EV_canError, OP_EV_canBusMissing, OP_EV_commIssue, OP_EV_controlsMismatch, OP_EV_relayMalfunction,
  OP_EV_posenetInvalid, OP_EV_paramsdTemporaryError, OP_EV_excessiveActuation, OP_EV_steerSaturated,
  OP_EV_cruiseMismatch, OP_EV_ldw,
  OP_EV_COUNT
} op_event_t;

typedef enum { OP_STATE_disabled, OP_STATE_preEnabled, OP_STATE_enabled, OP_STATE_softDisabling, OP_STATE_overriding } op_state_t;

// Everything that does not come from the car's CAN bus. All *_ok fields false means "do not engage".
typedef struct {
  float desired_curvature;            // model action, 1/m, positive as openpilot's (negated internally by the car path)
  bool model_should_stop;             // model wants to stay stopped
  bool allow_auto_resume;             // false: never press resume by itself

  float steer_ratio, stiffness_factor, angle_offset_deg, roll;   // openpilot's vehicleParameters (paramsd)
  bool vehicle_params_ok;

  bool model_ok;                      // model output is fresh and valid (else commIssue)
  bool calibration_ok;                // camera extrinsics calibrated
  bool localizer_ok;                  // pose estimate healthy (posenetOK)
  bool driver_monitoring_ok;          // false: tooDistracted, no entry
  bool take_over_requested;           // driver monitoring alert level two or three

  bool gate_controls_allowed;         // the safety gate's controls_allowed
  bool gate_rx_invalid;               // the gate's rx_checks_invalid
  bool relay_malfunction;

  bool left_lane_depart, right_lane_depart;

  float imu_yaw_rate, imu_accel_x;    // calibrated car frame, for the excessive actuation check
  bool imu_ok;
  bool disengage_on_accelerator;      // openpilot's toggle, default off
} op_inputs_t;

typedef struct {
  op_state_t state;
  uint32_t soft_disable_timer;
  uint32_t mismatch_counter, cruise_mismatch_counter, steering_unpressed, frame, last_steering_pressed_frame;
  uint32_t lat_engaged_counter, excessive_counter, steer_alert_hold;
  bool silent_steer_warning, no_steer_warning, excessive_actuation;
  bool prev_gas, prev_brake, prev_steer_fault_temporary, prev_cruise_enabled;
  // controlsd
  op_vehicle_model_t vm;
  op_latpid_t pid;
  op_real desired_curvature, curvature;
  bool steer_limited_by_safety;
  bool lat_active_prev, lat_saturated_prev;
} op_control_t;

typedef struct {
  op_car_control_t cc;
  op_state_t state;
  bool enabled, active, curvature_limited, saturated;
  uint64_t events;                    // bit (1ull << op_event_t)
} op_control_out_t;

void op_inputs_init(op_inputs_t *in, const op_car_params_t *cp);    // defaults, everything "not ok"
void op_control_init(op_control_t *c, const op_car_params_t *cp);

// selfdrived + controlsd for one period.
void op_control_update(op_control_t *c, const op_car_params_t *cp, const op_inputs_t *in,
                       const op_car_state_t *cs, op_control_out_t *out);
// controlsd publish(): tell the controller what the car path really sent, to freeze the integrator when limited.
void op_control_feedback(op_control_t *c, const op_car_control_t *cc, bool active, float torque_out);

// ---- everything wired together for one car ----
typedef struct {
  const op_car_if_t *iface;
  void *car;
  op_control_t ctrl;
  op_car_control_t pending;           // only used with upstream_timing
  float last_torque_out;
  // false (default): frames are made from this period's decision (10 ms less delay).
  // true: as openpilot's processes, frames are made from the previous period's decision.
  bool upstream_timing;
} op_pipeline_t;

void op_pipeline_init(op_pipeline_t *p, const op_car_if_t *iface, void *car);
// Call p->iface->rx for every received frame first. Returns the number of frames to send.
int op_pipeline_step(op_pipeline_t *p, uint64_t t_ns, const op_inputs_t *in, op_can_frame_t *tx, int max,
                     op_control_out_t *out, op_car_state_t *cs_out);
#endif
