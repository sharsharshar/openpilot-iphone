// Flat functions so the Python tests can drive the C code through ctypes without mirroring internal structs.
#include <stdlib.h>
#include <string.h>
#include "op_control.h"
#include "vw_mqb.h"

typedef struct { vw_mqb_t car; op_pipeline_t pipe; } t_ctx;

int t_sizeof_frame(void) { return (int)sizeof(op_can_frame_t); }
int t_sizeof_cs(void) { return (int)sizeof(op_car_state_t); }
int t_sizeof_cc(void) { return (int)sizeof(op_car_control_t); }
int t_sizeof_in(void) { return (int)sizeof(op_inputs_t); }
int t_sizeof_out(void) { return (int)sizeof(op_control_out_t); }
int t_sizeof_cfg(void) { return (int)sizeof(vw_mqb_config_t); }
int t_is_double(void) { return sizeof(op_real) == 8; }

t_ctx *t_new(const vw_mqb_config_t *cfg, int upstream_timing) {
  t_ctx *c = malloc(sizeof(*c));
  vw_mqb_init(&c->car, cfg);
  op_pipeline_init(&c->pipe, &vw_mqb_if, &c->car);
  c->pipe.upstream_timing = upstream_timing != 0;
  return c;
}
void t_free(t_ctx *c) { free(c); }
void t_rx(t_ctx *c, uint32_t addr, int bus, const uint8_t *d, int len, uint64_t t_ns) {
  op_can_frame_t f = {0};
  f.addr = addr;
  f.bus = (uint8_t)bus;
  f.len = (uint8_t)len;
  memcpy(f.data, d, len > 8 ? 8 : (size_t)len);
  vw_mqb_rx(&c->car, &f, t_ns);
}
void t_inputs_default(op_inputs_t *in) { op_inputs_init(in, &vw_mqb_jetta_mk7_params); }
int t_step(t_ctx *c, uint64_t t_ns, const op_inputs_t *in, op_can_frame_t *tx, op_control_out_t *out, op_car_state_t *cs) {
  return op_pipeline_step(&c->pipe, t_ns, in, tx, 8, out, cs);
}
// CarState only, and CarController only with a given car_control
void t_state(t_ctx *c, uint64_t t_ns, op_car_state_t *cs) { vw_mqb_state_update(&c->car, t_ns, cs); }
int t_control(t_ctx *c, const op_car_control_t *cc, op_can_frame_t *tx, float *torque) {
  return vw_mqb_control(&c->car, cc, tx, 8, torque);
}

// lateral path alone, with every input forced
typedef struct { op_control_t c; } t_lat;
t_lat *t_lat_new(void) {
  t_lat *t = malloc(sizeof(*t));
  op_control_init(&t->c, &vw_mqb_jetta_mk7_params);
  return t;
}
void t_lat_step(t_lat *t, int active, float v, float angle, float curvature, float roll, float sr, float stiffness, float offset,
                float unused, int limited_by_safety, int pressed, double *out) {
  (void)unused;
  op_car_state_t cs;
  memset(&cs, 0, sizeof(cs));
  cs.v_ego = v;
  cs.steering_angle_deg = angle;
  cs.steering_pressed = pressed != 0;
  op_control_t *c = &t->c;
  op_vm_update(&c->vm, op_max(stiffness, OP_R(0.1)), op_max(sr, OP_R(0.1)));
  const op_real meas = -op_vm_calc_curvature(&c->vm, ((op_real)angle - (op_real)offset) * OP_DEG_TO_RAD, v, roll);
  if (!active) op_latpid_reset(&c->pid);
  bool limited = false;
  c->desired_curvature = op_clip_curvature(v, c->desired_curvature, active ? (op_real)curvature : meas, roll, &limited);
  const op_latpid_out_t o = op_latpid_update(&c->pid, &vw_mqb_jetta_mk7_params, &c->vm, active != 0, &cs, roll, offset,
                                             limited_by_safety != 0, c->desired_curvature, limited);
  out[0] = meas;
  out[1] = c->desired_curvature;
  out[2] = o.torque;
  out[3] = o.angle_desired_deg;
  out[4] = c->pid.i;
  out[5] = o.saturated;
}
