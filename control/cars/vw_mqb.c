// Port of opendbc/car/volkswagen/{carstate,carcontroller,mqbcan,values,interface}.py and the parts of
// opendbc/can/parser.py, interfaces.py and lateral.py they use (opendbc 66b4002, pinned by openpilot v1.0).
// Signal positions are from opendbc/dbc/vw_mqb.dbc. All signals used here are little endian.
#include <string.h>
#include "vw_mqb.h"

#define KPH_TO_MS OP_R(0.2777777777777778)

// ---------------- parameters ----------------
// CarParams of VOLKSWAGEN_JETTA_MK7 as opendbc computes and stores them (float32).
const op_car_params_t vw_mqb_jetta_mk7_params = {
  .wheelbase = 2.71f, .steer_ratio = 15.6f, .center_to_front = 1.2195000648498535f,
  .rotational_inertia_per_mass = 1.722676396369934f,
  .tire_stiffness_front_per_mass = 120.47708129882812f, .tire_stiffness_rear_per_mass = 155.822509765625f,
  .min_steer_speed = 0.4f, .steer_actuator_delay = 0.1f, .steer_limit_timer = 0.4f,
  .pid_kp = 0.6f, .pid_ki = 0.2f, .pid_kf = 0.00006f,
  .drivable_gears = (1u << OP_GEAR_DRIVE) | (1u << OP_GEAR_ECO) | (1u << OP_GEAR_SPORT) | (1u << OP_GEAR_MANUMATIC),
};

#define STEER_STEP 2u
#define LDW_STEP 10u
#define STEER_MAX 300
#define STEER_DELTA_UP 4
#define STEER_DELTA_DOWN 10
#define STEER_DRIVER_ALLOWANCE 80
#define STEER_DRIVER_MULTIPLIER 3
#define STEER_DRIVER_FACTOR 1
#define STUCK_TORQUE_FRAMES 95u     // 1.9 s at 50 Hz

#define LDW_TEXT_TAKE_OVER 8u

// ---------------- messages ----------------
typedef struct { uint32_t addr; uint8_t bus; bool checksum, counter; uint8_t freq_hz; } msg_def_t;
// freq_hz 0: openpilot learns the rate from the traffic and times out after 10 periods.
static const msg_def_t MSGS[VW_RX_COUNT] = {
  [VW_RX_LH_EPS_03] = {0x09F, 0, true, true, 0},   [VW_RX_LWI_01] = {0x086, 0, true, true, 0},
  [VW_RX_ESP_19] = {0x0B2, 0, false, false, 0},    [VW_RX_ESP_05] = {0x106, 0, true, true, 0},
  [VW_RX_ESP_21] = {0x0FD, 0, true, true, 0},      [VW_RX_TSK_06] = {0x120, 0, true, true, 0},
  [VW_RX_MOTOR_20] = {0x121, 0, true, true, 0},    [VW_RX_MOTOR_14] = {0x3BE, 0, false, false, 0},
  [VW_RX_GATEWAY_72] = {0x3DB, 0, false, false, 0}, [VW_RX_GATEWAY_73] = {0x3DC, 0, false, false, 0},
  [VW_RX_AIRBAG_02] = {0x520, 0, false, false, 0}, [VW_RX_KOMBI_01] = {0x30B, 0, false, false, 0},
  [VW_RX_BLINKMODI_02] = {0x366, 0, false, false, 1}, [VW_RX_GRA_ACC_01] = {0x12B, 0, true, true, 0},
  [VW_RX_ACC_02] = {0x30C, 2, true, true, 0},      [VW_RX_ACC_06] = {0x122, 2, true, true, 0},
  [VW_RX_ACC_10] = {0x117, 2, true, true, 0},      [VW_RX_SWA_01] = {0x30F, 2, true, true, 0},
  [VW_RX_HCA_01] = {0x126, 2, true, true, 1},      [VW_RX_LDW_02] = {0x397, 2, false, false, 0},
};

// ---------------- bits ----------------
static uint32_t get_bits(const uint8_t *d, unsigned start, unsigned len) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; i--) v = (v << 8) | d[i];
  return (uint32_t)((v >> start) & ((1ull << len) - 1ull));
}

static void set_bits(uint8_t *d, unsigned start, unsigned len, uint32_t val) {
  for (unsigned i = 0; i < len; i++) {
    unsigned b = start + i;
    if ((val >> i) & 1u) d[b / 8u] |= (uint8_t)(1u << (b % 8u));
    else d[b / 8u] &= (uint8_t)~(1u << (b % 8u));
  }
}

// ---------------- checksum: CRC-8 8H2F/AUTOSAR with a per message, per counter constant ----------------
static uint8_t crc8_byte(uint8_t crc) {
  for (int i = 0; i < 8; i++) crc = (crc & 0x80u) ? (uint8_t)((crc << 1) ^ 0x2Fu) : (uint8_t)(crc << 1);
  return crc;
}

static const uint8_t K_TSK_06[16] = {0xC4, 0xE2, 0x4F, 0xE4, 0xF8, 0x2F, 0x56, 0x81, 0x9F, 0xE5, 0x83, 0x44, 0x05, 0x3F, 0x97, 0xDF};
static const uint8_t K_MOTOR_20[16] = {0xE9, 0x65, 0xAE, 0x6B, 0x7B, 0x35, 0xE5, 0x5F, 0x4E, 0xC7, 0x86, 0xA2, 0xBB, 0xDD, 0xEB, 0xB4};
static const uint8_t K_GRA_ACC_01[16] = {0x6A, 0x38, 0xB4, 0x27, 0x22, 0xEF, 0xE1, 0xBB, 0xF8, 0x80, 0x84, 0x49, 0xC7, 0x9E, 0x1E, 0x2B};
static const uint8_t K_ACC_06[16] = {0x37, 0x7D, 0xF3, 0xA9, 0x18, 0x46, 0x6D, 0x4D, 0x3D, 0x71, 0x92, 0x9C, 0xE5, 0x32, 0x10, 0xB9};
static const uint8_t K_ESP_21[16] = {0xB4, 0xEF, 0xF8, 0x49, 0x1E, 0xE5, 0xC2, 0xC0, 0x97, 0x19, 0x3C, 0xC9, 0xF1, 0x98, 0xD6, 0x61};

uint8_t vw_mqb_crc(uint32_t addr, const uint8_t d[8]) {
  uint8_t crc = 0xFF;
  for (int i = 1; i < 8; i++) crc = crc8_byte((uint8_t)(crc ^ d[i]));
  const unsigned cnt = d[1] & 0x0Fu;
  int k = -1;
  switch (addr) {
    case 0x086: k = 0x86; break;
    case 0x09F: k = 0xF5; break;
    case 0x0FD: k = K_ESP_21[cnt]; break;
    case 0x106: k = 0x07; break;
    case 0x117: k = 0x16; break;
    case 0x120: k = K_TSK_06[cnt]; break;
    case 0x121: k = K_MOTOR_20[cnt]; break;
    case 0x122: k = K_ACC_06[cnt]; break;
    case 0x126: k = 0xDA; break;
    case 0x12B: k = K_GRA_ACC_01[cnt]; break;
    case 0x30C: k = 0x0F; break;
    case 0x30F: k = 0x0C; break;
    default: break;
  }
  if (k >= 0) crc = crc8_byte((uint8_t)(crc ^ (uint8_t)k));
  return (uint8_t)(crc ^ 0xFFu);
}

// ---------------- parser ----------------
void vw_mqb_init(vw_mqb_t *car, const vw_mqb_config_t *cfg) {
  memset(car, 0, sizeof(*car));
  car->cfg = *cfg;
  car->gra_counter_last = -1;
  car->bus[0].can_invalid_cnt = car->bus[1].can_invalid_cnt = 5;
  const bool gw = cfg->gateway_harness;
  for (int i = 0; i < VW_RX_COUNT; i++) {
    bool used = true;
    if (i == VW_RX_GATEWAY_73) used = cfg->transmission == VW_TRANS_AUTOMATIC;
    if (i == VW_RX_SWA_01) used = cfg->has_bsm;
    if (i == VW_RX_HCA_01) used = cfg->stock_hca_present;
    if (i == VW_RX_LDW_02) used = !gw;
    car->rx[i].used = used;
    car->rx[i].timeout_ns = 1e10;                    // 1 Hz until learned
  }
}

// radar messages come from the camera side bus with a gateway harness, else from bus 0
static uint8_t msg_bus(const vw_mqb_t *car, int i) {
  if (i >= VW_RX_ACC_02 && i <= VW_RX_SWA_01) return car->cfg.gateway_harness ? VW_MQB_BUS_CAM : VW_MQB_BUS_PT;
  return MSGS[i].bus;
}

void vw_mqb_rx(vw_mqb_t *car, const op_can_frame_t *f, uint64_t t_ns) {
  if (f->bus != VW_MQB_BUS_PT && f->bus != VW_MQB_BUS_CAM) return;
  car->bus[f->bus == VW_MQB_BUS_CAM].last_nonempty_ns = t_ns;
  for (int i = 0; i < VW_RX_COUNT; i++) {
    vw_rx_msg_t *m = &car->rx[i];
    if (!m->used || MSGS[i].addr != f->addr || msg_bus(car, i) != f->bus) continue;
    if (f->len != 8) return;                          // stricter than upstream: every message here is 8 bytes
    bool ok = true;
    if (MSGS[i].checksum && f->data[0] != vw_mqb_crc(f->addr, f->data)) ok = false;
    if (MSGS[i].counter) {
      const uint8_t cnt = f->data[1] & 0x0Fu;
      if (((m->counter + 1u) & 0x0Fu) != cnt) { if (m->counter_fail < 5) m->counter_fail++; }
      else if (m->counter_fail > 0) m->counter_fail--;
      m->counter = cnt;
      if (m->counter_fail >= 5) ok = false;
    }
    if (!ok) return;
    memcpy(m->data, f->data, 8);
    if (m->count == 0) m->first_ns = t_ns;
    m->last_ns = t_ns;
    if (m->count < 500u) m->count++;
    // learn the rate once, as CANParser does
    if (MSGS[i].freq_hz == 0 && !m->learned && m->count >= 3u) {
      const uint64_t dt = m->last_ns - m->first_ns;
      if ((dt > 1000000000ull || m->count >= 500u) && dt != 0) {
        double freq = (double)(m->count - 1u) / ((double)dt * 1e-9);
        if (freq > 100.0) freq = 100.0;
        m->timeout_ns = (1000000000.0 / freq) * 10.0;
        m->learned = true;
      }
    }
    return;
  }
}

static bool bus_timed_out(const vw_mqb_t *car, int b) {
  double thr_ns = 5e8;
  const uint8_t bus = b ? VW_MQB_BUS_CAM : VW_MQB_BUS_PT;
  bool any = false;
  for (int i = 0; i < VW_RX_COUNT; i++) {
    if (!car->rx[i].used || msg_bus(car, i) != bus) continue;
    any = true;
    if (car->rx[i].timeout_ns < thr_ns) thr_ns = car->rx[i].timeout_ns;
  }
  if (!any) return false;
  return (double)(car->bus[b].last_update_ns - car->bus[b].last_nonempty_ns) > thr_ns;
}

static bool bus_valid(vw_mqb_t *car, int b) {
  const uint8_t bus = b ? VW_MQB_BUS_CAM : VW_MQB_BUS_PT;
  bool valid = true, counters = true;
  for (int i = 0; i < VW_RX_COUNT; i++) {
    const vw_rx_msg_t *m = &car->rx[i];
    if (!m->used || msg_bus(car, i) != bus) continue;
    if (m->counter_fail >= 5) counters = false;
    if (m->count == 0 || (double)(car->bus[b].last_update_ns - m->last_ns) > m->timeout_ns) valid = false;
  }
  car->bus[b].can_invalid_cnt = valid ? 0 : (uint8_t)(car->bus[b].can_invalid_cnt < 5 ? car->bus[b].can_invalid_cnt + 1 : 5);
  return car->bus[b].can_invalid_cnt < 5 && counters;
}

// ---------------- CarState ----------------
#define SIG(id, start, len) get_bits(car->rx[id].data, start, len)
#define FLAG(id, bit) (get_bits(car->rx[id].data, bit, 1) != 0u)

static op_gear_t gear_from_value(uint32_t v) {      // Gateway_73.GE_Fahrstufe
  switch (v) {
    case 5: return OP_GEAR_PARK;
    case 6: return OP_GEAR_REVERSE;
    case 7: return OP_GEAR_NEUTRAL;
    case 8: case 9: return OP_GEAR_DRIVE;
    case 10: return OP_GEAR_ECO;
    case 13: case 14: return OP_GEAR_MANUMATIC;
    default: return OP_GEAR_UNKNOWN;
  }
}

// signed signal sent as magnitude and a separate sign bit
static float sm(uint32_t raw, double factor, bool negative) {
  const double v = (double)raw * factor;
  return (float)(v * (negative ? -1 : 1));
}

void vw_mqb_state_update(vw_mqb_t *car, uint64_t t_ns, op_car_state_t *out) {
  car->bus[0].last_update_ns = car->bus[1].last_update_ns = t_ns;
  op_car_state_t s;
  memset(&s, 0, sizeof(s));

  if (car->cfg.transmission == VW_TRANS_MANUAL) {
    s.gear = FLAG(VW_RX_GATEWAY_72, 25) ? OP_GEAR_REVERSE : OP_GEAR_DRIVE;
  } else {
    s.gear = gear_from_value(SIG(VW_RX_GATEWAY_73, 40, 4));
  }

  // wheel speeds and openpilot's speed filter (get_kalman_gain(DT_CTRL, ...) evaluated once)
  double sum = 0;
  sum += (double)SIG(VW_RX_ESP_19, 32, 16) * 0.0075;   // VL
  sum += (double)SIG(VW_RX_ESP_19, 48, 16) * 0.0075;   // VR
  sum += (double)SIG(VW_RX_ESP_19, 0, 16) * 0.0075;    // HL
  sum += (double)SIG(VW_RX_ESP_19, 16, 16) * 0.0075;   // HR
  const op_real raw = (op_real)(sum / 4 * 0.2777777777777778);
  s.v_ego_raw = (float)raw;
  {
    const op_real K0 = OP_R(0.17406038913518396), K1 = OP_R(1.6592563982783999);
    if (op_fabs((op_real)(float)raw - car->kf_x0) > OP_R(2.0)) { car->kf_x0 = (float)raw; car->kf_x1 = 0; }
    const op_real meas = (float)raw;
    const op_real x0 = (OP_R(1.0) - K0 * 1) * car->kf_x0 + (OP_R(0.01) - K0 * 0) * car->kf_x1 + K0 * meas;
    const op_real x1 = (OP_R(0.0) - K1 * 1) * car->kf_x0 + (OP_R(1.0) - K1 * 0) * car->kf_x1 + K1 * meas;
    car->kf_x0 = x0;
    car->kf_x1 = x1;
    s.v_ego = (float)x0;
    s.a_ego = (float)x1;
  }

  s.car_faulted_non_critical = car->cfg.stock_hca_present && (FLAG(VW_RX_HCA_01, 40) || SIG(VW_RX_HCA_01, 25, 2) > 0);
  s.brake_pressed = FLAG(VW_RX_MOTOR_14, 28) || FLAG(VW_RX_ESP_05, 26);
  s.parking_brake = FLAG(VW_RX_KOMBI_01, 23);
  s.door_open = FLAG(VW_RX_GATEWAY_72, 26) || FLAG(VW_RX_GATEWAY_72, 24) || FLAG(VW_RX_GATEWAY_72, 20) ||
                FLAG(VW_RX_GATEWAY_72, 21) || FLAG(VW_RX_GATEWAY_72, 30);
  if (car->cfg.has_bsm) {
    s.left_blindspot = FLAG(VW_RX_SWA_01, 26) || FLAG(VW_RX_SWA_01, 27);
    s.right_blindspot = FLAG(VW_RX_SWA_01, 42) || FLAG(VW_RX_SWA_01, 43);
  }
  s.stock_fcw = FLAG(VW_RX_ACC_10, 18);
  s.stock_aeb = FLAG(VW_RX_ACC_10, 28) || FLAG(VW_RX_ACC_10, 39);

  const bool esp_hold = FLAG(VW_RX_ESP_21, 53);
  const bool acc_limiter = SIG(VW_RX_ACC_02, 37, 3) == 0;
  const bool speed_limiter = FLAG(VW_RX_TSK_06, 31);
  const uint32_t tsk = SIG(VW_RX_TSK_06, 24, 3);
  s.cruise_available = tsk >= 2 && tsk <= 5;
  s.cruise_enabled = tsk >= 3 && tsk <= 5;
  s.cruise_speed = (float)((double)SIG(VW_RX_ACC_02, 12, 10) * 0.32 * 0.2777777777777778);
  s.acc_faulted = tsk == 6 || tsk == 7;

  s.left_blinker = FLAG(VW_RX_BLINKMODI_02, 23);
  s.right_blinker = FLAG(VW_RX_BLINKMODI_02, 24);

  s.steering_angle_deg = sm(SIG(VW_RX_LWI_01, 16, 13), 0.1, FLAG(VW_RX_LWI_01, 29));
  s.steering_rate_deg = sm(SIG(VW_RX_LWI_01, 31, 9), 5.0, FLAG(VW_RX_LWI_01, 30));
  s.steering_torque = sm(SIG(VW_RX_LH_EPS_03, 40, 10), 1.0, FLAG(VW_RX_LH_EPS_03, 55));
  s.steering_pressed = fabsf(s.steering_torque) > (float)STEER_DRIVER_ALLOWANCE;
  {
    // LH_EPS_03.EPS_HCA_Status: 0 disabled, 1 initializing, 2 fault, 3 ready, 4 rejected, 5 active, 8 preempted
    const uint32_t hca = SIG(VW_RX_LH_EPS_03, 32, 4);
    car->eps_init_complete = car->eps_init_complete || hca == 0 || hca == 3 || hca == 5 || car->cs_frame > 600u;
    s.steer_fault_permanent = hca == 0 || (car->eps_init_complete && hca == 2);
    s.steer_fault_temporary = hca == 4 || hca == 8 || !car->eps_init_complete;
  }

  s.gas_pressed = SIG(VW_RX_MOTOR_20, 12, 8) > 0;
  s.esp_active = FLAG(VW_RX_ESP_21, 61);
  s.esp_disabled = FLAG(VW_RX_ESP_21, 49);
  s.seatbelt_unlatched = SIG(VW_RX_AIRBAG_02, 40, 2) != 3;

  s.standstill = raw == 0;
  s.cruise_standstill = esp_hold;
  s.cruise_non_adaptive = acc_limiter || speed_limiter;
  if ((double)s.cruise_speed > 90) s.cruise_speed = 0;

  const bool cancel = FLAG(VW_RX_GRA_ACC_01, 13);
  s.cancel_button_event = cancel != car->btn_prev_cancel;
  car->btn_prev_cancel = cancel;

  car->cs_frame++;
  // openpilot evaluates the buses in this order and stops at the first invalid one
  s.can_valid = bus_valid(car, 0) && bus_valid(car, 1);
  s.can_timeout = bus_timed_out(car, 0) || bus_timed_out(car, 1);
  car->out = s;
  *out = s;
}

// ---------------- CarController ----------------
static int32_t round_even(double v) { return (int32_t)rint(v); }     // Python round()

// lateral.apply_driver_steer_torque_limits
static int32_t driver_limits(int32_t torque, int32_t last, double driver) {
  const double dmax = STEER_MAX + (STEER_DRIVER_ALLOWANCE + driver * STEER_DRIVER_FACTOR) * STEER_DRIVER_MULTIPLIER;
  const double dmin = -STEER_MAX + (-STEER_DRIVER_ALLOWANCE + driver * STEER_DRIVER_FACTOR) * STEER_DRIVER_MULTIPLIER;
  const double max_allowed = fmax(fmin((double)STEER_MAX, dmax), 0);
  const double min_allowed = fmin(fmax((double)-STEER_MAX, dmin), 0);
  double t = fmin(fmax((double)torque, min_allowed), max_allowed);
  if (last > 0) {
    t = fmin(fmax(t, fmax(last - STEER_DELTA_DOWN, -STEER_DELTA_UP)), (double)(last + STEER_DELTA_UP));
  } else {
    t = fmin(fmax(t, (double)(last - STEER_DELTA_UP)), fmin(last + STEER_DELTA_DOWN, STEER_DELTA_UP));
  }
  return round_even(t);
}

static op_can_frame_t *new_frame(op_can_frame_t *out, int *n, uint32_t addr, uint8_t bus) {
  op_can_frame_t *f = &out[(*n)++];
  f->addr = addr;
  f->bus = bus;
  f->len = 8;
  memset(f->data, 0, 8);
  return f;
}

int vw_mqb_control(vw_mqb_t *car, const op_car_control_t *cc, op_can_frame_t *out, int max, float *torque_out) {
  int n = 0;
  const op_car_state_t *cs = &car->out;
  if (max < 4) { *torque_out = 0; return 0; }

  if (car->cc_frame % STEER_STEP == 0) {
    int32_t torque = 0;
    if (cc->lat_active && isfinite(cc->torque)) {
      const double want = fmin(fmax((double)cc->torque, -1.0), 1.0);
      torque = driver_limits(round_even(want * STEER_MAX), car->apply_torque_last, (double)cs->steering_torque);
    }
    // HCAMitigation: the EPS faults if one torque value is repeated too long
    if (torque != 0 && car->apply_torque_last == torque) {
      if (++car->same_torque_frames > STUCK_TORQUE_FRAMES) {
        torque -= torque < 0 ? -1 : 1;
        car->same_torque_frames = 0;
      }
    } else {
      car->same_torque_frames = 0;
    }
    const bool enabled = torque != 0;
    car->apply_torque_last = torque;

    op_can_frame_t *f = new_frame(out, &n, 0x126, VW_MQB_BUS_PT);   // HCA_01
    set_bits(f->data, 8, 4, car->hca_counter);
    car->hca_counter = (uint8_t)((car->hca_counter + 1u) & 0x0Fu);
    set_bits(f->data, 12, 4, 18 - 15);                              // Vib_Freq 18 Hz
    set_bits(f->data, 16, 9, (uint32_t)(torque < 0 ? -torque : torque));
    set_bits(f->data, 30, 1, enabled);                              // Sendestatus
    set_bits(f->data, 31, 1, torque < 0);
    set_bits(f->data, 32, 4, enabled ? 5 : 3);                      // Status_HCA
    set_bits(f->data, 41, 10, 1023);                                // EA_ACC_Wunschgeschwindigkeit 327.36
    f->data[0] = vw_mqb_crc(f->addr, f->data);

    if (car->cfg.stock_hca_present) {
      // tell the factory camera there is driver torque, so Emergency Assist does not see hands off
      double ea = fmin(fmax((double)torque * 2, (double)-STEER_MAX), (double)STEER_MAX);
      if (fabs((double)cs->steering_torque) > fabs(ea)) ea = (double)cs->steering_torque;
      const uint8_t *eps = car->rx[VW_RX_LH_EPS_03].data;
      op_can_frame_t *g = new_frame(out, &n, 0x09F, VW_MQB_BUS_CAM);  // LH_EPS_03
      set_bits(g->data, 8, 4, get_bits(eps, 8, 4));                 // counter
      set_bits(g->data, 16, 12, get_bits(eps, 16, 12));             // EPS_Berechneter_LW
      set_bits(g->data, 31, 1, get_bits(eps, 31, 1));               // its sign
      set_bits(g->data, 32, 4, get_bits(eps, 32, 4));               // EPS_HCA_Status
      set_bits(g->data, 60, 4, get_bits(eps, 60, 4));               // EPS_Lenkungstyp
      set_bits(g->data, 40, 10, (uint32_t)(int32_t)floor(fabs(ea) + 0.5));
      set_bits(g->data, 55, 1, ea < 0);
      g->data[0] = vw_mqb_crc(g->addr, g->data);
    }
  }

  if (car->cc_frame % LDW_STEP == 0) {
    op_can_frame_t *f = new_frame(out, &n, 0x397, VW_MQB_BUS_PT);   // LDW_02
    if (!car->cfg.gateway_harness) {
      const vw_rx_msg_t *s = &car->rx[VW_RX_LDW_02];
      set_bits(f->data, 14, 1, get_bits(s->data, 14, 1));           // SW_Warnung_links
      set_bits(f->data, 15, 1, get_bits(s->data, 15, 1));           // SW_Warnung_rechts
      set_bits(f->data, 20, 1, get_bits(s->data, 20, 1));           // Seite_DLCTLC
      set_bits(f->data, 40, 8, s->count ? get_bits(s->data, 40, 8) : 125u);  // DLC, 0 m before first frame
      set_bits(f->data, 48, 5, get_bits(s->data, 48, 5));           // TLC
    }
    set_bits(f->data, 61, 1, cc->lat_active && cs->steering_pressed);
    set_bits(f->data, 62, 1, cc->lat_active && !cs->steering_pressed);
    set_bits(f->data, 38, 2, cc->left_lane_depart ? 3u : 1u + cc->left_lane_visible);
    set_bits(f->data, 36, 2, cc->right_lane_depart ? 3u : 1u + cc->right_lane_visible);
    set_bits(f->data, 16, 4, cc->steer_required ? LDW_TEXT_TAKE_OVER : 0u);
  }

  // stock ACC buttons: copy the car's own GRA_ACC_01 with the next counter
  const uint8_t *gra = car->rx[VW_RX_GRA_ACC_01].data;
  const int32_t counter = (int32_t)get_bits(gra, 8, 4);
  if (counter != car->gra_counter_last && (cc->cancel || cc->resume)) {
    op_can_frame_t *f = new_frame(out, &n, 0x12B, car->cfg.gateway_harness ? VW_MQB_BUS_CAM : VW_MQB_BUS_PT);
    set_bits(f->data, 8, 4, (uint32_t)(counter + 1) % 16u);
    set_bits(f->data, 12, 1, get_bits(gra, 12, 1));                 // Hauptschalter
    set_bits(f->data, 13, 1, cc->cancel);
    set_bits(f->data, 14, 1, get_bits(gra, 14, 1));                 // Typ_Hauptschalter
    set_bits(f->data, 19, 1, cc->resume);
    set_bits(f->data, 22, 2, get_bits(gra, 22, 2));                 // Codierung
    set_bits(f->data, 27, 1, get_bits(gra, 27, 1));                 // Tip_Stufe_2
    set_bits(f->data, 28, 2, get_bits(gra, 28, 2));                 // ButtonTypeInfo
    f->data[0] = vw_mqb_crc(f->addr, f->data);
  }
  car->gra_counter_last = counter;

  car->cc_frame++;
  *torque_out = (float)((double)car->apply_torque_last / STEER_MAX);
  return n;
}

// ---------------- interface ----------------
static const op_car_params_t *if_params(const void *car) { (void)car; return &vw_mqb_jetta_mk7_params; }
static void if_rx(void *car, const op_can_frame_t *f, uint64_t t) { vw_mqb_rx(car, f, t); }
static void if_state(void *car, uint64_t t, op_car_state_t *out) { vw_mqb_state_update(car, t, out); }
static int if_control(void *car, const op_car_control_t *cc, op_can_frame_t *out, int max, float *tq) {
  return vw_mqb_control(car, cc, out, max, tq);
}
const op_car_if_t vw_mqb_if = {if_params, if_rx, if_state, if_control};
