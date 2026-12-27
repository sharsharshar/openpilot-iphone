// VW MQB, classic CAN: CarState and CarController. Port of opendbc/car/volkswagen for this platform.
// Built for VOLKSWAGEN_JETTA_MK7 numbers. opendbc lists that platform for model years 2019-23 only.
#ifndef VW_MQB_H
#define VW_MQB_H
#include "op_types.h"

#define VW_MQB_BUS_PT 0    // car side of the relay
#define VW_MQB_BUS_CAM 2   // camera side of the relay

typedef enum { VW_TRANS_AUTOMATIC, VW_TRANS_MANUAL } vw_transmission_t;

typedef struct {
  bool gateway_harness;      // true: J533 at the gateway (ACC radar on bus 2). false: camera harness (radar on bus 0)
  bool stock_hca_present;    // the car has a factory lane assist camera: LH_EPS_03 must be re-sent to it
  bool has_bsm;              // blind spot monitor (SWA_01)
  vw_transmission_t transmission;
} vw_mqb_config_t;

typedef enum {
  VW_RX_LH_EPS_03, VW_RX_LWI_01, VW_RX_ESP_19, VW_RX_ESP_05, VW_RX_ESP_21, VW_RX_TSK_06, VW_RX_MOTOR_20,
  VW_RX_MOTOR_14, VW_RX_GATEWAY_72, VW_RX_GATEWAY_73, VW_RX_AIRBAG_02, VW_RX_KOMBI_01, VW_RX_BLINKMODI_02,
  VW_RX_GRA_ACC_01,                                             // bus 0
  VW_RX_ACC_02, VW_RX_ACC_06, VW_RX_ACC_10, VW_RX_SWA_01,       // radar side
  VW_RX_HCA_01, VW_RX_LDW_02,                                   // stock camera
  VW_RX_COUNT
} vw_rx_id_t;

typedef struct {
  uint8_t data[8];                     // last frame that passed checksum and counter
  uint64_t first_ns, last_ns;
  uint32_t count;
  double timeout_ns;                   // double, so that the edge falls where CANParser's does
  uint8_t counter, counter_fail;
  bool used, learned;
} vw_rx_msg_t;

typedef struct {
  uint64_t last_nonempty_ns, last_update_ns;
  uint8_t can_invalid_cnt;
} vw_bus_t;

typedef struct {
  vw_mqb_config_t cfg;
  vw_rx_msg_t rx[VW_RX_COUNT];
  vw_bus_t bus[2];                     // 0: bus 0, 1: bus 2
  uint32_t cs_frame;
  bool eps_init_complete, cluster_cancel_prev;
  bool btn_prev_cancel;
  op_real kf_x0, kf_x1;
  op_car_state_t out;                  // last CarState
  // controller
  uint32_t cc_frame;
  int32_t apply_torque_last;
  uint32_t same_torque_frames;
  int32_t gra_counter_last;            // -1: none yet
  uint8_t hca_counter;
} vw_mqb_t;

void vw_mqb_init(vw_mqb_t *car, const vw_mqb_config_t *cfg);
extern const op_car_params_t vw_mqb_jetta_mk7_params;
extern const op_car_if_t vw_mqb_if;

// The same functions behind vw_mqb_if, typed.
void vw_mqb_rx(vw_mqb_t *car, const op_can_frame_t *f, uint64_t t_ns);
void vw_mqb_state_update(vw_mqb_t *car, uint64_t t_ns, op_car_state_t *out);
int vw_mqb_control(vw_mqb_t *car, const op_car_control_t *cc, op_can_frame_t *out, int max, float *torque_out);
uint8_t vw_mqb_crc(uint32_t addr, const uint8_t data[8]);
#endif
