// Safety gate: everything that wants to transmit on the car's CAN bus goes through here.
//
// The car-specific limits are openpilot's own: gate.c compiles the unmodified opendbc/safety headers (vendor/, pinned commit).
// Around them it rebuilds the parts of panda's main.c, main_comms.h, can_common.h and fdcan.h that are not car specific:
// boot in SILENT, safety mode changes, heartbeat timeout, 1 Hz safety tick, relay control, receive and forward order.
//
// Rule: the gate may be stricter than panda, never looser. Portable C11, no allocation, no OS calls; one caller at a time.
#ifndef GATE_H
#define GATE_H
#include <stdbool.h>
#include <stdint.h>

#ifndef GATE_CAR_TX_ENABLED
#define GATE_CAR_TX_ENABLED 0   // 0: only SILENT and NOOUTPUT can be selected. Car modes return GATE_ERR_LOCKED.
#endif

typedef struct {
  uint32_t addr;
  bool extended, fd;
  uint8_t bus, len;             // len in bytes, a valid CAN / CAN FD length
  uint8_t data[64];
} gate_frame_t;

typedef struct {
  uint32_t (*now_us)(void *ctx);                             // free running, wraps
  bool (*can_send)(void *ctx, const gate_frame_t *f);        // queue on f->bus; false if not queued
  void (*set_relay)(void *ctx, bool intercept);              // false = stock car wiring (must also be the unpowered state)
  void (*set_silent)(void *ctx, bool silent);                // true = controllers in listen-only mode: no ACK, no TX
} gate_hal_t;

typedef enum { GATE_OK = 0, GATE_ERR_LOCKED = -1, GATE_ERR_MODE = -2, GATE_ERR_FAULT = -3, GATE_ERR_ESTOP = -4 } gate_err_t;
typedef enum { GATE_TX_SENT = 0, GATE_TX_BLOCKED = 1, GATE_TX_SILENT = 2, GATE_TX_BAD_FRAME = 3, GATE_TX_QUEUE_FULL = 4 } gate_tx_t;

// Faults latch until gate_init (power cycle), and force SILENT.
enum { GATE_FAULT_SAFETY_REDUNDANCY = 1u << 0, GATE_FAULT_RELAY_MALFUNCTION = 1u << 1, GATE_FAULT_TICK_LATE = 1u << 2,
       GATE_FAULT_INTERNAL = 1u << 3 };

typedef struct {
  uint16_t mode, param;
  int alternative_experience;
  bool controls_allowed, silent, relay_intercept, heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked;
  uint32_t faults, tx_sent, tx_blocked, rx_invalid, uptime_s;
} gate_status_t;

void gate_init(const gate_hal_t *hal, void *ctx);            // SILENT, relay off, controls not allowed
void gate_tick(void);                                        // call at >= 8 Hz; does panda's 8 Hz and 1 Hz work by its own clock
void gate_on_can_rx(const gate_frame_t *f);                  // every received frame: forwarding decision, then rx hook, as panda
gate_tx_t gate_can_tx(const gate_frame_t *f);                // host asks to transmit
void gate_heartbeat(bool engaged);                           // only for authenticated, in-session messages
gate_err_t gate_set_mode(uint16_t mode, uint16_t param);
gate_err_t gate_set_alternative_experience(int v);           // only outside car modes, as panda
void gate_set_ignition_line(bool on);
void gate_set_estop(bool pressed);                           // physical button. Pressed: SILENT, relay off, latched until released AND mode set again
void gate_get_status(gate_status_t *out);

// Stricter than panda: controls drop when no heartbeat arrives for this long while they are allowed (panda waits seconds).
#ifndef GATE_LINK_STALE_US
#define GATE_LINK_STALE_US 300000u
#endif
#endif
