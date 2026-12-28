// Safety gate: everything that wants to transmit on the car's CAN bus goes through here.
//
// The car-specific limits are openpilot's own: gate.c compiles the unmodified opendbc/safety headers (vendor/, pinned commit).
// Around them it rebuilds the parts of panda's main.c, main_comms.h, can_common.h and fdcan.h that are not car specific:
// boot in SILENT, safety mode changes, heartbeat timeout, 1 Hz safety tick, relay control, receive and forward order.
// On top of that it releases the relay when intercepting stops working (see the constants at the end of this file).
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
  // May the relay open the wires now: bus 0 and bus 2 both exist and can receive, and can send once not silent (no bus-off
  // hold). Listen-only because of set_silent(true) is not a no. Asked before a car mode, before the relay closes, every tick.
  bool (*can_intercept)(void *ctx);
} gate_hal_t;

typedef enum {
  GATE_OK = 0, GATE_ERR_LOCKED = -1, GATE_ERR_MODE = -2, GATE_ERR_FAULT = -3, GATE_ERR_ESTOP = -4,
  GATE_ERR_HARDWARE = -5,   // can_intercept said no
  GATE_ERR_HEARTBEAT = -6   // a car mode needs a heartbeat younger than GATE_LINK_STALE_US
} gate_err_t;
typedef enum { GATE_TX_SENT = 0, GATE_TX_BLOCKED = 1, GATE_TX_SILENT = 2, GATE_TX_BAD_FRAME = 3, GATE_TX_QUEUE_FULL = 4 } gate_tx_t;

// Faults latch until gate_init (power cycle), and force SILENT.
enum { GATE_FAULT_SAFETY_REDUNDANCY = 1u << 0, GATE_FAULT_RELAY_MALFUNCTION = 1u << 1, GATE_FAULT_TICK_LATE = 1u << 2,
       GATE_FAULT_INTERNAL = 1u << 3 };

// Why the relay was last released. Written when it goes from intercepting to released, kept until the next release.
enum {
  GATE_REL_NONE = 0, GATE_REL_HOST = 1 /* a mode change was asked for */, GATE_REL_HEARTBEAT = 2, GATE_REL_ESTOP = 3,
  GATE_REL_FAULT = 4, GATE_REL_HARDWARE = 5, GATE_REL_BUS_QUIET = 6, GATE_REL_FWD_FAIL = 7, GATE_REL_HOST_QUIET = 8
};

typedef struct {
  uint16_t mode, param;
  int alternative_experience;
  bool controls_allowed, silent, relay_intercept, heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked;
  uint32_t faults, tx_sent, tx_blocked, rx_invalid, uptime_s;
  uint32_t fwd_failed;          // forwards the platform could not queue, since gate_init
  uint16_t release_reason;      // GATE_REL_*
} gate_status_t;

void gate_init(const gate_hal_t *hal, void *ctx);            // SILENT, relay off, controls not allowed
void gate_tick(void);                                        // call at >= 8 Hz; does panda's 8 Hz and 1 Hz work by its own clock
void gate_on_can_rx(const gate_frame_t *f);                  // every received frame: forwarding decision, then rx hook, as panda
gate_tx_t gate_can_tx(const gate_frame_t *f);                // host asks to transmit
// Only for authenticated, in-session messages. age_us: how long ago it was sent, as far as the caller can tell (0: just now).
void gate_heartbeat(bool engaged, uint32_t age_us);
gate_err_t gate_set_mode(uint16_t mode, uint16_t param);
gate_err_t gate_set_alternative_experience(int v);           // only outside car modes, as panda
void gate_set_ignition_line(bool on);
void gate_set_estop(bool pressed);                           // physical button. Pressed: SILENT, relay off, latched until released AND mode set again
void gate_get_status(gate_status_t *out);

// Stricter than panda: controls drop when the last heartbeat was sent this long ago (panda waits seconds).
#ifndef GATE_LINK_STALE_US
#define GATE_LINK_STALE_US 300000u
#endif

// All stricter than panda. While the relay intercepts, the gate goes to SILENT, which releases it, when
//   nothing was received on bus 0, or nothing on bus 2, for GATE_BUS_QUIET_US;
//   GATE_FWD_FAIL_MAX forwards towards one bus failed in a row;
//   gate_can_tx accepted and queued nothing for GATE_HOST_QUIET_US (so the camera's own messages reach the car again).
//     A host the safety mode refuses is not gone. A refused frame that matches the mode's transmit list counts as accepted
//     if the mode replaces that camera message but forwards it at the moment (Tesla in Autopark). Any other refused frame of
//     the list only puts the release off while such frames keep coming, up to GATE_HOST_REFUSED_US after the last accepted one.
// The clocks start when the relay closes. 0 turns a rule off.
#ifndef GATE_BUS_QUIET_US
#define GATE_BUS_QUIET_US 500000u
#endif
#ifndef GATE_FWD_FAIL_MAX
#define GATE_FWD_FAIL_MAX 10u
#endif
#ifndef GATE_HOST_QUIET_US
#define GATE_HOST_QUIET_US 1000000u
#endif
#ifndef GATE_HOST_REFUSED_US
#define GATE_HOST_REFUSED_US 5000000u
#endif

// Joined wires: with the relay open, bus 0 and bus 2 carry different traffic. A relay that did not open makes every frame
// arrive on both. After GATE_SPLIT_GRACE_US (contact travel and bounce), GATE_ECHO_COUNT frames that each arrived on both
// buses (same id and data, within GATE_ECHO_US), all within GATE_ECHO_SPAN_US and with GATE_ECHO_ADDRS different ids,
// latch GATE_FAULT_RELAY_MALFUNCTION. The platform must not hand a controller its own transmissions.
#ifndef GATE_SPLIT_GRACE_US
#define GATE_SPLIT_GRACE_US 30000u
#endif
#ifndef GATE_ECHO_US
#define GATE_ECHO_US 5000u
#endif
#ifndef GATE_ECHO_SPAN_US
#define GATE_ECHO_SPAN_US 50000u
#endif
#ifndef GATE_ECHO_COUNT
#define GATE_ECHO_COUNT 8u
#endif
#ifndef GATE_ECHO_ADDRS
#define GATE_ECHO_ADDRS 3u
#endif
#endif
