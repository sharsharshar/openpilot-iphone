// Platform layer of the bridge. Everything except app_main's early init is called from the gate task.
#ifndef BOARD_H
#define BOARD_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gate.h"
#include "opl_proto.h"

// ---- relay, e-stop, ignition, LED, watchdog (safety_io.c) ----
void io_init_early(void);          // first thing in app_main: relay off, inputs ready
void io_relay_set(bool intercept);
bool io_estop_pressed(void);       // fail-safe: an open wire reads as pressed
bool io_ignition(void);            // false without a sense pin: the gate then goes by CAN
void io_led_update(const gate_status_t *s, bool session);
void io_wdt_start(void);
void io_wdt_feed(void);

// ---- CAN (can_bus.c) ----
typedef struct {
  uint32_t rx, rx_dropped, tx, tx_refused_fd, tx_refused_off, bus_off, stale_flushes, bus_errors;
} can_stats_t;
void can_init(void);               // every controller comes up listen-only
uint8_t can_bus_count(void);       // highest configured bus number + 1
bool can_can_intercept(void);      // gate_hal_t.can_intercept: buses 0 and 2 can both take part
bool can_send(const gate_frame_t *f);
void can_set_silent(bool silent);  // drops everything queued
bool can_receive(gate_frame_t *f);
bool can_service(void);            // true: a controller was put on hold (bus-off, or it cannot send)
void can_get_stats(can_stats_t *out);

// ---- phone link (net.c): its own tasks, joined to the gate task by queues that never block it ----
typedef struct {
  uint32_t ip;                     // network byte order
  uint16_t port;                   // network byte order
} net_peer_t;
typedef struct {
  net_peer_t peer;
  uint16_t len;
  uint8_t data[OPL_MAX_DATAGRAM + 1];  // one more, so that an oversized datagram is seen as such
} net_packet_t;
bool net_start(void);
void net_set_peer(const net_peer_t *peer, uint32_t session);  // whose datagrams count; session 0: only HELLOs
bool net_receive(net_packet_t *p);        // from the current peer, in the current session
bool net_receive_hello(net_packet_t *p);  // from anyone
void net_send(const net_peer_t *peer, const uint8_t *buf, size_t len);
uint32_t net_drops(void);

// ---- demo output (demo.c) ----
void demo_start(void);
void demo_model_cmd(const opl_model_cmd_t *cmd);  // does not block
#endif
