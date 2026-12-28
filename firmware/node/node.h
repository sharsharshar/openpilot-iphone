// Bridge logic shared by the ESP32 firmware and the Linux simulator: link session + protocol + safety gate.
// Platform code supplies the callbacks, moves datagrams and CAN frames in, and calls node_poll. Not thread safe: one task owns it.
// The gate is one global, so there is one node per program. Decisions the protocol leaves open are listed in README.md.
//
// Platform duties:
//  - call node_init only after slow start-up work (the gate counts its tick deadline from there),
//  - receive at most a few dozen datagrams and CAN frames between two node_poll calls, so that a flood cannot keep
//    node_poll from running,
//  - call gate_set_estop and gate_set_ignition_line itself,
//  - give random32 a true random source (ESP32: esp_random with the radio on). If session numbers repeat after a restart,
//    a recording of an earlier session can be played back.
#ifndef NODE_H
#define NODE_H
#include <stddef.h>
#include "gate.h"
#include "opl_proto.h"

typedef struct {
  gate_hal_t gate;                                                       // same ctx is passed to these
  uint64_t (*now64_us)(void *ctx);                                       // 64-bit monotonic clock
  uint32_t (*random32)(void *ctx);                                       // for session numbers
  void (*send_datagram)(void *ctx, const uint8_t *buf, size_t len);      // to the current peer
  void (*on_model_cmd)(void *ctx, const opl_model_cmd_t *cmd);           // demo output (display, servo, log); may be NULL
} node_hal_t;

typedef struct node node_t;                                              // defined in node.c; size through node_size()
size_t node_size(void);                                                  // allocate this much, aligned for any type
void node_init(node_t *n, const node_hal_t *hal, void *ctx, const uint8_t key[32], uint8_t can_bus_count);
// Returns true if the datagram was accepted, so that the platform may then (and only then) adopt its sender as the peer.
bool node_on_datagram(node_t *n, const uint8_t *buf, size_t len);
// For a datagram that node_on_datagram did not accept: if it is an authentic HELLO of another protocol version, writes the
// answer and returns its length, else 0. Send it to that datagram's sender without adopting it: no session is made.
size_t node_version_reply(node_t *n, const uint8_t *buf, size_t len, uint8_t *out, size_t cap);
void node_on_can_rx(node_t *n, const gate_frame_t *f);
void node_poll(node_t *n);                                               // call every 1..20 ms

// Optional and stricter than panda. us > 0: with the relay intercepting and no accepted heartbeat sent within the last us
// microseconds, go to SILENT, which releases the relay. 0 (the default) leaves that to the gate's own release rules.
void node_set_link_release_us(node_t *n, uint32_t us);

typedef struct {
  uint32_t session;                                          // 0: none
  uint32_t rx_accepted, rx_bad, rx_bad_session, rx_replay;   // also in HEALTH
  uint32_t heartbeats, model_cmds;                           // also in HEALTH
  uint32_t takeovers;       // a HELLO ended a session that was already running
  uint32_t stale;           // dropped as too old (also counted in rx_replay)
  uint32_t rate_dropped;    // datagrams dropped unread by the rate limit
  uint32_t can_rx_dropped;  // CAN_RX datagrams not sent because of the rate limit
  uint32_t tx_queue_full;   // CAN_TX frames the gate allowed and the platform could not queue
  uint32_t link_releases;   // node_set_link_release_us acted
} node_info_t;
void node_get_info(const node_t *n, node_info_t *out);
#endif
