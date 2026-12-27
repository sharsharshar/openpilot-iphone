// Bridge logic shared by the ESP32 firmware and the Linux simulator: link session + protocol + safety gate.
// Platform code supplies the callbacks, moves datagrams and CAN frames in, and calls node_poll. Not thread safe: one task owns it.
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
size_t node_size(void);
void node_init(node_t *n, const node_hal_t *hal, void *ctx, const uint8_t key[32], uint8_t can_bus_count);
// Returns true if the datagram was accepted, so that the platform may then (and only then) adopt its sender as the peer.
bool node_on_datagram(node_t *n, const uint8_t *buf, size_t len);
void node_on_can_rx(node_t *n, const gate_frame_t *f);
void node_poll(node_t *n);                                               // call every 1..20 ms
#endif
