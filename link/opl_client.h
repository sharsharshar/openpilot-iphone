// Phone side of the link, without sockets or clocks: datagrams and the time go in, datagrams and events come out.
// Used by ios/OpenpilotPhone/CarLink.swift and link/tools. Not thread safe: one thread or queue owns it.
#ifndef OPL_CLIENT_H
#define OPL_CLIENT_H
#include "opl_proto.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPL_RTT_WINDOW 1024  // median and p99 are over the newest this many pings

typedef struct {
  uint32_t hello_retry_us;       // between HELLOs while not connected
  uint32_t link_timeout_us;      // no authentic bridge message for this long: drop the session and HELLO again
  uint32_t heartbeat_period_us;
  uint32_t alive_max_age_us;     // heartbeats stop when the last opl_client_alive is older than this
  uint32_t ping_period_us;       // 0: no pings
} opl_client_config_t;

opl_client_config_t opl_client_default_config(void);  // 200 ms, 1 s, 50 ms (20 Hz), 150 ms, 100 ms

typedef enum {
  OPL_CLIENT_STOPPED = 0, OPL_CLIENT_CONNECTING = 1, OPL_CLIENT_CONNECTED = 2,
  OPL_CLIENT_VERSION_MISMATCH = 3   // the bridge answered with another protocol version. Still saying HELLO.
} opl_client_state_t;

typedef enum {
  OPL_EV_NONE = 0,        // nothing for the caller (dropped datagram, or PING)
  OPL_EV_CONNECTED = 1,   // welcome is set. A new session: the bridge is SILENT, any safety mode must be sent again
  OPL_EV_HEALTH = 2,
  OPL_EV_CAR_STATE = 3,
  OPL_EV_CAN_RX = 4,      // can points into the datagram that was passed in: read it before reusing the buffer
  OPL_EV_RTT = 5,
  OPL_EV_VERSION = 6      // the bridge speaks another version (error is OPL_ERR_VERSION, state is OPL_CLIENT_VERSION_MISMATCH)
} opl_event_kind_t;

typedef struct {
  opl_event_kind_t kind;
  opl_err_t error;        // why a datagram was dropped, else OPL_OK
  opl_welcome_t welcome;
  opl_health_t health;
  opl_car_state_t car_state;
  opl_can_iter_t can;
  uint32_t rtt_us;
} opl_event_t;

typedef struct {
  uint32_t pings, pongs, window;
  uint32_t median_us, p99_us;  // over the window
  uint32_t max_us;             // over everything since opl_client_start
} opl_rtt_stats_t;

typedef struct {
  uint32_t tx, rx_accepted, rx_dropped, heartbeats_sent, heartbeats_held, sessions;
} opl_client_counters_t;

typedef struct opl_client opl_client_t;
size_t opl_client_size(void);  // allocate this much, suitably aligned for any type
void opl_client_init(opl_client_t *c, const opl_client_config_t *cfg, const uint8_t key[OPL_KEY_LEN]);
// random must be unpredictable per start: it seeds the HELLO nonces. Resets counters and statistics.
void opl_client_start(opl_client_t *c, uint64_t now_us, uint32_t random);
void opl_client_stop(opl_client_t *c);
opl_client_state_t opl_client_state(const opl_client_t *c);
uint8_t opl_client_peer_version(const opl_client_t *c);   // in OPL_CLIENT_VERSION_MISMATCH: the bridge's version

// The pipeline finished a good step at at_us. Without this, no heartbeat is sent. engaged goes into the heartbeat.
void opl_client_alive(opl_client_t *c, uint64_t at_us, bool engaged);
// Next datagram that is due (HELLO, PONG, HEARTBEAT, PING). Call every few ms and repeat until it returns 0.
size_t opl_client_poll(opl_client_t *c, uint64_t now_us, uint8_t *out, size_t cap);
void opl_client_on_datagram(opl_client_t *c, uint64_t now_us, const uint8_t *buf, size_t len, opl_event_t *ev);

// Each returns the datagram length, or 0 when not connected or the value is not encodable.
size_t opl_client_model_cmd(opl_client_t *c, uint64_t now_us, const opl_model_cmd_t *cmd, uint8_t *out, size_t cap);
size_t opl_client_set_safety(opl_client_t *c, uint64_t now_us, const opl_set_safety_t *s, uint8_t *out, size_t cap);
// payload is a list built with opl_can_append. The bridge's gate decides whether any of it reaches the bus.
size_t opl_client_can_tx(opl_client_t *c, uint64_t now_us, const uint8_t *payload, size_t len, uint8_t *out, size_t cap);

void opl_client_rtt(const opl_client_t *c, opl_rtt_stats_t *out);
void opl_client_get_counters(const opl_client_t *c, opl_client_counters_t *out);

#ifdef __cplusplus
}
#endif
#endif
