// Codec for the link protocol in PROTOCOL.md. Portable C11 (also builds as C99), no allocation, no OS calls, no struct casting.
//
// Conventions that PROTOCOL.md leaves open. Both ends must follow them, and encode and decode enforce the first two:
//  - HELLO has header session 0 (any seq). Every other message has a non-zero session and seq >= 1.
//  - WELCOME's header session equals the session in its payload, and its seq is the bridge's first in that session
//    (the next bridge message uses a higher one).
//  - HEALTH payload layout is the one in opl_pack_health. UDP port is OPL_UDP_PORT.
//  - Reserved fields are zero, booleans are 0 or 1, floats are finite. Anything else is dropped.
//  - The same in every version, so that two sides of different versions can tell: the header, the tag, HELLO and WELCOME
//    payloads start with the phone's nonce.
#ifndef OPL_PROTO_H
#define OPL_PROTO_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPL_VERSION 2
#define OPL_HEADER_LEN 24
#define OPL_TAG_LEN 16
#define OPL_KEY_LEN 32
#define OPL_MAX_DATAGRAM 1472   // one UDP payload on a 1500 byte MTU
#define OPL_MAX_PAYLOAD (OPL_MAX_DATAGRAM - OPL_HEADER_LEN - OPL_TAG_LEN)
#define OPL_UDP_PORT 47800

enum {
  OPL_HELLO = 0x01, OPL_WELCOME = 0x02, OPL_PING = 0x03, OPL_PONG = 0x04,
  OPL_HEARTBEAT = 0x10, OPL_SET_SAFETY = 0x11, OPL_CAN_TX = 0x12, OPL_CAN_RX = 0x13, OPL_HEALTH = 0x14,
  OPL_MODEL_CMD = 0x20, OPL_CAR_STATE = 0x21
};

enum { OPL_HELLO_LEN = 4, OPL_WELCOME_LEN = 16, OPL_PING_LEN = 0, OPL_PONG_LEN = 12, OPL_HEARTBEAT_LEN = 16,
       OPL_SET_SAFETY_LEN = 8, OPL_HEALTH_LEN = 60, OPL_MODEL_CMD_LEN = 20, OPL_CAR_STATE_LEN = 8 };

typedef enum {
  OPL_OK = 0,
  OPL_ERR_LENGTH = -1,     // datagram or length field wrong
  OPL_ERR_MAGIC = -2,
  OPL_ERR_VERSION = -3,
  OPL_ERR_TAG = -4,
  OPL_ERR_FORMAT = -5,     // unknown type, bad header field or bad payload
  OPL_ERR_SESSION = -6,
  OPL_ERR_REPLAY = -7,
  OPL_ERR_DIRECTION = -8   // a type this peer never sends (for example a reflected message)
} opl_err_t;

typedef struct {
  uint8_t type;
  uint32_t session, seq;
  uint64_t t_us;
  uint16_t len;
  const uint8_t *payload;  // points into the decoded buffer
} opl_msg_t;

// Returns the datagram length, or 0 if the arguments break any rule above or out is too small.
// payload may already sit at out + OPL_HEADER_LEN.
size_t opl_encode(uint8_t *out, size_t cap, uint8_t type, uint32_t session, uint32_t seq, uint64_t t_us,
                  const uint8_t *payload, size_t len, const uint8_t key[OPL_KEY_LEN]);
// Checks length, magic, version, tag, header fields and the whole payload. OPL_OK means the message is safe to act on once
// the session and sequence check (opl_rx_check) has passed. *out is written only on OPL_OK.
opl_err_t opl_decode(const uint8_t *buf, size_t len, const uint8_t key[OPL_KEY_LEN], opl_msg_t *out);

// ---- other versions ----
// A HELLO of another version, with the tag made again. Version 1 bridges answer only their own version.
size_t opl_encode_hello_as(uint8_t *out, size_t cap, uint8_t version, uint64_t t_us, uint32_t nonce, const uint8_t key[OPL_KEY_LEN]);
// The bridge's answer to an authentic HELLO of another version: a WELCOME of its own version with no session, only the nonce.
size_t opl_encode_version_reply(uint8_t *out, size_t cap, uint64_t t_us, uint32_t nonce, const uint8_t key[OPL_KEY_LEN]);
// For an authentic HELLO or WELCOME of another version: that version, with type and nonce set. Otherwise 0.
uint8_t opl_peek_version(const uint8_t *buf, size_t len, const uint8_t key[OPL_KEY_LEN], uint8_t *type, uint32_t *nonce);

// Receiver-side session and sequence window. Dropped messages do not move it.
typedef enum { OPL_FROM_PHONE = 1, OPL_FROM_BRIDGE = 2 } opl_sender_t;
typedef struct {
  uint32_t session, last_seq;  // session 0 = no session: everything is rejected
  uint8_t sender;              // who we are receiving from
} opl_rx_t;
void opl_rx_init(opl_rx_t *rx, opl_sender_t sender);
void opl_rx_start(opl_rx_t *rx, uint32_t session, uint32_t last_seq);  // bridge: (new session, 0); phone: (session, welcome seq)
// HELLO is handled before this (it has no session): a bridge that decodes one ends the old session.
opl_err_t opl_rx_check(opl_rx_t *rx, const opl_msg_t *m);

// ---- payloads. pack returns the payload length or 0; unpack returns false and leaves *out alone on any violation. ----
size_t opl_pack_hello(uint8_t *out, size_t cap, uint32_t phone_nonce);
bool opl_unpack_hello(const uint8_t *p, size_t len, uint32_t *phone_nonce);

typedef struct {
  uint32_t phone_nonce, session, capabilities;
  uint8_t can_bus_count, locked;
} opl_welcome_t;
size_t opl_pack_welcome(uint8_t *out, size_t cap, const opl_welcome_t *v);
bool opl_unpack_welcome(const uint8_t *p, size_t len, opl_welcome_t *out);

typedef struct {
  uint32_t ping_seq;
  uint64_t ping_t_us;
} opl_pong_t;
size_t opl_pack_pong(uint8_t *out, size_t cap, const opl_pong_t *v);
bool opl_unpack_pong(const uint8_t *p, size_t len, opl_pong_t *out);

typedef struct {
  bool engaged;
  uint64_t echo_t_us;     // header t_us of the newest bridge message of this session that the phone has
  uint32_t echo_age_us;   // how long ago, on the phone's clock, that message arrived
} opl_heartbeat_t;
size_t opl_pack_heartbeat(uint8_t *out, size_t cap, const opl_heartbeat_t *v);
bool opl_unpack_heartbeat(const uint8_t *p, size_t len, opl_heartbeat_t *out);

typedef struct {
  uint16_t mode, param, alternative_experience;
} opl_set_safety_t;
size_t opl_pack_set_safety(uint8_t *out, size_t cap, const opl_set_safety_t *v);
bool opl_unpack_set_safety(const uint8_t *p, size_t len, opl_set_safety_t *out);

// gate_status_t (firmware/gate/gate.h) field for field, then the bridge's link counters.
// Wire: u16 mode, u16 param, i32 alternative_experience, u16 flag bits (in the order of the bools below, bit 0 first),
// u16 release_reason (GATE_REL_*), then 12 u32 in the order below.
typedef struct {
  uint16_t mode, param;
  int32_t alternative_experience;
  bool controls_allowed, silent, relay_intercept, heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked;
  uint16_t release_reason;
  uint32_t faults, tx_sent, tx_blocked, rx_invalid, uptime_s, fwd_failed;
  uint32_t link_rx_accepted, link_rx_bad, link_rx_bad_session, link_rx_replay, link_heartbeats, link_model_cmds;
} opl_health_t;
size_t opl_pack_health(uint8_t *out, size_t cap, const opl_health_t *v);
bool opl_unpack_health(const uint8_t *p, size_t len, opl_health_t *out);

typedef struct {
  uint32_t frame_id;
  float desired_curvature;  // 1/m
  float desired_accel;      // m/s2
  float v_ego_used;         // m/s
  uint8_t should_stop, valid;
  uint16_t age_ms;          // camera frame to send
} opl_model_cmd_t;
size_t opl_pack_model_cmd(uint8_t *out, size_t cap, const opl_model_cmd_t *v);
bool opl_unpack_model_cmd(const uint8_t *p, size_t len, opl_model_cmd_t *out);

typedef struct {
  float v_ego;  // m/s
  uint8_t v_ego_valid, brake, gas, cruise_engaged;
} opl_car_state_t;
size_t opl_pack_car_state(uint8_t *out, size_t cap, const opl_car_state_t *v);
bool opl_unpack_car_state(const uint8_t *p, size_t len, opl_car_state_t *out);

// ---- CAN lists (CAN_TX, CAN_RX) ----
enum { OPL_CAN_FD = 1, OPL_CAN_RETURNED = 2, OPL_CAN_REJECTED = 4 };
typedef struct {
  uint32_t addr;   // without the extended bit
  bool extended;
  uint8_t bus, flags, len;
  uint8_t data[64];
} opl_can_frame_t;
// Start with *used = 0 and buf[0] = 0; each call appends one frame and updates buf[0] (the count) and *used (payload length).
bool opl_can_append(uint8_t *buf, size_t cap, size_t *used, const opl_can_frame_t *f);
typedef struct {
  const uint8_t *p;
  size_t len, off;
  uint8_t left;
} opl_can_iter_t;
// Validates the whole list before returning true, so no frame is acted on from a bad message.
bool opl_can_begin(const uint8_t *payload, size_t len, opl_can_iter_t *it);
bool opl_can_next(opl_can_iter_t *it, opl_can_frame_t *out);

// Key file contents: 32 raw bytes, or 64 hex digits with optional surrounding white space.
bool opl_key_parse(const uint8_t *file, size_t len, uint8_t key[OPL_KEY_LEN]);

// ---- hashing ----
void opl_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
void opl_hmac_sha256(const uint8_t *key, size_t key_len, const uint8_t *data, size_t len, uint8_t out[32]);
bool opl_ct_equal(const uint8_t *a, const uint8_t *b, size_t len);  // time does not depend on the contents

#ifdef __cplusplus
}
#endif
#endif
