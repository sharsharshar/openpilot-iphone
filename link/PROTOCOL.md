# Phone <-> bridge link protocol, version 1

One message per datagram. The same bytes travel over any datagram transport (UDP over Wi-Fi, UDP over USB Ethernet, or a framed
byte stream). One C implementation, `opl_proto.{h,c}`, is compiled into the phone app, the ESP32 firmware and the Linux simulator.
All integers and floats are little-endian.

    offset size field
    0      2    magic 'O','L'
    2      1    version (1)
    3      1    type
    4      4    session   chosen by the bridge, 0 before a session exists
    8      4    seq       per sender, starts at 1 in every session, strictly increasing
    12     8    t_us      sender's monotonic clock
    20     2    len       payload length
    22     2    reserved (0)
    24     len  payload
    24+len 16   tag       HMAC-SHA256(key, bytes 0 .. 24+len) truncated to 16 bytes

A receiver drops a message when the magic, version, length or tag is wrong, when the session is not the current one, or when seq is
not greater than the last accepted seq. Dropped messages have no effect, and in particular never count as a heartbeat. The key is a
32-byte pre-shared key. The phone and the bridge must hold the same key; there is no default key in a build that can transmit on CAN.

| type | name | direction | payload |
|---|---|---|---|
| 0x01 | HELLO | phone -> bridge | u32 phone_nonce (session field 0, seq 0 allowed only here) |
| 0x02 | WELCOME | bridge -> phone | u32 phone_nonce echoed, u32 session, u32 capabilities, u8 can_bus_count, u8 locked, u16 0 |
| 0x03 | PING | either | none |
| 0x04 | PONG | either | u32 seq of the ping, u64 t_us of the ping |
| 0x10 | HEARTBEAT | phone -> bridge | u8 engaged, u8 0, u16 0 |
| 0x11 | SET_SAFETY | phone -> bridge | u16 mode, u16 param, u16 alternative_experience, u16 0 |
| 0x12 | CAN_TX | phone -> bridge | u8 count, then count x frame |
| 0x13 | CAN_RX | bridge -> phone | u8 count, then count x frame |
| 0x14 | HEALTH | bridge -> phone | opl_health_t (60 bytes, below), sent at 10 Hz and after every state change |
| 0x20 | MODEL_CMD | phone -> bridge | u32 frame_id, f32 desired_curvature 1/m, f32 desired_accel m/s2, f32 v_ego_used m/s, u8 should_stop, u8 valid, u16 age_ms (camera frame to send) |
| 0x21 | CAR_STATE | bridge -> phone | f32 v_ego m/s, u8 v_ego_valid, u8 brake, u8 gas, u8 cruise_engaged |

CAN frame: u32 addr (bit 31 = extended id), u8 bus, u8 flags (bit 0 = CAN FD, bit 1 = returned/echo, bit 2 = rejected by the gate),
u8 len (0..8, or a valid CAN FD length up to 64), then len data bytes.

HEALTH: u16 mode, u16 param, i32 alternative_experience, u16 flags (bit 0 first: controls_allowed, silent, relay_intercept,
heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked), u16 release_reason, then u32 faults, tx_sent,
tx_blocked, rx_invalid, uptime_s, fwd_failed, link_rx_accepted, link_rx_bad, link_rx_bad_session, link_rx_replay,
link_heartbeats, link_model_cmds.

release_reason says why the relay was last released: 0 never, 1 a mode change was asked for (SET_SAFETY, HELLO, the
bridge's own reasons such as bus-off), 2 heartbeat (timeout, or a car mode asked for without one), 3 e-stop, 4 fault,
5 a CAN side cannot intercept, 6 bus 0 or bus 2 silent, 7 forwarding failed, 8 no CAN_TX accepted from the host.
fwd_failed counts forwarded frames the bridge could not queue since it started.

What the phone has to do to keep a car mode:

- Send HEARTBEAT first and wait for HEALTH with link_stale = 0, then SET_SAFETY. A car mode without a heartbeat younger
  than 300 ms is refused and the bridge stays SILENT. SET_SAFETY alone never keeps the relay closed.
- From then on send HEARTBEAT every 50 ms or so, and at least one CAN_TX frame that the gate accepts every second (openpilot
  sends its inactive commands at 20 to 100 Hz). Otherwise the relay is released, so that the camera reaches the car again.
- After a release do not send the mode again by itself. Show release_reason and let the driver decide.

A new HELLO always ends the old session: the bridge first goes to SILENT, then answers with a new session number.
MODEL_CMD never causes a CAN transmission by itself. It is what the driving model asked for; turning it into frames for a particular
car is a separate step whose output goes through the gate like any other CAN_TX.
