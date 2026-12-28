# Phone <-> bridge link protocol, version 2

One message per datagram. The same bytes travel over any datagram transport (UDP over Wi-Fi, UDP over USB Ethernet, or a framed
byte stream). One C implementation, `opl_proto.{h,c}`, is compiled into the phone app, the ESP32 firmware and the Linux simulator.
All integers and floats are little-endian.

    offset size field
    0      2    magic 'O','L'
    2      1    version (2)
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
| 0x10 | HEARTBEAT | phone -> bridge | u8 engaged, u8 0, u16 0, u32 echo_age_us, u64 echo_t_us (below) |
| 0x11 | SET_SAFETY | phone -> bridge | u16 mode, u16 param, u16 alternative_experience, u16 0 |
| 0x12 | CAN_TX | phone -> bridge | u8 count, then count x frame |
| 0x13 | CAN_RX | bridge -> phone | u8 count, then count x frame |
| 0x14 | HEALTH | bridge -> phone | opl_health_t (60 bytes, below), sent at 10 Hz and after every state change |
| 0x20 | MODEL_CMD | phone -> bridge | u32 frame_id, f32 desired_curvature 1/m, f32 desired_accel m/s2, f32 v_ego_used m/s, u8 should_stop, u8 valid, u16 age_ms (camera frame to send) |
| 0x21 | CAR_STATE | bridge -> phone | f32 v_ego m/s, u8 v_ego_valid, u8 brake, u8 gas, u8 cruise_engaged |

CAN frame: u32 addr (bit 31 = extended id), u8 bus, u8 flags (bit 0 = CAN FD, bit 1 = returned/echo, bit 2 = rejected by the gate),
u8 len (0..8, or a valid CAN FD length up to 64), then len data bytes.

## Message age

The two clocks are never compared. Every HEARTBEAT names one message of the bridge: `echo_t_us` is the header `t_us` of
the newest authentic message of this session that the phone has (WELCOME at the start), and `echo_age_us` is how long ago,
on the phone's clock, that message arrived. The bridge takes

    age = now - echo_t_us - echo_age_us

which is the heartbeat's own delay plus the delay of the echoed message: at most the round trip, and never less than the
true age. It adds echo_age_us / 1024 first, so that this holds for a phone clock that runs up to 976 ppm fast. A heartbeat
is dropped unless echo_t_us lies between this session's WELCOME and the newest message the bridge has sent, is not older
than the echo of the last accepted heartbeat, is not larger than `now - echo_t_us` allows, and echo_age_us is at most 2 s.

The heartbeat before gives a second limit: its age, plus the time since it arrived, less the difference d of the two
header `t_us`, plus d / 1024. The bridge uses the smaller of the two. When the echo has not given the smaller one for 2 s,
the echo's age counts again. The phone's clock must not be stepped or slewed: the app uses CLOCK_MONOTONIC_RAW.

SET_SAFETY, CAN_TX and MODEL_CMD are dated by the newest accepted heartbeat: its age, plus the time since it arrived, less
the difference of the two `t_us`. They are too old without a heartbeat accepted in the last second, or if their `t_us` is
more than 1 s from the heartbeat's. A PING needs no age.

A message 300 ms old or older is dropped. After 1 s of only such messages the session ends.

What follows from this:

- Controls end at the latest 300 ms after the phone sent the last heartbeat the bridge accepted (measured on the bridge's
  clock, plus the few ms until the gate is next called). Delay, a queue that builds and clock drift do not add to that.
- They are kept while (1 + heartbeats lost in a row) x 50 ms + the delay up + the delay of the echoed message stays under
  300 ms: a round trip of up to about 250 ms without loss, 200 ms with one lost heartbeat, 150 ms with two lost in a row.
  The echoed message's delay counts, so a way down that stays slow for more than 2 s also drops them. A shorter hold on
  the way down alone does not.
- A lost bridge message only makes the echo older, which changes nothing: `echo_age_us` is measured on the phone. After 1 s
  without any, the phone reconnects.
- A network that holds everything for 1 s: controls end 300 ms after the last heartbeat that got through was sent, the
  held messages are dropped when they arrive, and the relay is released (no CAN_TX accepted for 1 s).
- Clock error does not add up over a drive: it acts only over `echo_age_us`, the time between two messages
  and the 2 s for which an age may be carried on.

## Versions

The header, the tag and the first field of HELLO and WELCOME (the phone's nonce) are the same in every version. A bridge
that gets an authentic HELLO of another version makes no session and leaves a running one alone. It answers with a
datagram of its own version: type WELCOME, session 0, seq 0, payload u32 nonce. Version 1 bridges stay silent, so a phone
that gets no answer sends every fifth HELLO in version 1, which they do answer with a version 1 WELCOME. An authentic
WELCOME of another version with the phone's nonce means: bridge firmware and app do not match. `opl_client` reports
`OPL_CLIENT_VERSION_MISMATCH` and goes on saying HELLO. A version 1 app cannot be told: it keeps connecting.

## HEALTH

HEALTH: u16 mode, u16 param, i32 alternative_experience, u16 flags (bit 0 first: controls_allowed, silent, relay_intercept,
heartbeat_lost, link_stale, estop, ignition, rx_checks_invalid, locked), u16 release_reason, then u32 faults, tx_sent,
tx_blocked, rx_invalid, uptime_s, fwd_failed, link_rx_accepted, link_rx_bad, link_rx_bad_session, link_rx_replay,
link_heartbeats, link_model_cmds.

release_reason says why the relay was last released: 0 never, 1 a mode change was asked for (SET_SAFETY, HELLO, the
bridge's own reasons such as bus-off), 2 heartbeat (timeout, or a car mode asked for without one), 3 e-stop, 4 fault,
5 a CAN side cannot intercept, 6 bus 0 or bus 2 silent, 7 forwarding failed, 8 no CAN_TX accepted from the host.
The host counts as quiet after 1 s without an accepted frame. A host the safety mode refuses is not gone: a refused frame of
the mode's transmit list counts as accepted if the mode replaces that camera message but lets it through at the moment
(Tesla in Autopark), and any other one only puts the release off, up to 5 s after the last accepted frame.
fwd_failed counts forwarded frames the bridge could not queue since it started.

What the phone has to do to keep a car mode:

- Send HEARTBEAT first (nothing else is accepted before one) and wait for HEALTH with link_stale = 0, then SET_SAFETY. A car mode without a heartbeat younger
  than 300 ms is refused and the bridge stays SILENT. SET_SAFETY alone never keeps the relay closed.
- From then on send HEARTBEAT every 50 ms or so, and at least one CAN_TX frame that the gate accepts every second (openpilot
  sends its inactive commands at 20 to 100 Hz). Otherwise the relay is released, so that the camera reaches the car again.
- After a release do not send the mode again by itself. Show release_reason and let the driver decide.

A new HELLO always ends the old session: the bridge first goes to SILENT, then answers with a new session number.
MODEL_CMD never causes a CAN transmission by itself. It is what the driving model asked for; turning it into frames for a particular
car is a separate step whose output goes through the gate like any other CAN_TX.
