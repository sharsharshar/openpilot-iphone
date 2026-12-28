# Bridge core

`node.c` is the part of the bridge that is the same on the ESP32 and in the simulator: link session, protocol, and the calls
into the safety gate. Platform duties are listed at the top of `node.h`. Tests: `tests/run_tests.sh`, and
`tests/mutate.py`, which breaks one rule of `node.c` at a time and wants a test to fail. Both run on the host only.

## What it does with a datagram

1. Ticks the gate. A flood of datagrams cannot starve the tick.
2. Drops it unread if the length, magic or version is wrong, or if the session is not the current one.
3. Drops it unread if the rate limit is used up: 1000/s (burst 200) for the current session, 50/s (burst 20) for HELLO.
4. Checks the tag and the payload.
5. Checks the sequence number, then whether it arrived too late.

A dropped datagram changes nothing except the counters.

## Decisions PROTOCOL.md leaves open

**HELLO replay.** A HELLO ends the running session, as the protocol says. So a recorded HELLO is a way to stop the car
being driven. It is never a way to drive it, because everything after HELLO needs the key and the new session number.

| HELLO that arrives | What happens |
|---|---|
| A copy of one the bridge has seen (network duplicate, recording) | Nothing. Counted in `link_rx_replay` |
| A retry that was overtaken by a newer one of the same attempt | Nothing |
| One the bridge never saw (lost or held back, then played), or older than the last 64 connection attempts, or any recording after a restart | Obeyed |

The last row cannot be told apart from a real new phone in protocol version 1. It is handled so that it is not silent:

- The bridge goes to SILENT first. The relay releases and the car is stock.
- The old phone gets one more HEALTH in its own session, showing mode 0. This goes out before the peer changes.
- The old phone then hears nothing, drops the link after 1 s and says HELLO again, which takes the bridge back.
- The safety mode is not restored by the bridge or by the link code. Someone has to set it again.
- `takeovers` in `node_get_info` counts it. HEALTH has no field for it.

**Choice for the owner.** This can be closed without a wire change: keep the old session until the first tagged message
of the new one arrives, which a replayer cannot make. It changes the protocol's sentence "A new HELLO always ends the old
session", so it is not done. A real second phone would still take over, one round trip later.

**Late messages.** A sequence check alone accepts a queue of old heartbeats and CAN frames that the network held back and
then delivered. The bridge compares each message's clock with its own. A heartbeat, SET_SAFETY, CAN_TX or MODEL_CMD that
is more than 300 ms later than the quickest recent one is dropped and counted in `link_rx_replay`. After 1 s of only late
messages the session ends. The baseline may rise 1 ms per second to allow for clock drift, and by 100 ms in all above the
quickest message of the session.

**Heartbeat age.** How late a heartbeat came is passed to the gate, whose 300 ms then run from about when it was sent. The
node cannot see the delay every message had, so controls end at the latest 300 ms + 100 ms + the smallest one-way delay of
the session after the last heartbeat was sent (`../gate/PANDA_PARITY.md`, with what the 100 ms cap costs).

**Car modes.** SET_SAFETY is not a heartbeat. The gate refuses a car mode without a heartbeat younger than 300 ms, so the
phone sends heartbeats, waits for HEALTH with `link_stale` 0, then sends SET_SAFETY. It then has to keep sending CAN_TX:
after 1 s without an accepted frame the relay is released (`../../link/PROTOCOL.md`).

**PONG.** The bridge never sends PING, so every PONG it receives is refused. Otherwise its own PONG, sent back to it, would
pass the tag check and move the sequence window ahead of the phone.

**Sending.** HEALTH goes out every 100 ms and within 10 ms or so of a state change. CAN_RX is batched for up to 5 ms.
Sent frames come back in CAN_RX flagged "returned", refused ones "rejected". CAR_STATE is not sent: `gate.h` gives no
access to speed, pedals or cruise, and the phone can decode the raw CAN_RX frames with opendbc.

**Releasing the relay on link loss.** A dead link also stops the CAN_TX frames, so the gate releases the relay after 1 s
(`GATE_HOST_QUIET_US`). If only the heartbeats stop, the gate's heartbeat timeout releases it, as panda (4 to 5 s with
ignition on). `node_set_link_release_us` releases it that long after the last heartbeat. It is off unless the platform turns
it on. It trades the stock system coming back sooner against a mode change on every short Wi-Fi outage.

## Limits

- Anyone on the network can keep a new phone from connecting by flooding HELLOs. The rate limits here do not protect a
  running session from a flood that fills the platform's receive queue before `node.c` sees it: on the ESP32 any device on
  the network can push out real heartbeats that way, with junk that needs no key, and controls then drop and the relay
  releases. It fails towards the stock car, but it is an influence from outside.
- Someone who sees the traffic can flood with the session number and crowd out the real phone. Controls then drop.
- The rate limits and the 300 ms figure were not tuned on an ESP32. The cost of one tag check there is not measured.
