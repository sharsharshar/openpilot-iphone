# Bridge core

`node.c` is the part of the bridge that is the same on the ESP32 and in the simulator: link session, protocol, and the calls
into the safety gate. Platform duties are listed at the top of `node.h`. Tests: `tests/run_tests.sh`.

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
messages the session ends. This detects added delay only: a delay that was there at HELLO is not seen. The baseline may
rise 1 ms per second to allow for clock drift.

**PONG.** The bridge never sends PING, so every PONG it receives is refused. Otherwise its own PONG, sent back to it, would
pass the tag check and move the sequence window ahead of the phone.

**Sending.** HEALTH goes out every 100 ms and within 10 ms or so of a state change. CAN_RX is batched for up to 5 ms.
Sent frames come back in CAN_RX flagged "returned", refused ones "rejected". CAR_STATE is not sent: `gate.h` gives no
access to speed, pedals or cruise, and the phone can decode the raw CAN_RX frames with opendbc.

**Releasing the relay on link loss.** By default the relay releases when the gate's heartbeat timeout says so, as panda
(4 to 5 s with ignition on). `node_set_link_release_us` releases it earlier. It is off unless the platform turns it on.
It trades the stock system coming back sooner against a mode change on every short Wi-Fi outage.

## Limits

- Anyone on the network can keep a new phone from connecting by flooding HELLOs. A running session is not affected.
- Someone who sees the traffic can flood with the session number and crowd out the real phone. Controls then drop.
- The rate limits and the 300 ms figure were not tuned on an ESP32. The cost of one tag check there is not measured.
