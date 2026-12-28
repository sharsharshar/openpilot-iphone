# gate.c compared with panda

panda: commaai/panda `ef55610703fa71e4a36df4551742289ab880abc1`. Safety headers: commaai/opendbc
`38bf7e4dfdb7c31ef66bec2af7ef30f3ddf01331`, unmodified in `vendor/`. Line numbers are from those commits.

Status: **same**, **stricter**, **n/a** (not applicable on ESP32), **MISSING** (panda does it and this does not).
"HAL" means the platform code must do it. The gate cannot check that it does.

## Safety modes (board/main.c, board/main_comms.h)

| panda behaviour | panda | gate | status |
|---|---|---|---|
| Boot in SILENT, relay released | main.c:320, harness.h:151 | `gate_init` | same |
| Only one function changes the mode | main.c:30 | `apply_mode` | same |
| Unknown mode falls back to SILENT, hang if SILENT fails | main.c:38-43 | unknown mode: SILENT and `GATE_ERR_MODE`. SILENT failing latches a fault instead of hanging | same |
| Permanent fault forces SILENT | main.c:32, sys.h:62 (`PERMANENT_FAULTS` is 0, so none is permanent today) | every gate fault latches until `gate_init` and forces SILENT | stricter |
| Mode change resets safety state, `tx_blocked`, `rx_invalid` | main.c:45-46 | same | same |
| SILENT: relay released, controllers listen-only | main.c:50-53 | same | same |
| NOOUTPUT: relay released, not silent | main.c:54-58 | same | same |
| ELM327: diagnostics, OBD multiplexing | main.c:59-73 | never selectable | stricter |
| ALLOUTPUT (debug builds) | main_comms.h:237 | never selectable, `ALLOW_DEBUG` does not compile | stricter |
| Debug-only car modes (MG, PSA, BYD, ...) and debug-only params | safety.h registry, mode headers | not in the build | same as a panda release build |
| Car mode: relay intercepts, heartbeat count and `heartbeat_lost` reset | main.c:74-80 | `heartbeat_lost` reset. The count is not: only a heartbeat restarts it. Refused unless built with `GATE_CAR_TX_ENABLED`, unless `can_intercept` says yes (`GATE_ERR_HARDWARE`), and without a heartbeat younger than 300 ms (`GATE_ERR_HEARTBEAT`) | stricter |
| Controllers re-initialised on every mode change, queues cleared | main.c:82, can_common.h:123 | `set_silent(true)` on every change. **HAL** must drop queued frames there | same if the HAL does |
| 0xdc set safety mode | main_comms.h:237-239 | `gate_set_mode`. Also refused while faulted or with the e-stop pressed | stricter |
| 0xdf alternative experience only outside car modes | main_comms.h:256-263 | `gate_set_alternative_experience`. No mode header at this commit reads the value | same |

## Heartbeat and tick (board/main.c)

| panda behaviour | panda | gate | status |
|---|---|---|---|
| 8 Hz tick, 1 Hz part every 8th | main.c:116, 162 | own clock: `gate_tick` runs the 1 Hz part once per second | same |
| Heartbeat counter counts seconds, saturates | main.c:182-184 | same | same |
| `safety_heartbeat_check`: controls end after 3 passes without "engaged" | main.c:195-197 | same | same |
| Timeout 5 s with ignition, 2 s without (in passes, so 4 to 5 s and 1 to 2 s) | main.c:112-113, 201 | same | same |
| On timeout: `heartbeat_lost` in car modes, engaged cleared, SILENT | main.c:211-222 | same | same |
| 0xf3 heartbeat: counter and lost flag reset, engaged stored | main_comms.h:383-393 | `gate_heartbeat`. It also takes the heartbeat's age, for the 300 ms rule only | same |
| 0xf8 heartbeat checks can be turned off outside car modes | main_comms.h:399-403, main.c:187-189 | cannot be turned off | stricter |
| Controls end within seconds when the host goes quiet | main.c:195-222 | also `GATE_LINK_STALE_US` (300 ms) after the last heartbeat was sent, as far as the node can tell (worst case below). Controls entered without a fresh heartbeat end at once | stricter |
| Loop watchdog, 375 ms, temporary fault | main.c:139, 326, simple_watchdog.h | checked on every gate call. Latches and forces SILENT. The call that finds it does nothing else | stricter |
| Relay malfunction seen by the tick | main.c:141-148 | checked right after the frame. Latches, SILENT, that frame is not forwarded. panda keeps the relay intercepting and blocks tx and forwarding | stricter |
| `safety_tick` at 1 Hz: lagging or invalid RX checks end controls | main.c:254-256 | same | same |
| Redundancy mismatch is a temporary fault, seen at 1 Hz | main.c:257-259 | seen after every hook and tick. Latches and forces SILENT | stricter |
| CAN ignition cleared after 2 s without its message | main.c:245-251 | same | same |
| Ignition is line or CAN | main.c:178 | `gate_set_ignition_line` or CAN. **HAL** must sense a line if there is one | same |
| Siren on heartbeat loss or power loss while engaged | main.c:127-133, 206-208 | no alert at all. The phone or platform must warn the driver | MISSING |
| Harness orientation change re-initialises CAN and mode | main.c:151-159 | no orientation detection, wiring is fixed | n/a |
| Tick timer drift check | main.c:163-167 | none. `now_us` is trusted | MISSING |
| Power save, bootkick, fan, IR, LEDs, sound | main.c:136-138, 169-179, 224-233 | none | n/a |

## Transmit, receive, forward (drivers/can_common.h, drivers/fdcan.h, can_comms.h)

| panda behaviour | panda | gate | status |
|---|---|---|---|
| Host frames pass `safety_tx_hook` | can_comms.h:98, can_common.h:162-169 | `gate_can_tx` | same |
| Bus number checked after the hook | can_common.h:170 | bus, length and address range checked before any table lookup | stricter |
| Refused frame counted and echoed back as rejected | can_common.h:176-181 | counted, `GATE_TX_BLOCKED` returned. Echo is the host link's job | same decision |
| Full queue counted as overflow | can_common.h:172 | `GATE_TX_QUEUE_FULL` | same |
| Per-packet checksum from host to the CAN controller | can_common.h:153-160, fdcan.h:101 | none. The link's HMAC covers the network leg only, not RAM | MISSING |
| Order: forward decision, rx hook, forward, ignition hook | fdcan.h:201-221 | `gate_on_can_rx` | same |
| Forwarded frames skip the tx hook | fdcan.h:217 | same | same |
| Forwarding 0 to 2 and 2 to 0, replaced messages blocked, mode `fwd` hook | safety.h `get_fwd_bus`, `fwd_hook_copy` | same code | same |
| Sent frames echoed to host | fdcan.h:125-142 | **HAL** | n/a |
| Extended and standard IDs matched alike by the safety tables | helpers.h `msg_matches` | same | same |
| `canfd_auto`, BRS enabled per bus once a BRS frame is seen | fdcan.h:113-118, 227-231 | FD flag passed through. `gate_frame_t` has no BRS flag: **HAL** | HAL |
| Remote frames accepted by the controller | llfdcan.h:188-189 | **HAL** must drop RTR and error frames: the gate would read them as data | HAL |
| RX overwrite mode, bus-off and ACK-error core reset, health counters | llfdcan.h:200, fdcan.h:24-34, 76-83 | no per-bus counters. Failed forwards are counted (`fwd_failed`), a bus-off hold must show in `can_intercept`, and silence and failed forwards release the relay (below) | MISSING (HAL) |

## Hardware protections (nothing here replaces them)

| panda protection | panda | gate | status |
|---|---|---|---|
| MPU keeps the safety state read-only outside the safety code | llmpu.h:43-60, 64-78 | on each call, compares `controls_allowed` and the mode with what it left. Detects only, between calls only | MISSING |
| MPU stack guard | llmpu.h:70-72 | only what FreeRTOS offers | MISSING |
| Register read-back | registers.h:57-75 | none | MISSING |
| Clock check, interrupt rate and missing-interrupt checks, NVIC check, option bytes | main.c:238-242 | none | MISSING |
| CPU, RAM, flash self tests at boot and 8 Hz, ECC monitors, DMA checks | drivers/self_test.h, main.c:263 | none | MISSING |
| ADC self test and cross-check | main.c:373, harness.h:81-119 | none | MISSING |
| Relay pin read-back | harness.h:122-138 | none. A relay that stays closed is seen from the traffic: the joined wires rule below, and panda's relay malfunction check. One that stays open while released is not seen | MISSING |
| Two copies of the safety state and decisions | safety.h | kept (same code). Same core, same RAM, no lockstep. panda has no hardware lockstep either | same |

## What one ESP32 loses

- No memory protection of the safety state, no self tests, no read-back, no clock cross-check. A bit flip or a wild write
  outside `controls_allowed` and the mode is caught only if it makes the two copies disagree.
- Wi-Fi, TCP/IP, the key and the safety code share one chip and one address space.
- No process behind it. panda's safety code has MISRA checks, 100 % line and branch coverage and mutation tests upstream, and
  the hardware it runs on follows ST's safety manual (UM2331). `gate.c` has tests only: no review, no MISRA check, no certification.
- Classic ESP32, S2, S3, C3 and H2 have one CAN controller: they cannot sit between camera and car. C6 has two (classic CAN only),
  C5 has two with CAN FD, P4 has three classic (ESP-IDF 5.5.1 `soc_caps.h`). CAN FD cars need FD hardware.
- Relay, harness, ignition sense and the unpowered default are whatever is wired. None of it is checked.

## Rules panda does not have

All only tighten. While the relay intercepts, each of the first five ends in SILENT, which releases it. The reason is kept
in `release_reason` (status and HEALTH). The times are compile-time constants in `gate.h`; 0 turns the three marked * off.

| rule | default | reason |
|---|---|---|
| `can_intercept` says no, asked before a car mode, before the relay closes and on every tick | | `GATE_REL_HARDWARE` |
| Nothing received on bus 0, or nothing on bus 2 * | `GATE_BUS_QUIET_US` 500 ms | `GATE_REL_BUS_QUIET` |
| Forwards towards one bus fail in a row * | `GATE_FWD_FAIL_MAX` 10 | `GATE_REL_FWD_FAIL` |
| No host frame accepted and queued, so that the camera's messages reach the car again * (refused frames: below) | `GATE_HOST_QUIET_US` 1 s, `GATE_HOST_REFUSED_US` 5 s | `GATE_REL_HOST_QUIET` |
| `SAFETY_BODY` is not selectable (`GATE_ERR_MODE`) | | |
| Joined wires: the same frames arrive on bus 0 and bus 2. Latches `GATE_FAULT_RELAY_MALFUNCTION` | see below | `GATE_REL_FAULT` |
| A car mode without a fresh heartbeat is refused; the e-stop makes the last heartbeat count no more | 300 ms | |

The quiet and forwarding clocks start when the relay closes and are not restarted by asking for the same mode again.

Joined wires. 30 ms after the relay closes (contact travel and bounce; signal relays are specified around 10 ms, none was
measured here), 8 frames that each arrived on both buses (id and data) within 5 ms, all within 50 ms and with 3 different
ids, latch the fault. On a busy bus that takes a few ms after the 30. One or two messages that are really the same on both
sides never count enough ids. It does not see a stuck relay on a bus with fewer than 3 ids, and it relies on a controller
not receiving its own transmissions. Tested with addresses and lengths from opendbc's DBCs and made-up payloads, not with a
recording of a car.

Heartbeat age, worst case. The node bounds each heartbeat's age from its echo of a bridge message (`link/PROTOCOL.md`,
"Message age"), never below the true age for a phone clock up to 976 ppm fast. So controls end at the latest **300 ms**
after the phone sent the last heartbeat the bridge accepted, plus the few ms until the gate is next called. The phone stops
heartbeats 150 ms after its pipeline's last good step, so that is at most 450 ms after the step. The price: the age
includes the delay of the echoed bridge message, and controls drop once the round trip nears 250 ms, or 200 ms when one
heartbeat is lost (50 ms less for each one lost in a row).

Refused frames and the host-quiet rule. "The host sends nothing" and "the mode refuses" are told apart. A refused, well
formed frame at an address, bus and length of the mode's transmit list:

* counts like an accepted one if the mode replaces that camera message (`check_relay`, bus 0) and `safety_fwd_hook` passes
  it at the moment. Tesla in Autopark or Summon refuses every host frame and forwards the camera's, and keeps the relay.
* otherwise puts the release off while such frames keep coming (1 s after the last), at most `GATE_HOST_REFUSED_US` (5 s)
  after the last accepted frame. A Nissan Altima that is not engaged has its steering frame refused while the driver turns
  the wheel; a turn of a few seconds keeps the mode, one that goes on for 5 s without an accepted frame still releases it.

Frames outside the list never count. panda keeps the mode through all of these.

`SAFETY_BODY` (comma's robot) cannot be selected: bus 0 only and nothing forwarded, so the bus-quiet rule released it
500 ms after it was set.

Modes and the bus-quiet rule. Every other selectable car mode was checked against what opendbc (pinned commit) names on
buses 0 and 2 for each platform that uses it: safety RX checks, CarState and radar parsers, and the camera messages the
mode replaces (`check_relay` on bus 0, which the camera sends on bus 2). Every platform has something on bus 2 by the last
of these at least. Two groups rest on less than a named periodic message, and only a car can settle them:

* Honda Bosch with a radar (ACURA_MDX_4G, ACURA_RDX_3G and others without blind spot monitoring): opendbc reads nothing on
  bus 0, the powertrain is bus 1. Bus 0 is the radar side of ACC-CAN, to which opendbc's comment says B-CAN is forwarded.
* GM with the ASCM harness: nothing is forwarded, and bus 2 is the chassis bus, on which opendbc reads nothing and only
  sends the brake command. That it carries traffic is assumed.

A platform whose bus 0 or bus 2 turns out silent for 500 ms cannot keep its mode.

## What the car sees

- **SILENT, relay released** (boot, any release above, heartbeat lost, fault, e-stop). Stock wiring. The camera talks to the
  car directly. The gate neither transmits nor acknowledges, and forwards nothing. This needs relay hardware whose unpowered
  state is exactly this.
- **Relay intercepting, controls dropped** (stale link, brake, heartbeat mismatch). Forwarding goes on as on panda. The camera
  messages openpilot replaces stay blocked, so the car gets at those addresses only what the phone sends, and only inactive
  commands pass. This lasts only while the host keeps sending: after 1 s without an accepted frame the relay is released
  (up to 5 s if the mode is refusing the host's frames, see above).
- **Phone gone, or its frame building dead**. Nothing arrives at the replaced addresses for up to 1 s, then the relay is
  released. panda keeps them blocked until the heartbeat timeout (up to 2 s ignition off, 5 s on), and for ever if only the
  frames stop. The car may show a lane-assist fault.
- **Entering a car mode** blocks the camera's messages at once, engaged or not. The host must send the inactive versions.
- **The camera's own safety functions** (automatic emergency braking, forward collision warning, lane keeping) may be
  blocked for as long as the relay intercepts, engaged or not, because their messages can be among the replaced ones. Which
  ones depends on the car, the mode and its parameter. Honda Nidec forwards the camera's brake message 0x1FA only while the
  camera flags an AEB request and asks for at least as much braking as the host. Treat stock AEB as not available until it has
  been shown for the car in question. Nothing here has tested it.
- **Fault or e-stop while engaged**: the relay releases immediately, so steering stops and the camera's counters reappear.

## What the platform code must do (HAL)

- `set_relay(false)` is the unpowered state. A reset or hung chip must end there (pull-down on the driver, watchdog reset).
- `can_intercept`: bus 0 and bus 2 both exist and can receive, and can send once not silent. No during a bus-off hold, with a
  controller missing, on a one-controller chip. Listen-only because of `set_silent(true)` is not a no.
- `can_send` returns false when the frame was not queued. A controller must never deliver its own transmissions back.
- `set_silent(true)`: listen-only, and drop anything still queued.
- The e-stop should also cut relay power in hardware. Software alone cannot work if the chip hangs.
- `now_us` is a free-running microsecond counter. `gate_tick` at least every 375 ms from `gate_init` on (aim for 10 ms),
  so call `gate_init` after slow start-up work such as joining Wi-Fi.
- One task calls the gate. HAL callbacks must not call back into it.
- Pass only data frames, in bus order, with classic DLC 9 to 15 turned into length 8. Set BRS per bus as panda does.
- Send heartbeats well inside 300 ms and pass their age. After a stale drop the driver has to re-engage cruise.
- A car mode needs a heartbeat first, and host frames at least once a second to stay, accepted ones (see above).
- Build `gate.c` with the flags in `CMakeLists.txt`. It refuses to compile for an MCU without `-fsingle-precision-constant`.
