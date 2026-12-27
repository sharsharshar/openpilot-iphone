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
| Car mode: relay intercepts, heartbeat count and `heartbeat_lost` reset | main.c:74-80 | same. Also refused unless built with `GATE_CAR_TX_ENABLED` | stricter |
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
| 0xf3 heartbeat: counter and lost flag reset, engaged stored | main_comms.h:383-393 | `gate_heartbeat` | same |
| 0xf8 heartbeat checks can be turned off outside car modes | main_comms.h:399-403, main.c:187-189 | cannot be turned off | stricter |
| Controls end within seconds when the host goes quiet | main.c:195-222 | also within `GATE_LINK_STALE_US` (300 ms). Controls entered without a fresh heartbeat end at once | stricter |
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
| RX overwrite mode, bus-off and ACK-error core reset, health counters | llfdcan.h:200, fdcan.h:24-34, 76-83 | none. No counter for dropped forwards either | MISSING (HAL) |

## Hardware protections (nothing here replaces them)

| panda protection | panda | gate | status |
|---|---|---|---|
| MPU keeps the safety state read-only outside the safety code | llmpu.h:43-60, 64-78 | on each call, compares `controls_allowed` and the mode with what it left. Detects only, between calls only | MISSING |
| MPU stack guard | llmpu.h:70-72 | only what FreeRTOS offers | MISSING |
| Register read-back | registers.h:57-75 | none | MISSING |
| Clock check, interrupt rate and missing-interrupt checks, NVIC check, option bytes | main.c:238-242 | none | MISSING |
| CPU, RAM, flash self tests at boot and 8 Hz, ECC monitors, DMA checks | drivers/self_test.h, main.c:263 | none | MISSING |
| ADC self test and cross-check | main.c:373, harness.h:81-119 | none | MISSING |
| Relay pin read-back | harness.h:122-138 | none. The relay could be stuck and only the relay malfunction check would notice | MISSING |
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

## What the car sees

- **SILENT, relay released** (boot, heartbeat lost, fault, e-stop). Stock wiring. The camera talks to the car directly. The gate
  neither transmits nor acknowledges, and forwards nothing. This needs relay hardware whose unpowered state is exactly this.
- **Relay intercepting, controls dropped** (stale link, brake, heartbeat mismatch). Forwarding goes on as on panda. The camera
  messages openpilot replaces stay blocked, so the car gets at those addresses only what the phone sends, and only inactive
  commands pass. A phone problem never stops forwarding.
- **Relay intercepting, phone gone**. Nothing arrives at the replaced addresses until the heartbeat timeout releases the relay
  (up to 2 s ignition off, 5 s on). The car may show a lane-assist fault. panda does the same. Releasing earlier would be a
  stricter rule that is not implemented.
- **Entering a car mode** blocks the camera's messages at once, engaged or not. The host must keep sending the inactive versions.
- **Fault or e-stop while engaged**: the relay releases immediately, so steering stops and the camera's counters reappear.

## What the platform code must do (HAL)

- `set_relay(false)` is the unpowered state. A reset or hung chip must end there (pull-down on the driver, watchdog reset).
- `set_silent(true)`: listen-only, and drop anything still queued.
- The e-stop should also cut relay power in hardware. Software alone cannot work if the chip hangs.
- `now_us` is a free-running microsecond counter. `gate_tick` at least every 375 ms from `gate_init` on (aim for 10 ms),
  so call `gate_init` after slow start-up work such as joining Wi-Fi.
- One task calls the gate. HAL callbacks must not call back into it.
- Pass only data frames, in bus order, with classic DLC 9 to 15 turned into length 8. Set BRS per bus as panda does.
- Send heartbeats well inside 300 ms. After a stale drop the driver has to re-engage cruise.
- Build `gate.c` with the flags in `CMakeLists.txt`. It refuses to compile for an MCU without `-fsingle-precision-constant`.
