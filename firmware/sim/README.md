# Virtual bridge

`sim` is a "virtual ESP32": `node.c` and `gate.c` (car modes allowed) behind a UDP socket, with a simulated car on
in-process CAN buses. No ESP32, CAN hardware or car is involved.

    ./run_tests.sh PY=<python 3.11 or 3.12 with numpy pycapnp pycryptodome cffi> [OPENDBC=<clone>] [BUILD=<dir>] [REPEATS=N]
    ./build.sh && ./build/sim -k opl.key --loss 0.05 --delay 5 --jitter 20

`sim` options: `--loss P`, `--delay MS`, `--jitter MS` (keeps order), `--dup P`, `--reorder P` with `--reorder-ms MS`,
`--freeze-at S --freeze-for S` (the phone is not heard), `--link-release-ms MS`, `--ignition 0|1`, `--speed M/S`,
`--seed N`, `--seconds S`.

Commands on stdin: `cruise 0|1`, `brake 0|1`, `gas 0|1`, `speed V`, `estop 0|1`, `ignition 0|1`, `loss P`,
`freeze MS`, `stall MS` (held, then delivered), `cut MS` (both directions), `hang MS` (node not polled), `reboot MS`,
`relaystuck 0|1` (the relay stays open whatever the gate asks: both sides stay joined and hear each other), `dead0 0|1` and
`dead2 0|1` (nothing is received on that bus), `sendfail 0|1` (nothing can be queued), `cannot 0|1` (the platform's
`can_intercept` says no), `mark`, `stats`, `quit`.

| file | what it is |
|---|---|
| `car.c` | a Ford on classic CAN. Picked only for testing, as upstream's Ford code takes curvature and acceleration as they are |
| `phone.py` | the app's link core (`link/opl_client.c`) with opendbc's Ford CarState and CarController |
| `test_e2e.py` | phone process against the bridge: failures, attacks, loss, with times |
| `../node/tests/mutate.py` | run by `run_tests.sh` too: breaks `node.c` one rule at a time |
| `full_chain.py` | recorded model outputs to car frames; commands outside the limits |

`phone.py` waits for HEALTH to show a fresh heartbeat (`link_stale` 0), then sends the safety mode until the bridge
confirms it once, and never again by itself. The real app has no such code yet. `mute` on its stdin stops CAN_TX while the
heartbeats go on.

## Times measured on loopback

Milliseconds from the event, minimum / median / maximum. Linux container, not an ESP32. Network delay adds to them.
"Silent" is how long the car got no steering message at all.

| event (engaged, ignition on) | runs | controls off | relay released | silent | release reason |
|---|---|---|---|---|---|
| phone process killed | 7 | 249 / 274 / 295 | 985 / 994 / 999 | as relay | no CAN_TX |
| phone process frozen | 7 | 252 / 283 / 298 | 984 / 993 / 998 | as relay | no CAN_TX |
| pipeline hangs, link alive | 7 | 391 / 429 / 447 | 981 / 993 / 997 | as relay | no CAN_TX |
| network cut | 7 | 251 / 266 / 285 | 986 / 994 / 996 | as relay | no CAN_TX |
| phone killed, ignition off | 7 | 254 / 265 / 299 | 982 / 994 / 998 | as relay | no CAN_TX |
| phone killed, `--link-release-ms 500` | 7 | 249 / 277 / 291 | 449 / 477 / 491 | 475 / 514 / 536 | asked (the node) |
| heartbeats go on, CAN_TX stops | 5 | 986 / 992 / 997 | as controls | 1006 / 1023 / 1033 | no CAN_TX |
| nothing received on the camera side | 5 | 495 / 499 / 500 | as controls | about 60 | bus silent |
| nothing received on the car side | 5 | 492 / 493 / 497 | as controls | 51 / 63 / 75 | bus silent |
| nothing can be queued | 5 | 13 / 17 / 18 | as controls | about 50 | forwarding |
| a side cannot intercept | 5 | under 1 | under 1 | about 50 | hardware |
| relay stuck open while engaged | 5 | 8 / 8 / 9 | the gate releases, the wires were already joined | not measured | fault |
| relay stuck open at mode entry | 5 | not engaged | fault 30 / 30 / 31 after the mode was set | not measured | fault |
| e-stop | 5 | under 1 | under 1 | about 50 | e-stop |
| second phone with the key | 5 | 4 / 4 / 6 | 4 / 4 / 6 | about 50 | asked (HELLO) |
| withheld HELLO played | 5 | under 1 | under 1 | about 50 | asked (HELLO) |
| brake pressed | 5 | 8 / 46 / 64 | stays | none | |
| cruise off | 5 | 2 / 19 / 82 | stays | none | |
| bridge firmware hangs for 1 s | 5 | 1001 | 1001 (not before the hang ends) | 1001 | fault |
| board reset, 2 s to boot | 5 | 0 (assumed) | 0 (assumed) | none; phone reconnects after 2.0 s | |

Where the relay releases because the phone is gone, its last frame reaches the car before the event or within a few ms
after it. After brake or cruise off the phone goes on sending inactive commands. The "nothing received" rows are shorter
than 500 ms or equal to it because the clock starts at the last frame received, which was before the event.

These times have no network delay. With delay, "controls off" counted from when the phone dies can be later: the node times
a heartbeat from when it was sent as best it can, but it cannot see a delay every message had, and it takes up to 100 ms of
slowly grown delay for clock drift. The bound is 300 ms + 100 ms + the smallest one-way delay of the session after the last
heartbeat was sent (`../gate/PANDA_PARITY.md`). A host test with a delay that had crept to 95 ms and then jumped by 245 ms
kept controls 355 ms after the phone's death. The relay rules count from arrival at the bridge, so delay adds to them in full.

## Not modelled

CAN arbitration, bus load, bit errors and bus-off (only the gate's answer to `can_intercept` saying no). Relay switching time. ESP32 timing, Wi-Fi, and the cost of SHA-256
there. The power-off state of a real relay: the simulator assumes a reset releases it. The hardware has to make that true.
