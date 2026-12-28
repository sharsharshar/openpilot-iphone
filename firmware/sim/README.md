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
`relaystuck 0|1`, `mark`, `stats`, `quit`.

| file | what it is |
|---|---|
| `car.c` | a Ford on classic CAN. Picked only for testing, as upstream's Ford code takes curvature and acceleration as they are |
| `phone.py` | the app's link core (`link/opl_client.c`) with opendbc's Ford CarState and CarController |
| `test_e2e.py` | phone process against the bridge: failures, attacks, loss, with times |
| `full_chain.py` | recorded model outputs to car frames; commands outside the limits |

`phone.py` sends the safety mode until the bridge confirms it once, and never again by itself. The real app has no such
code yet.

## Times measured on loopback

Milliseconds from the event, minimum / median / maximum. Linux container, not an ESP32. Network delay adds to them.
"Silent" is how long the car got no steering message at all.

| event (engaged, ignition on) | runs | controls off | relay released | silent |
|---|---|---|---|---|
| phone process killed | 7 | 254 / 272 / 292 | 3976 / 4073 / 4666 | as relay |
| phone process frozen | 7 | 258 / 265 / 296 | 4096 / 4526 / 4872 | as relay |
| pipeline hangs, link alive | 7 | 409 / 426 / 442 | 4209 / 4580 / 5057 | as relay |
| network cut | 7 | 252 / 284 / 299 | 4369 / 4528 / 4847 | as relay |
| phone killed, ignition off | 7 | 251 / 269 / 295 | 965 / 1612 / 1850 | as relay |
| phone killed, `--link-release-ms 500` | 7 | 252 / 263 / 298 | 453 / 463 / 498 | 485 / 504 / 535 |
| e-stop | 5 | under 1 | under 1 | about 50 |
| second phone with the key | 5 | 4 / 4 / 9 | 4 / 4 / 9 | about 50 |
| withheld HELLO played | 5 | under 1 | under 1 | about 50 |
| brake pressed | 5 | 1 / 16 / 85 | stays | none |
| cruise off | 5 | 3 / 41 / 71 | stays | none |
| bridge firmware hangs for 1 s | 5 | 1001 | 1001 (not before the hang ends) | 1001 |
| board reset, 2 s to boot | 5 | 0 (assumed) | 0 (assumed) | none; phone reconnects after 2.0 s |

Where the relay releases, the last frame from the phone reaches the car before the event or within a few ms after it.
After brake or cruise off the phone goes on sending inactive commands.

## Not modelled

CAN arbitration, bus load, bit errors and bus-off. Relay switching time. ESP32 timing, Wi-Fi, and the cost of SHA-256
there. The power-off state of a real relay: the simulator assumes a reset releases it. The hardware has to make that true.
