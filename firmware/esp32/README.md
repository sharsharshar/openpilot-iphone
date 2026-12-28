# ESP32 bridge firmware

**Parked since 2026-12-28.** The car demo will use a red panda for control. The last full run of `tools/test.sh` was before the
final change to `../node/node.c`; the host and simulator tests passed after it. One gap is
left: `../node/tests/mutate.py` catches 56 of 57 broken rules, because no test notices when the clock margin on a carried
heartbeat age is removed, so that script and `../sim/run_tests.sh` exit with an error.

`firmware/node` and `firmware/gate` with a platform layer for ESP-IDF 5.5.1. The same sources build for esp32, esp32s2,
esp32s3, esp32c3, esp32c5, esp32c6 and esp32p4.

**Nothing here has run on real hardware.** No ESP32, CAN transceiver, relay, Wi-Fi, USB cable, Mac or iPhone was used.
See "What was checked" at the end.

## Which chip do you have

    esptool.py -p /dev/cu.usbserial-XXXX chip_id

| chip | CAN controllers | CAN FD | native USB | radio | can sit between camera and car |
|---|---|---|---|---|---|
| esp32 (classic) | 1 | no | no | Wi-Fi | no |
| esp32s2 | 1 | no | yes | Wi-Fi | no |
| esp32s3 | 1 | no | yes | Wi-Fi | no |
| esp32c3 | 1 | no | no | Wi-Fi | no |
| esp32c5 | 2 | yes | no | Wi-Fi, also 5 GHz | two buses, CAN FD, see the warning below |
| esp32c6 | 2 | no | no | Wi-Fi | two buses, classic only |
| esp32p4 | 3 | no | yes | none | three buses, classic only |

From `components/soc/<chip>/include/soc/soc_caps.h` of ESP-IDF 5.5.1 (`SOC_TWAI_CONTROLLER_NUM`, `SOC_TWAI_SUPPORT_FD`,
`SOC_USB_OTG_SUPPORTED`, `SOC_WIFI_SUPPORTED`).

* **One CAN controller** (classic ESP32, S2, S3, C3): the bridge cannot forward between camera and car. Every car mode is
  refused (`GATE_ERR_HARDWARE`), the relay is never energised and the controller stays listen-only. It can read a car bus,
  run the link and drive the demo servo. It cannot transmit on CAN at all.
* **A classic-only controller on a CAN FD bus** destroys the FD frames with error frames as soon as it is not
  listen-only. Do not connect one to an FD car in a car mode. A CAN FD frame asked of such a chip is refused, counted
  (`fd_refused` in the status line) and logged. The phone gets no echo for it.
* **External CAN FD controller**: not supported. It would plug into `main/can_bus.c` as another kind of bus (listen-only
  start, send, receive, flush, bus-off report).

## Listen-only

"SILENT" means nothing on the wire only if the controller's listen-only mode does.

* **esp32, s2, s3, c3**: as built by the hardware, a listen-only controller still sends dominant error frames when it sees
  an error. ESP-IDF's workaround `CONFIG_TWAI_ERRATA_FIX_LISTEN_ONLY_DOM` puts it in the error passive state. Its Kconfig
  lives in the legacy `driver` component, so `main/CMakeLists.txt` keeps that component in the build (no legacy driver code
  is linked). `can_bus.c` stops the build without the option, and `tools/test.sh` looks for it in `sdkconfig.h` and in the
  linked code. Whether it works on a board is not tested.
* **esp32c5: do not connect it to a car.** ESP-IDF 5.5.1 says its listen-only mode may not work when more than two nodes
  on a bus acknowledge each other (IDF-13059), and a car bus has many. There is no workaround in this firmware. The build
  and the boot log warn. Safe without a test: a bench bus of your own. Before any car: a bench bus with three nodes, the C5
  listen-only, the other two exchanging frames, and errors injected; a scope or analyser must show that the C5 never drives
  the bus. A transceiver held in its hardware silent mode (for example the S pin of a TJA1051 tied high) cannot drive the
  bus whatever the chip does, but the firmware does not know about it: use that for reading only, never in a car mode.
* **esp32c6, p4**: no such erratum is named by ESP-IDF 5.5.1. Not tested either.

## On a Mac

Once:

    brew install cmake ninja dfu-util python3
    mkdir -p ~/esp && cd ~/esp
    git clone -b v5.5.1 --recursive --depth 1 --shallow-submodules https://github.com/espressif/esp-idf.git
    ./esp-idf/install.sh esp32,esp32s3

In every new terminal, then in this folder:

    . ~/esp/esp-idf/export.sh
    cd <repository>/firmware/esp32
    openssl rand -hex 32 > secrets.key          # the link key; the phone app needs the same file, named opl.key
    openssl rand -base64 12 > secrets.wifi      # the access point password
    ls /dev/cu.*                                # find the board: usbserial-*, SLAB_USBtoUART, wchusbserial*, usbmodem*
    idf.py set-target esp32                     # or esp32s3, and so on
    idf.py -p /dev/cu.usbserial-XXXX flash monitor

Leave the monitor with Ctrl+]. `secrets.*` and `sdkconfig` are ignored by git. The key and the password are stored in
plain text in flash. If no port shows up, try another cable first (many carry power only), then the driver of the USB
serial chip on the board. These commands were not run on a Mac.

Options are under `idf.py menuconfig`, menu "openpilot link bridge". After `set-target` they return to their defaults.

The first boot should say "car modes are locked in this build". A locked build can use SILENT and NOOUTPUT only.

### Car transmit

`CONFIG_OPL_CAR_TX_ENABLED` is off by default. Turning it on lets the firmware steer and brake a car. The build stops
without a key in `secrets.key`. Do not set `GATE_CAR_TX_ENABLED` by hand; the build refuses that.

## Phone link

The protocol is `link/PROTOCOL.md`, UDP port 47800, on both transports. The bridge's DHCP server gives the phone an
address and no router and no DNS server, so that iOS can keep using cellular for everything else.

**Wi-Fi** (default). Join "opl-bridge" on the phone, give the app the address 192.168.4.1 and allow Local Network access.
WPA3 only, with protected management frames, so that nobody can disconnect the phone without the password. Without a
password of 8 to 63 characters no access point starts. No iPhone has joined it yet.

**USB Ethernet (NCM)**, chips with native USB (S2, S3, P4): `idf.py menuconfig`, transport "USB Ethernet". Plug the phone
into the native USB port (on S3 boards the one marked USB, not UART). Bridge address 192.168.7.1.

* The first build downloads `espressif/esp_tinyusb` 1.7 from the ESP component registry.
* DHCP: an iPhone's Ethernet setting is "automatic" by default and asks for a lease. Without a server it would only have
  a self-assigned 169.254 address, so the bridge runs one. How iOS behaves with this board is not tested.
* A user report says NCM on an ESP32-S3 does not survive an iPhone suspend and resume
  (https://developer.apple.com/forums/thread/772812). Test that early.
* The phone is the USB host, so it powers the board and its port is taken. Charging at the same time needs a hub with
  power delivery, which is not tested.
* TinyUSB takes over the USB pins. Flash and read the console through the UART port, or hold BOOT while resetting.

## Wiring

Default pins. All are options in `menuconfig`; -1 means not connected. Check them against your board's pinout.

| signal | esp32 | esp32s3 (and s2) | esp32c3 | esp32c6 | esp32c5 | esp32p4 |
|---|---|---|---|---|---|---|
| relay driver (high = intercept) | 26 | 4 | 4 | 2 | 1 | 20 |
| e-stop input | 27 | 5 | 5 | 19 | 5 | 21 |
| status LED | 2 | 2 | 10 | 18 | 6 | 1 |
| CAN0 TX, car side | 21 | 6 | 6 | 20 | 8 | 22 |
| CAN0 RX, car side | 22 | 7 | 7 | 21 | 9 | 23 |
| CAN2 TX, camera side | none | none | none | 22 | 10 | 32 |
| CAN2 RX, camera side | none | none | none | 23 | 23 | 33 |
| CAN1 TX / RX, third bus | none | none | none | none | none | 46 / 47 |
| demo servo | 25 | 8 | 3 | 3 | 24 | 2 |
| ignition sense (optional) | none | none | none | none | none | none |

**CAN transceiver**, one per bus: a 3.3 V part (SN65HVD230, TJA1051T/3 or similar). TXD and RXD to the pins above, CANH
and CANL to the bus, common ground. Put 10 kOhm from TXD to 3.3 V so the bus stays quiet while the pin floats in reset.
Many breakout boards have a 120 Ohm resistor across CANH and CANL: remove it on a car, the car's bus is already
terminated.

**Relay**: its contacts carry CANH and CANL between camera and car (two poles). Not powered must mean connected through.
Powered means split, with CAN0 on the car side and CAN2 on the camera side. Parts that are not optional:

* a logic-level N-channel MOSFET (fully on at 3.3 V) as the driver, never the pin on the coil,
* a 2.2 to 4.7 kOhm pull-down from its gate to ground, so that a pin that floats or is weakly pulled up stays off,
* a flyback diode across the coil, and the second e-stop contact in series with the coil (below).

The default relay pins, from the pin tables of Espressif's hardware design guidelines (read, not measured):

| chip, GPIO | internal pull at / after reset | notes |
|---|---|---|
| esp32 26 | none / none | not a strapping pin |
| esp32s2 4 | none listed (input enabled at reset) | not a strapping pin |
| esp32s3 4 | none / none | the table lists a 60 us low glitch at power-up: low is "released" |
| esp32c3 4 | none | not a strapping pin |
| esp32c6 2 | none / none | not a strapping pin, no JTAG or USB function |
| esp32c5 1 | none / none | XTAL_32K_N: not on a board with a 32 kHz crystal fitted |
| esp32p4 20 | none / none | not a strapping pin |

**Bench step, before the relay ever touches a car wire**: relay supply on, scope on the MOSFET gate and a meter across the
contacts, then power-on, the reset button, a whole `idf.py flash`, a brown-out (lower the 5 V slowly) and unplugging. The
gate voltage must stay below the MOSFET's threshold and the contacts must not move. Repeat with your own board: a devkit
may have an LED or another part on the pin.

Choosing another relay pin: it has to reach a header of your board; no pull-up at or after reset in the chip's datasheet
(pin overview table); not a strapping, USB, JTAG or console pin, and not wired to flash or PSRAM. On esp32c6 the datasheet
gives GPIO10 and GPIO11 to the QFN40 package only, so chips and modules with built-in flash (ESP32-C6FH4, FH8) do not have
them; GPIO18 to 23 have a pull-up at reset.

**E-stop**: a latching mushroom button with two normally closed contacts.

    contact 1:  e-stop input pin ---[ NC ]--- GND            (internal pull-up, add 10 kOhm to 3.3 V for a long cable)
    contact 2:  relay coil supply ---[ NC ]--- relay coil    (cuts the relay even if the chip is dead)

Pressed, unplugged or cut wire all read as pressed. It acts at once; release must hold 50 ms, and then the phone has to
set the safety mode again. Contact 2 is not optional in a car: software cannot release anything on a hung or broken chip.
On a bare board with nothing on the e-stop pin the bridge reads "pressed"; put a wire from the pin to GND for the bench.

**Ignition**: without a sense pin the gate uses the car's CAN ignition signal where the safety mode has one. 3.3 V logic
only; never connect 12 V to a pin.

**Power**: a car needs a protected 12 V to 5 V supply. Not designed here.

**Status LED**: fast blink = fault. Two flashes a second = e-stop. On = relay intercepting (a short gap each second while
controls are off). 1 Hz = phone connected. Short flash each second = waiting.

## Without a car

The console prints every MODEL_CMD the phone sends:

    MODEL_CMD frame=12 curvature=0.00310 accel=0.20 v_ego=8.00 stop=0 valid=1 age_ms=40

A hobby servo on the demo pin follows the curvature (full deflection at 0.02 1/m, set
`CONFIG_OPL_SERVO_MAX_CURVATURE_E4`). It centres when commands are invalid or stop for 0.5 s. Power the servo from its
own 5 V, with a common ground. This works on a locked build.

## What the firmware does for safety

"Ran" says where the row's behaviour was executed. host: `tests/`, the real platform files, node and gate against stubs and
a model of the controllers, relay and car. QEMU: the esp32 firmware in the emulator, with a simulated car instead of CAN.
"Compiled" means exactly that. **No row ran on hardware.**

| | | ran |
|---|---|---|
| Boot and reset | Relay pin low first thing. The external pull-down covers the time before that | host; pin states at reset never observed |
| Gate task | Highest priority, pinned to core 1 on dual-core chips; radio and network stack on core 0. Runs every 1 ms | compiled; priority and core not checked |
| Network | Separate tasks and queues; the gate task never waits for them | host, QEMU; Wi-Fi and USB compiled |
| Junk on the network | Only HELLOs (2 slots) and datagrams with the session number from the phone's address and port (8 slots) reach the gate task | host; not against a real radio or lwIP's own queue |
| Listen-only | Until the gate says otherwise; erratum workaround on esp32, s2, s3, c3 | host model of the mode; the workaround only compiled |
| Mode change | Every change remakes the controller, so nothing queued survives | host |
| A relay the chip cannot back | `can_intercept`: no car mode, and release, unless buses 0 and 2 both exist, run and are not held | host |
| Bus-off | No automatic recovery. Relay released, listen-only and no car mode for 1 s, then the phone has to set the mode again | host |
| Stuck transmit | A frame not sent within 100 ms is dropped with the whole queue and treated as bus-off. A full queue releases sooner | host |
| Dead receive, relay that does not open, no CAN_TX (or only refused frames for 5 s) | The gate's rules (`firmware/gate/gate.h`) release the relay | host |
| Phone gone | Controls off at most 300 ms after its last heartbeat, relay released after 1 s | host, QEMU |
| Hardware watchdog | RTC watchdog, 200 ms, fed only at the end of a gate pass; resets the whole chip | compiled; the host test only counts feeds |
| Panic | A wrapper drops the relay pin before the panic handler prints, then the chip reboots | QEMU (simulated relay); the pin write compiled |
| Brown-out | ESP-IDF's detector resets the chip. The relay coil should drop by itself | never run |
| Updates | One application slot, no OTA | |

Weak points: one chip holds Wi-Fi, key and safety code with no memory protection (`firmware/gate/PANDA_PARITY.md`). The
relay is not read back: one that does not open is noticed only from frames arriving on both sides, one that does not close
again is not noticed. A software watchdog cannot help if the relay or its driver sticks. Whoever has the Wi-Fi password and
can sniff and forge the phone's address can still crowd out its heartbeats; controls then drop.

## Tests

    tests/run_tests.sh               # host test of the platform layer, a C compiler only
    python3 tests/mutate.py /tmp/m   # breaks platform rules one at a time; the host test must notice each
    . ~/esp/esp-idf/export.sh        # plus qemu-system-xtensa: python $IDF_PATH/tools/idf_tools.py install qemu-xtensa
    tools/test.sh /tmp/fw PY=<python of firmware/sim> OPENDBC=<pinned clone>

* `tools/test.sh` runs the two host tests, builds every chip, and checks that car transmit without a key and a build
  without the listen-only workaround are refused.
* Self-test (`CONFIG_OPL_SELFTEST`): 24 scripted drives of 5 s each (CAN from a simulated car, protocol datagrams,
  losses, replays, e-stop, stalls, a platform that cannot intercept or queue, a bus going quiet) through node and gate on
  the emulated Xtensa CPU. Every output goes into a hash per step, compared with the same script run natively.
* End to end: the normal firmware in QEMU, with a simulated car inside and QEMU's Ethernet instead of Wi-Fi, driven over
  UDP by `firmware/sim/phone.py`.

## What was checked

Run on Linux with QEMU 9.0.0 (Espressif build):

* Host test: bus-off and dead receive on either side, stuck transmit on either side, relay that does not open, no CAN_TX,
  phone death, app restart, junk flood, one controller.
* Self-test on esp32 and esp32s3, car modes allowed, and on esp32 locked: no step differs from the native run.
* End to end on esp32: engage, drive, phone killed, gate task hung, the reset and boot after it, panic and the boot after
  it. QEMU does not reset its peripherals with the chip, so the test unplugs the emulated network cable across the hang,
  and the QEMU build checks the Ethernet link only once: an alarm of the periodic check, left armed across the reset,
  crashed the next boot in `esp_timer_impl_init` (backtrace) or stalled it. With the cable alone that boot still failed in most
  runs, depending on when the hang came; with the once-only check it came up in all of 10, 4 of them with the cable left in. Both concern QEMU only.

Compiled only: everything that touches hardware, on every chip. The CAN driver calls (QEMU has no TWAI, a build with them
crashes there), Wi-Fi, USB NCM, DHCP, servo, LED, e-stop, relay pin. The host test runs `can_bus.c` against stubs that
assume how ESP-IDF's driver behaves.

Not tested at all:

* The RTC watchdog. QEMU did not act on it: the hung gate task was caught by ESP-IDF's task watchdog after 5 s. On a
  board, check this first: halt the gate task and see the reset within 200 ms.
* A boot after each kind of reset on a real chip. Check it on a board.
* Timing. QEMU's cycle counts and delays say nothing about the chip.
* Real bus-off, stuck transmit and listen-only behaviour, the errata workarounds, brown-out, pin states during reset.
