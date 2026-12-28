# ESP32 bridge firmware

`firmware/node` and `firmware/gate` with a platform layer for ESP-IDF 5.5.1. The same sources build for esp32, esp32s2,
esp32s3, esp32c5, esp32c6 and esp32p4.

**Nothing here has run on real hardware.** No ESP32, CAN transceiver, relay, Wi-Fi, USB cable, Mac or iPhone was used.
See "What was checked" at the end.

## Which chip do you have

    esptool.py -p /dev/cu.usbserial-XXXX chip_id

| chip | CAN controllers | CAN FD | native USB | radio | can sit between camera and car |
|---|---|---|---|---|---|
| esp32 (classic) | 1 | no | no | Wi-Fi | no |
| esp32s2 | 1 | no | yes | Wi-Fi | no |
| esp32s3 | 1 | no | yes | Wi-Fi | no |
| esp32c5 | 2 | yes | no | Wi-Fi, also 5 GHz | two buses, CAN FD |
| esp32c6 | 2 | no | no | Wi-Fi | two buses, classic only |
| esp32p4 | 3 | no | yes | none | three buses, classic only |

From `components/soc/<chip>/include/soc/soc_caps.h` of ESP-IDF 5.5.1 (`SOC_TWAI_CONTROLLER_NUM`, `SOC_TWAI_SUPPORT_FD`,
`SOC_USB_OTG_SUPPORTED`, `SOC_WIFI_SUPPORTED`).

* **One CAN controller** (classic ESP32, S2, S3): the bridge cannot forward between camera and car. It refuses to energise
  the relay and keeps the controller listen-only. It can read a car bus, run the link and drive the demo servo.
  `CONFIG_OPL_CAN_TX_SINGLE_BUS` lets a bench setup transmit on bus 0, still without the relay.
* **A classic-only controller on a CAN FD bus** destroys the FD frames with error frames as soon as it is not
  listen-only. Do not connect one to an FD car in a car mode. A CAN FD frame asked of such a chip is refused, counted
  (`fd_refused` in the status line) and logged. The phone gets no echo for it.
* **External CAN FD controller**: not supported. It would plug into `main/can_bus.c` as another kind of bus (listen-only
  start, send, receive, flush, bus-off report).
* **esp32c5**: ESP-IDF warns that its listen-only mode may not work with more than two nodes on a bus (IDF-13059).
  Treat "SILENT" on a C5 as unproven.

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
WPA2 and WPA3 are both offered. Without a password of 8 to 63 characters no access point starts.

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

| signal | esp32 | esp32s3 (and s2) | esp32c6 | esp32c5 | esp32p4 |
|---|---|---|---|---|---|
| relay driver (high = intercept) | 26 | 4 | 18 | 4 | 20 |
| e-stop input | 27 | 5 | 19 | 5 | 21 |
| status LED | 2 | 2 | 2 | 6 | 1 |
| CAN0 TX, car side | 21 | 6 | 20 | 8 | 22 |
| CAN0 RX, car side | 22 | 7 | 21 | 9 | 23 |
| CAN2 TX, camera side | none | none | 22 | 10 | 32 |
| CAN2 RX, camera side | none | none | 23 | 23 | 33 |
| CAN1 TX / RX, third bus | none | none | none | none | 46 / 47 |
| demo servo | 25 | 8 | 3 | 24 | 2 |
| ignition sense (optional) | none | none | none | none | none |

**CAN transceiver**, one per bus: a 3.3 V part (SN65HVD230, TJA1051T/3 or similar). TXD and RXD to the pins above, CANH
and CANL to the bus, common ground. Put 10 kOhm from TXD to 3.3 V so the bus stays quiet while the pin floats in reset.
Many breakout boards have a 120 Ohm resistor across CANH and CANL: remove it on a car, the car's bus is already
terminated.

**Relay**: its contacts carry CANH and CANL between camera and car (two poles). Not powered must mean connected through.
Powered means split, with CAN0 on the car side and CAN2 on the camera side. Drive it through a transistor or MOSFET with
a 10 kOhm pull-down on its input and a flyback diode on the coil. The pin must never drive the coil directly. Sharing
the camera's plug takes a car-specific harness; the OBD port alone cannot intercept.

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

| | |
|---|---|
| Boot and reset | Relay pin low first thing. The external pull-down covers the time before that |
| Gate task | Highest priority, pinned to core 1 on dual-core chips; radio and network stack on core 0. Runs every 1 ms |
| Network | Separate tasks and two queues. The gate task never waits for them |
| Hardware watchdog | RTC watchdog, 200 ms, fed only at the end of a gate pass; resets the whole chip |
| Panic | A wrapper drops the relay pin before the panic handler prints, then the chip reboots |
| Brown-out | ESP-IDF's detector resets the chip. The relay coil should drop by itself |
| CAN | Listen-only until the gate says otherwise. Every mode change remakes the controller, so nothing queued survives |
| Stuck transmit | A frame not sent within 100 ms is dropped with the whole queue, not sent late |
| Bus-off | No automatic recovery. Gate to SILENT, listen-only for 1 s, then the phone has to set the mode again |
| Updates | One application slot, no OTA |

Weak points: one chip holds Wi-Fi, key and safety code with no memory protection (`firmware/gate/PANDA_PARITY.md`). The
relay is not read back. A software watchdog cannot help if the relay or its driver sticks.

## Tests

    . ~/esp/esp-idf/export.sh        # plus qemu-system-xtensa: python $IDF_PATH/tools/idf_tools.py install qemu-xtensa
    tools/test.sh /tmp/fw PY=<python of firmware/sim> OPENDBC=<pinned clone>

* Builds every chip, and checks that car transmit without a key is refused.
* Self-test (`CONFIG_OPL_SELFTEST`): 24 scripted drives of 5 s each (CAN from a simulated car, protocol datagrams,
  losses, replays, e-stop, stalls) through node and gate on the emulated Xtensa CPU. Every output goes into a hash per
  step, compared with the same script run natively.
* End to end: the normal firmware in QEMU, with a simulated car inside and QEMU's Ethernet instead of Wi-Fi, driven over
  UDP by `firmware/sim/phone.py`.

## What was checked

Run on Linux with QEMU 9.0.0 (Espressif build):

* Self-test on esp32 and esp32s3, car modes allowed, and on esp32 locked: no step differs from the native run.
* End to end on esp32: engage, drive, phone killed, gate task hung, panic.

Compiled only: everything that touches hardware. That is the CAN driver code (QEMU has no TWAI, a build with it crashes
there), Wi-Fi, USB NCM, DHCP, servo, LED, e-stop, relay pin, and every chip other than esp32 and esp32s3.

Not tested at all:

* The RTC watchdog. QEMU did not act on it: the hung gate task was caught by ESP-IDF's task watchdog after 5 s. On a
  board, check this first: halt the gate task and see the reset within 200 ms.
* Timing. QEMU's cycle counts and delays say nothing about the chip.
* Bus-off handling, remaking the CAN controller, brown-out, pin states during reset.
