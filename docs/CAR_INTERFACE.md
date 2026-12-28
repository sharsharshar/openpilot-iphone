# Connecting to a car: facts

Read on 2026-12-27, parts rechecked on 2026-12-28. Car data comes from commaai/opendbc commit 38bf7e4 (2026-12-26) and commaai/panda commit ef55610 (2026-12-26). The phone side of the link is in `experiments/car_link/RESEARCH.md`.

Marks: no mark means a source is named. **[inference]** is my reading, not a source. Nothing here was tried on a car or on ESP32 hardware.

## 1. What makes a car usable

A car is usable only if all of these hold.

1. Its steering (and, if wanted, speed) takes commands from messages on a CAN bus.
2. Those messages are not protected by a key you do not have.
3. You can get between the ECU that sends them (usually the camera) and the rest of the car.
4. Someone has worked out the messages and written the safety limits. In practice this means it is in opendbc.

A car that is not in opendbc is not a demo candidate. Adding one is a porting project (`docs/CAR_PORTING_CHECKLIST.md` in opendbc).

### Counts by brand

`opendbc/docs/CARS.md` lists 407 entries. An entry is a model, year range and option package, not a distinct vehicle. I computed the table from opendbc's own `get_all_car_docs()`. "CAN FD" means the platform has the brand's CAN FD flag (Hyundai `CANFD`, Ford `CANFD`, Honda `BOSCH_CANFD`, VW `MEB`) or, except for Ford, a DBC message longer than 8 bytes (no upstream entry depends on that second rule). Ford is counted by the flag alone: its classic CAN DBC holds long diagnostic frames. A car can use CAN FD framing without the flag, so confirm on the car. "2023+" means the year range includes 2023 or later.

"Upstream" is comma's term for cars that engage in release openpilot. "Dashcam" cars have code but do not engage.

| Brand group | Entries | Upstream | Upstream, CAN FD | Upstream 2023+ | Upstream 2023+, CAN FD | Dashcam | Community or custom | Not compatible |
|---|---|---|---|---|---|---|---|---|
| Hyundai, Kia, Genesis | 105 | 101 | 35 | 46 | 33 | 2 | 2 | 0 |
| Toyota, Lexus | 81 | 69 | 0 | 15 | 0 | 0 | 3 | 9 |
| VW, Audi, Skoda, SEAT, CUPRA, MAN, Porsche | 70 | 59 | 3 | 31 | 3 | 8 | 0 | 3 |
| Honda, Acura | 62 | 47 | 9 | 22 | 9 | 1 | 12 | 2 |
| Ford, Lincoln | 27 | 27 | 10 | 20 | 10 | 0 | 0 | 0 |
| Subaru | 20 | 10 | 0 | 1 | 0 | 9 | 0 | 1 |
| Chrysler, Dodge, Jeep, Ram | 12 | 9 | 0 | 3 | 0 | 3 | 0 | 0 |
| GM | 7 | 6 | 0 | 2 | 0 | 1 | 0 | 0 |
| Mazda | 6 | 2 | 0 | 2 | 0 | 4 | 0 | 0 |
| Tesla | 6 | 5 | 0 | 4 | 0 | 1 | 0 | 0 |
| Nissan, Infiniti | 4 | 4 | 0 | 2 | 0 | 0 | 0 | 0 |
| Peugeot, Rivian, BYD, MG, comma body | 7 | 3 | 0 | 2 | 0 | 4 | 0 | 0 |
| Total | 407 | 342 | 57 | 150 | 55 | 33 | 17 | 15 |

62 of the 342 upstream entries have a minimum steering speed above about 1 mph. Those will not steer when stopped. Check the car's row before planning a stationary test.

### Blocked by message authentication

opendbc says: "Vehicles with CAN security measures, such as AUTOSAR Secure Onboard Communication (SecOC) are not usable with openpilot unless the owner can recover the message signing key and implement CAN message signing. Examples include certain newer Toyota, and the GM Global B platform." ([CARS.md](https://github.com/commaai/opendbc/blob/master/docs/CARS.md))

| Brand | What is blocked | Source |
|---|---|---|
| Toyota, Lexus, Subaru Solterra | Listed not compatible: Subaru Solterra 2023-25, Lexus NS 2022-25, bZ4x 2023-25, Camry 2025, Corolla Cross 2022-25, Highlander 2025, RAV4 Prime 2024-25, Sequoia 2023-25, Tundra 2022-25, Venza 2021-25 | `opendbc/car/extra_cars.py` |
| Toyota, key recoverable | RAV4 Prime 2021-23, Sienna 2021-26, Yaris (non-US) 2020 and 2023. Key recovery is not part of openpilot. Release builds do not support SecOC | `opendbc/car/toyota/values.py`, CARS.md |
| GM | "ALL 2024+ GM EVs are using Global B; Therefore, they're unsupported." The wiki says there is currently no way around the encrypted messaging | [GM wiki](https://github.com/commaai/openpilot/wiki/gm), edited 2026-03-18 |
| Honda, Acura | Prologue 2024-26 and ZDX 2024 are listed under CAN bus security | `extra_cars.py` |
| Ford, Lincoln | The code detects "TRON (SecOC) platforms" from 16-byte steering messages and sets them to dashcam only. So a supported model name can still be a locked car | `opendbc/car/ford/interface.py` |
| Ford, Ram, newest years | A forum member states that newer Fords use TRON and newer Rams use an authenticated bus. Not an official source | [sunnypilot forum, 2026-05-31](https://community.sunnypilot.ai/t/is-there-a-list-of-2025-2026-cars-that-are-compatible/5616) |
| Hyundai, Kia, Genesis, VW group | I found no authentication block in opendbc and no primary source for one. This does not show that 2025 and later cars are open. An unlisted model year is unknown | not found |

**[inference]** For a "fairly new" unknown car, assume it may be locked until a check shows otherwise. Model years newer than the CARS.md range are not covered by it.

### FlexRay and Ethernet

opendbc says of FlexRay: "Most, if not all, vehicles from the following manufacturers use FlexRay instead of a CAN bus: BMW, Mercedes, Audi, Land Rover, and some Volvo. These cars may one day be supported, but we have no immediate plans to support FlexRay." Listed examples: Audi A4 2016-24, A5 2016-24, Q5 2017-24. The statement is about those brands in general. Some Audi models (A3, Q2, Q3) are supported.

I found no source in opendbc on which cars carry ADAS commands over automotive Ethernet. **[inference]** If they do, an ESP32 with CAN transceivers cannot reach them.

### Upstream cars with 2023 or later years and classic CAN

These avoid both CAN FD and SecOC according to opendbc flags. Verify the exact year and trim against CARS.md, including the required option package.

- Honda, Acura: ADX 2025-26, MDX 2022-24, City (Brazil) 2023, Civic 2022-26 (sedan, hatchback, hybrids), HR-V 2023-27, Odyssey 2021-26, Passport 2019-25, Prelude 2026, Ridgeline 2017-26.
- Toyota, Lexus: Camry and Camry Hybrid 2021-24, Highlander and Highlander Hybrid 2020-23, RAV4 and RAV4 Hybrid 2023-25, Corolla Cross (non-US) 2020-23, Corolla Cross Hybrid (Taiwan) 2026, Corolla Hybrid (South America) 2020-23, ES and ES Hybrid 2019-25, IS 2022-25, LC 2024-25, RC 2023, UX Hybrid 2019-24.
- Hyundai, Kia, Genesis: Custin 2023, Elantra and Hybrid 2021-23, Kona Electric 2022-23, Santa Fe (all) 2021-23, Sonata and Hybrid 2020-23, Forte 2022-23, K5 2021-24, Stinger 2022-23, G70 2022-23.
- Ford, Lincoln: Bronco Sport 2021-24, Explorer and Explorer Hybrid 2020-24, Kuga (also hybrids) 2020-23, Maverick and Maverick Hybrid 2023-24, Aviator (also plug-in) 2020-24. Other 2023+ Fords are CAN FD and use a different comma harness.
- VW group: Arteon 2018-23, Atlas 2018-23, California 2021-23, Crafter 2017-24, Jetta and GLI 2019-23, Polo 2018-23, T-Roc 2018-23, Taos 2022-24, Tiguan 2018-24, Touran 2016-23, Audi Q3 2019-24, CUPRA and SEAT Ateca, Skoda Fabia, Kamiq, Karoq, Kodiaq, Scala, MAN TGE.
- Others: Chevrolet Bolt EV and EUV 2022-23, Chrysler Pacifica 2021-23 and Pacifica Hybrid 2019-25, Ram 1500 2019-24, Mazda CX-5 2022-25 and CX-9 2021-23, Nissan Altima 2019-24 and Leaf 2018-23, Subaru Crosstrek 2020-23, Rivian R1S and R1T 2022-24, Tesla Model 3 and Y 2019-25 (HW3 and HW4).

VW group note: 56 upstream entries use comma's J533 harness, which "plugs in at the CAN gateway under the dashboard", not at the camera (`opendbc/car/volkswagen/values.py`). The Jetta is one of them. `control/` in this repo has VW MQB steering code with Jetta MK7 numbers, never connected to a car (`control/README.md`). What the relay blocks on that car is listed in `docs/DEMO_SAFETY.md`, section 2.

### Five-minute check on an unknown car

1. **Minute 1.** Get make, model, model year and trim, from the VIN plate or registration. Look it up in [CARS.md](https://github.com/commaai/opendbc/blob/master/docs/CARS.md) or [comma.ai/vehicles](https://comma.ai/vehicles). Stop if it is under "Not compatible" or "Dashcam", or if the year is outside the listed range.
2. **Minute 2.** Confirm the car itself has the listed package. Usually this means factory adaptive cruise and lane centering or lane keeping. No factory camera behind the mirror almost certainly means no **[inference]**.
3. **Minute 3.** Check the row's harness type and footnotes: camera, gateway (J533), OBD-II or GM connector. Ask whether the owner accepts trim removal there.
4. **Minutes 4 and 5.** Only if the listener is already built and tested on a bench. Ignition on, engine off, ESP32 listen-only on OBD-II pins 6 (CAN high) and 14 (CAN low) ([pinout](https://en.wikipedia.org/wiki/On-board_diagnostics)). Add no 120 ohm resistor. Try 500 kbit/s, then 250 kbit/s.

How to read the result **[inference]**:

| Seen on OBD-II | Meaning |
|---|---|
| Nothing | A gateway isolates the port, or the bit rate or wiring is wrong. It says nothing about the camera bus |
| Frames only after a request, or very few | Diagnostic port behind a gateway |
| Many frames | Some bus is visible. It may still not be the camera bus |
| Errors and no good frames | Wrong bit rate, or CAN FD traffic on a classic controller |

The port check cannot show that a car is usable. Only a listen at the camera connector can show which bus carries the steering messages and whether they carry authentication bytes.

**Listen-only warning for ESP32.** ESP-IDF documents an erratum: in listen-only mode the ESP32, S2, S3 and C3 "will still transmit dominant bits when it detects an error" (`components/driver/twai/Kconfig.twai`, v5.5.1). The workaround is the option `TWAI_ERRATA_FIX_LISTEN_ONLY_DOM`. Its Kconfig default is on, but it is defined only in the legacy `driver` component, so a project that uses the newer `esp_driver_twai` and does not pull `driver` into the build compiles the workaround out without any message. That was the case for this repo's firmware. The firmware in `firmware/esp32` must compile the workaround in and stop the build, with a compile-time check, if the option is missing on those four chips. This is a property of the build only: whether the pin then stays recessive under bus errors has not been measured. Check the built `sdkconfig.h` and test on a bench with injected errors before connecting to a car.

**Listen-only on the C5.** The C5 is not named in that erratum but has its own bug: "ESP32C5 has a bug that the listen only mode don't work when there are other nodes sending ACK each other" (`components/esp_driver_twai/esp_twai_onchip.c`, v5.5.1, IDF-13059; the driver only logs a warning). A car bus normally has more than two nodes. Do not connect a C5 to a car until listen-only has passed a bench test with at least two other nodes exchanging frames. The C6 and P4 are not named in either.

## 2. Physical connection

### Why OBD-II is usually not enough

- Steering commands go from the camera to the steering ECU. comma's harness "is typically connected to the ADAS camera" ([harness README](https://github.com/commaai/hardware/blob/master/harness/README.md)).
- Newer cars often put a gateway in front of the OBD-II port. Example: Chrysler added a secured gateway from model year 2018 to block unauthorised two-way access ([FenderBender](https://www.fenderbender.com/running-a-shop/operations/article/33029832/a-look-at-how-secure-gateway-modules-impact-the-ability-to-perform-routine-tasks)).
- Even where the port shows traffic, sending there does not remove the camera's own messages. Two senders of one message conflict. opendbc treats seeing the stock message as a relay malfunction and blocks transmission (`opendbc/safety/safety.h`, `stock_ecu_check`).

### What comma's harness and box do

From comma's [harness README](https://github.com/commaai/hardware/blob/master/harness/README.md) and [build guide](https://github.com/commaai/hardware/blob/master/harness/BUILD_HARNESS.md):

- The harness sits between the camera and its connector. The camera's bus is called CAN2, the car side CAN0. A third bus (CAN1, often radar) passes through and cannot be intercepted.
- "CAN2 and CAN0 are physically connected when the relay in the harness box is closed." When software opens it, camera steering messages are blocked and openpilot's are sent on CAN0. Other messages are forwarded in software.
- Termination changes when the bus is split. The guide says to determine whether the box must replace the camera's terminator.
- "The harness box must be connected to the harness, otherwise your car will display error messages." So unplugging only the box does not restore stock wiring. Stock wiring means the car's camera plug back on the camera.
- panda firmware keeps the buses joined by default and in SILENT and NOOUTPUT (`board/drivers/harness.h`, `board/main.c`).

A third-party review says the v3 box uses two analog switches (DG419LE), not a mechanical relay, with pass-through as the undriven state and a dependence on box power ([LionDriver PR 85](https://github.com/jherrodthomas/LionDriver/pull/85)). I did not verify this against comma's drawings.

### What an ESP32 build needs in its place

**[inference]** from the behaviour above:

- Two CAN controllers (car side and camera side). A third only if the car port reads CAN1 or you also want the OBD bus.
- One transceiver per controller. CAN FD capable transceivers for an FD car.
- A relay whose unpowered contacts join camera and car on both CAN high and CAN low. Never a part that needs power to keep stock wiring.
- Switched termination, or a measured decision that none is needed.
- Forwarding in firmware in both directions while intercepting. If the firmware stops, the camera is cut off until the relay drops, so loss of firmware must also drop the relay.
- Automotive 12 V input protection and an ignition sense. Details are in `hardware/MOUNT_REQUIREMENTS.md`.

### ESP32 chips

From `soc_caps.h` in ESP-IDF and the ESP-IDF TWAI guides. v5.5.1 and master (read 2026-12-28) agree on controller counts and CAN FD; the C5 FD flag is named `SOC_TWAI_SUPPORT_FD` in v5.5.1 and `SOC_TWAI_FD_SUPPORTED` on master. TWAI is Espressif's name for its CAN controller. Every chip needs external transceivers.

| Chip | CAN controllers | CAN FD | USB OTG (can act as a USB device or host) | Wi-Fi / BLE | Datasheet |
|---|---|---|---|---|---|
| ESP32 | 1 | No. FD frames are seen as errors ([guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/peripherals/twai.html)) | No | Yes / Yes | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf) |
| ESP32-S2 | 1 | No | Yes | Yes / No | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32-s2_datasheet_en.pdf) |
| ESP32-S3 | 1 | No | Yes | Yes / Yes | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32-s3_datasheet_en.pdf) |
| ESP32-C3 | 1 | No | No (fixed USB serial/JTAG only) | Yes / Yes | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32-c3_datasheet_en.pdf) |
| ESP32-C6 | 2 | No | No (serial/JTAG only) | Yes / Yes | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32-c6_datasheet_en.pdf) |
| ESP32-C5 | 2 | Yes ([guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c5/api-reference/peripherals/twai.html)) | No (serial/JTAG only) | Yes / Yes | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32-c5_datasheet_en.pdf) |
| ESP32-P4 | 3 | No | Yes | No / No | [PDF](https://www.espressif.com/sites/default/files/documentation/esp32-p4_datasheet_en.pdf) |

The owner's chip is unknown. Untested way to find out on the Mac: `pipx run esptool flash_id` prints the chip type.

**External CAN FD controller.** Microchip MCP2518FD: SPI, CAN 2.0B and CAN FD, data rate up to 8 Mbit/s ([distributor listing](https://octopart.com/part/microchip/MCP2518FDT-E%2FSLVAO), from a search summary). It adds one channel per chip and needs its own transceiver. The older MCP2515 is classic CAN only. I did not verify module prices or SPI throughput under full bus load.

Channels needed by option **[inference]**:

| Car | Without extra controllers |
|---|---|
| Classic CAN, intercept | C6, C5 (see its listen-only bug above) or P4. ESP32, S2, S3 and C3 need one added controller |
| CAN FD, intercept | C5 (same bug). All others need two external FD controllers |
| Listen only, one classic bus | any |

## 3. What can be done without choosing a car

**Listen-only logging.** One transceiver on OBD-II pins 6 and 14 of any car you may use, with the warning above. Result: bit rate, message IDs, rates, whether a gateway hides the buses. It does not prove the car is usable.

**Replay.** comma publishes raw CAN recordings from many supported cars: [commaCarSegments](https://huggingface.co/datasets/commaai/commaCarSegments). **[inference]** They can be fed to the gate on the host, or sent by one CAN node to the ESP32 on a bench, to check message parsing and the safety model for a chosen platform. Not tried.

**Bench simulation.** Two ESP32 boards or one board and a USB CAN adapter, two transceivers, a short twisted pair with 120 ohm at both ends, no car. Tests: link loss, heartbeat timeout, relay drop on power loss, forwarding delay, bus-off recovery. `opendbc/safety/tests` covers the limit logic on a computer.

**A real panda behind the ESP32 (or instead of the CAN part).** A fact, not a recommendation.

| Item | Price on 2026-12-27 | Source |
|---|---|---|
| red panda (CAN FD on all buses) | $99, shown out of stock | [comma.ai/shop/panda](https://comma.ai/shop/panda) |
| car harness for one car model (includes harness box) | $99 | [comma.ai/shop/car-harness](https://comma.ai/shop/car-harness) |
| OBD-C cable, if not in the kit | $20 | [comma.ai/shop/obd-c-cable](https://comma.ai/shop/obd-c-cable) |

Shipping is free in the US and $30 international. A red panda has USB only, so the ESP32 would need USB host mode (S2, S3 or P4). On an S2 or S3 the one USB OTG port would then be taken, so the phone link would have to be wireless **[inference]**. See `experiments/car_link/RESEARCH.md` for the protocol and the 2 s and 5 s heartbeat limits. The panda keeps its own firmware, relay control and limits, which a bare transceiver does not.
