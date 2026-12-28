# Mount and enclosure requirements

Facts and limits for a 3D printed windscreen mount (iPhone 17, base model) and an enclosure for an ESP32 with CAN transceivers. This file does not design the parts.

Nothing here was tested on a phone, a printed part or a car. Web sources were read on 2026-12-27; the drawing and code statements were rechecked on 2026-12-28. Marks used:

- **Apple drawing**: read from Apple's drawing, millimetres.
- **measured**: computed from a file with a script.
- **search summary**: the page itself was not fetched. Check it before relying on it.
- **proposal**: my engineering judgement. No source sets it.
- **not found**: measure it yourself.

## 1. iPhone 17

Sources:
- [D] Dimensional drawing: https://developer.apple.com/download/files/accessories/dimensional-drawings/iphone-17.pdf
- [G] Accessory Design Guidelines R32 Update 2: https://developer.apple.com/accessories/Accessory-Design-Guidelines.pdf
- [S] Specs: https://www.apple.com/iphone-17/specs/

### Body

| Item | Value | Source |
|---|---|---|
| Length x width x thickness | 149.61 x 71.45 x 7.95 mm | [D] (S says 149.6 x 71.5 x 7.95) |
| Mass | 177 g | [S] |
| Back glass to camera plateau | 1.78 mm | [D] |
| Back glass to camera glass | 3.45 mm | [D] |
| Button protrusion | 0.45 mm (Camera Control 0.00) | [D] |
| Case thickness on the back, if any | 2.1 mm max | [D] note 8 |

### Cameras

Coordinates: phone in portrait, seen from the back. x from the left edge, y from the top end.

| Item | Value |
|---|---|
| Plateau outline | x 1.18 to 26.06, y 1.34 to 43.62 |
| Lens ring diameter | 16.00, both cameras |
| Camera 1 centre | x 13.62, y 13.62 (keep-out cone 123 deg, base 8.44 from front glass) |
| Camera 2 centre | x 13.62, y 31.34 (keep-out cone 84 deg, base 7.01 from front glass) |
| Flash | x 30.41, y 22.48, diameter 6.28; cones 97/112 deg inner, 157 deg outer |
| Rear microphone | x 20.54, y 22.48 |

All from [D]. Camera 2 is taken to be the main (26 mm) camera because its cone is the narrower one. That is my inference. The app uses only the main camera.

- Nothing may enter either camera cone. [D] note 3.
- No magnets or magnetically permeable parts in x 0 to 26.06, y 0 to 43.62, through the whole thickness including side walls. [D] sheet 4. This protects autofocus and stabilisation.
- No magnets on the back of the phone except MagSafe magnets. [D] note 7.
- No magnetic or permeable material except MagSafe magnets from y 43.62 down, across the full width, to y 112.01 at the sides and an arc of radius 49.39 about the phone centre (lowest point about y 124). [D] sheet 4.
- No metal, conductive or magnetic material in the 57.50 circle about the phone centre. [D] sheet 4. So nothing of ours goes there but a bought MagSafe part (my reading).
- Compass keep-out: a small circle at x 54.33, y 142.88 (diameter not dimensioned). Notes 5 and 7 are attached to it. [D] sheet 4.
- Two keep-outs for metal or conductive material near the top of the back, on the side away from the cameras, with cones of 80 and 120 deg: x 47.19 to 60.54, y 8.99 to 17.14, and x 38.60 to 64.46, y 15.40 to 24.44 (computed from the drawing's centres and sizes). Non-conductive material over them must be of uniform thickness. [D] sheet 4.
- Relative magnetic permeability of any metal: 1.05 max. No metal touching the phone. [D] notes 1 and 5.
- No metal or conductive material (so no carbon filled filament) near the antennas: the top end (to y 14.47, corners to y 26.96 and 36.34) and the bottom end (from y 135.15, corners from y 122.45 and 120.21). [D] sheet 4, [G] 4.9.

### Buttons and port

Positions along the long axis, from the top end. Length is twice the half dimension on the drawing (my reading).

| Item | Side (portrait, seen from front) | Centre y | Length |
|---|---|---|---|
| Action | left | 34.08 | 6.9 |
| Volume up | left | 48.23 | 11.2 |
| Volume down | left | 62.43 | 11.2 |
| SIM tray (not on every region's model) | left | 105.66 | 19.6 |
| Side button | right | 55.32 | 17.7 |
| Camera Control | right | 98.20 | 17.1 |

- Camera Control keep-out: 25.00 x 8.40 mm at the surface, 55 deg flare. [D] sheet 2.
- USB-C: centred on the bottom end (35.72 from either side), 3.97 from the back face. [D]
- USB-C opening: at least 12.35 x 6.50 mm, better 12.45 x 6.60 with full radii. Keep clear 14.0 mm outward. [G] 5.1.2.3, [D] detail C.
- Cable plug overmould: 12.35 x 6.50 mm max. [G] 62.2.
- Length of a plug plus bend behind the port: **not found**. Measure your cable.
- Bottom end also has microphones and speaker holes. Do not block them. [D] note 2.

### MagSafe

| Item | Value | Source |
|---|---|---|
| Ring centre | x 35.72, y 74.81 (phone centre) | [D] |
| Area reserved for the ring | diameter 57.50 | [D] sheet 4 |
| Accessory ring | 54.10 outer, 46.00 inner, within 0.30 of centre | [G] fig 41-7 |
| Self alignment | 1.55 mm radial max | [G] 41.2.2 |
| Pull off force | 650 to 1510 gf | [G] table 41-3 |
| Flat attach face beyond 30 mm radius towards the top end | needs 6 mm clearance | [G] 41.2.2.1 |
| Orientation magnet position | **not found** (figure 41-11 not read) | |
| Free rotation allowed for a MagSafe mount that claims to stop it | 2 deg | [G] 23.1.1 |

A magnet ring alone does not fix roll and can be knocked off. Use hard stops on the phone edges (proposal). The phone should not rely on magnets for retention in a car.

## 2. What the software needs from the camera

### openpilot v1.0 `calibrationd.py`

| Item | Value |
|---|---|
| Accepted pitch (not comma four) | -5.2 to +9.7 deg |
| Accepted yaw | -3.96 to +3.96 deg |
| Roll | never estimated, assumed zero, image not corrected |
| Block to block spread that forces recalibration | pitch 4 deg, yaw 2 deg |
| Initial camera height | 1.22 m |
| To reach "calibrated" | at least 25 s of accepted samples (5 blocks of 100 at 20 Hz), above 15 mph, fairly straight |

Sign: positive pitch means the camera points down.

### The app as it is now

`warp` in `ios/OpenpilotPhone/Pipeline.swift` sets `rpy = [0, 0, 0]`. There is no calibration estimator in `ios/` or `core/` at the time of writing (`experiments/calibration` has a replay only, and `control/` expects a `calibration_ok` input that nothing produces). So today the mount itself must aim the camera: level and straight ahead relative to the car.

### Model frame inside the camera frame

Calculated with the app's assumed 63 deg horizontal field of view at 1280x720 (not measured on an iPhone 17): camera half angles are 31.5 deg across and 19.0 deg up and down.

| Model input | Across | Up | Down |
|---|---|---|---|
| narrow | 15.7 | 3.0 | 12.9 |
| wide | 29.4 | 18.5 | 12.9 |

The wide input runs off the top of the camera picture if the camera points down more than about 0.6 deg. It runs off the side beyond about 2 deg of yaw. Pointing slightly up costs less (6 deg of spare at the bottom). The wide input changed outputs little in `experiments/phone_errors/RESULTS.md`, on one clip.

### Sensitivity measured in this repo

From `experiments/phone_errors/RESULTS.md` (one clip, open loop):

- Noise floor (0.1 deg change): curvature about 5e-5 to 1e-4 1/m.
- Yaw 0.5 deg: curvature about 4e-4 1/m, constant sign. Yaw 1 deg: 6.5e-4 to 8.3e-4.
- Pitch +0.5 to +2 deg: acceleration and forward plan move clearly.
- Roll 2 deg: small (1.3e-4). Roll 5 deg: 3e-4.

From `experiments/calibration/RESULTS.md`: the replayed estimator recovered angle to about 0.1 to 0.3 deg, needed more than one 30 s clip, and failed on one clip from a negative yaw start.

Vibration was **not measured**.

### Mechanical tolerances (proposal)

| Quantity | With app as now | If calibration is added |
|---|---|---|
| Yaw aim | 0 +/- 0.5 deg | 0 +/- 2 deg |
| Pitch aim (positive = down) | -0.5 to +0.5 deg | -2 to +1 deg |
| Roll aim | 0 +/- 1 deg | 0 +/- 1 deg (never corrected) |
| Play, creep and re-seating, yaw and pitch | under 0.25 deg | under 0.5 deg |

The openpilot limits are the hard outer bounds. The numbers above keep a margin.

Movement of a point 150 mm from the pivot (measured: 150 x tan(angle)):

| Angle (deg) | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| mm | 0.26 | 0.65 | 1.31 | 2.62 | 5.24 | 10.49 |

Sideways or vertical shift of the whole phone does not change aim. It changes where the car sits in the lane and the camera height.

Stabilisation: the main camera has sensor-shift OIS [S], which moves the image relative to the body. The app does not set any video stabilisation mode. The effect of OIS on aim was not measured.

### Position

- Comma: centred side to side, high, below the trim, screen visible from the seat. An off centre mount will not centre the car in the lane. https://comma.ai/setup/comma-3x and openpilot `docs/contributing/feedback.md`.
- Comma gives no height number. Measure lens height above the road and record it. The clips in this repo logged 1.20 to 1.30 m.
- Centre the **lens**, not the phone. In the landscape position of section 3 the main lens is 43.5 mm towards the driver's left of the phone centre and 22.1 mm above the centre line.
- Lens offset from the car centre line: under 20 mm (proposal).

### Comma's own mounts

Repository https://github.com/commaai/hardware at commit b8d1a1f. Measured from the STL files as the angle between the two large faces:

| File | Angle |
|---|---|
| `comma_3X/mount/c3x_mount.stl` | 0.0 deg (bbox 64.6 x 9.8 x 24.65 mm) |
| `comma_3X/mount/c3x_mount_8deg.stl` | 8.1 deg |
| `comma_three/mount/` standard and 8 deg | same two angles |
| `comma_four/mount/four_mount.stl` | parallel faces |

- Licence: there is no LICENSE file for the repo or the mount folders. Some other folders say MIT. Do not copy mount geometry.
- Comma sells the 8 deg part for "steeper windshields" and gives no threshold. https://comma.ai/shop/replacement-mounts
- The flat mount only holds the device. The rest of the windscreen angle must be taken up inside the device body (my inference). Our phone is flat, so our mount needs the whole wedge.

## 3. Which way round the phone goes

- `CameraSource` in `FrameSource.swift` never sets `videoRotationAngle`, `videoOrientation` or a rotation coordinator. It takes the back wide camera, preset 1280x720, and passes the pixel buffer on unchanged.
- `warp` in `Pipeline.swift` takes width and height from the buffer and uses `cx = w/2`, `cy = h/2`. There is no rotation or flip. It assumes a landscape, upright picture.
- `ios/project.yml` locks the UI to portrait. That does not rotate camera buffers. In a landscape mount the on screen text will be sideways.
- With no rotation set, the back camera delivers the sensor's native landscape picture. Apple defines `landscapeRight` as "top on the left" (https://developer.apple.com/documentation/avfoundation/avcapturevideoorientation.md). That the back camera's data output defaults to this is general knowledge and was **not verified** on a device.

So: **the USB-C port points to the driver's right** (driver looking at the screen). The camera end is on the driver's left, and the lenses are in the upper half.

If mounted the other way, the buffer arrives rotated 180 deg. Nothing detects or corrects it. The model would get an upside down road.

Check before the first drive: save one camera frame and look at it.

In this position:
- Top edge: side button centred 55 mm and Camera Control 98 mm from the driver's left end.
- Bottom edge: action 34 mm, volume 48 and 62 mm from the driver's left end.
- Clamps must miss all of them.

## 4. Windscreen, adhesive, material, heat

### Rake

- NHTSA treats 60 deg from vertical (30 deg above horizontal) as typical: Federal Register 63 FR, 14 July 1998, https://www.govinfo.gov/content/pkg/FR-1998-07-14/pdf/98-18704.pdf
- No measured range by vehicle class was found. Trucks and SUVs are more upright.
- Design for glass 20 to 50 deg above horizontal, or print the wedge per car (proposal). Measure the demo car with the iPhone's level.

Gap the wedge must fill, if the top back edge of an upright phone touches the glass. Horizontal distance from phone back to glass is `h / tan(angle)`, h below the top edge:

| Glass above horizontal | at the lens row (h 13.6) | at the bottom edge (h 71.45) |
|---|---|---|
| 25 deg | 29 mm | 153 mm |
| 30 deg | 24 mm | 124 mm |
| 35 deg | 20 mm | 102 mm |
| 45 deg | 14 mm | 71 mm |

Subtract 3.45 mm at the lens for the camera protrusion.

### Holding on the glass

| Option | Facts | Source |
|---|---|---|
| 3M VHB 5952 (1.1 mm) | 149 C short term, 93 C long term. Apply above 10 C, best 21 to 38 C | search summary of https://multimedia.3m.com/mws/media/2366487O/3m-vhb-tape-5952.pdf (fetch refused) |
| VHB 4991, GPH | ratings **not found** | |
| Suction cup | One car mount maker (Nokia) gives 70 C. Heat expands trapped air and releases the cup | search summary, https://www.manualslib.com/manual/2586391/Nokia-Hh-12.html?page=4 |

- Full bond strength time and glass primer: read the data sheet.
- Sustained load strength of tape falls a lot when hot. Use a large area (20 cm2 or more) and keep the lever arm short (proposal).
- Add a tether so a falling phone cannot reach the pedals, the driver or an airbag path (proposal).
- Check for heated, coated or acoustic glass and the car maker's notes before sticking anything.

### Printable material

Heat deflection temperature at 0.45 MPa, ISO 75. Printed parts differ from these figures.

| Material | HDT | Source |
|---|---|---|
| PLA | 55 C | https://prusament.com/wp-content/uploads/2022/10/PLA_Prusament_TDS_2021_10_EN.pdf |
| PETG | 68 C | https://prusament.com/wp-content/uploads/2022/10/PETG_Prusament_TDS_2021_10_EN.pdf |
| ASA | 93 C | https://storage.googleapis.com/prusa3d-content-prod-14e8-wordpress-prusament-prod/2024/05/86987011-tds_prusament-asa_2024_de.pdf |
| ABS (PolyLite) | about 100 C | search summary, https://polymaker.com/product/polylite-abs |
| PC Blend | 113 C | https://storage.googleapis.com/prusa3d-content-prod-14e8-wordpress-forum-prod/2024/12/4bd867e3-technisches-datenblatt-prusament_pcblend-2.pdf |

Dashboards in Arizona sun averaged 157 F (69 C) after one hour (search summary, https://news.asu.edu/20180516-discoveries-asu-study-hot-cars-can-hit-deadly-temperatures-within-one-hour). PLA and PETG are at or below that. Use ASA, ABS or PC for anything on the glass or dash (proposal). ASA also resists UV; that was not sourced here.

### Phone heat

- Ambient use range 0 to 35 C. https://support.apple.com/en-us/118431 and [S].
- When hot: charging slows or stops, the display dims or goes black, apps run slower, camera features may be disabled. Same page.
- Capture can shut down under system pressure, including heat: https://developer.apple.com/documentation/avfoundation/avcapturedevice/systempressurestate-swift.class
- The app's live view reads neither `thermalState` nor `systemPressureState`, and does not set `isIdleTimerDisabled` (a locking screen would stop the camera). Only the Neural Engine measurement run keeps the screen on and records `thermalState`. All of this is outside the mount but matters for the demo.
- [G] 4.10: an accessory must cover at least the phone's temperature range.

Cooling that keeps the camera clear (proposal):
- Leave the back and screen open to air. Do not wrap the phone. A shade over the screen side helps.
- A MagSafe fan cooler sits behind the phone, facing the road. Its 57.5 mm area ends about 20 mm from the main lens centre (48.8 mm between centres less 28.75). From the 84 deg cone, a cooler of that diameter could be about 20 mm thick; stay under 15 mm as a margin, because this estimate treats the cone tip as a point. Check the live picture.
- Aiming a dash vent at the phone helps only with air conditioning on. Never aim a heater or defroster at it.
- A fan adds vibration. Not measured.

### Vibration

Apple warns that long exposure to high amplitude vibration, naming powerful motorcycle engines, can damage stabilisation and autofocus, and suggests damped mounts for mopeds and scooters. https://support.apple.com/en-us/102175 . It says nothing specific about cars.

## 5. Law, view and airbags

Check the law where the demo runs. This is a summary, not legal advice.

| Place | Rule | Source |
|---|---|---|
| US commercial vehicles | Safety technology devices: at most 216 mm (8.5 in) below the top of the wiper sweep, at most 175 mm (7 in) above its bottom, outside sight lines to road and signs | 49 CFR 393.60(e), https://www.law.cornell.edu/cfr/text/49/393.60 |
| California | No object on the windscreen except listed cases. GPS or video event recorder: 7 in square in the lower corner away from the driver, or 5 in square in the lower corner near the driver outside an airbag zone. A video event recorder may also use a 5 in square at the top centre. A driving assistance camera is not clearly any of these | Vehicle Code 26708, https://california.public.law/codes/vehicle_code_section_26708 (unofficial copy) |
| UK | MOT: an obstruction that significantly affects the view through the swept area is a major defect. Zone A is 290 mm wide, centred on the steering wheel | https://www.gov.uk/guidance/mot-inspection-manual-for-private-passenger-and-light-commercial-vehicles/3-visibility |
| Germany | No fixed distance. The driver is responsible for an unimpaired view (StVO 23(1)). The device must not be held in the hand for use (23(1a)) | https://dejure.org/gesetze/StVO/23.html |

A high centre mount, as openpilot wants, is **not** clearly legal on a California private car. Decide this before a demo on public roads.

Airbags:
- Aftermarket items can interfere with deployment or be thrown at occupants. NHTSA, search summary of https://crashstats.nhtsa.dot.gov/Api/Public/Publication/811089
- Read the demo car's manual for zones. Keep mount, box and cables away from the steering wheel hub, the passenger dash lid, the knee area, the A pillars and the roof edge (curtain bags).
- A newer car likely has its own camera housing behind the mirror. Do not cover or touch it, its wiper swept view, or the rain sensor (proposal).
- Round all edges. Nothing sharp facing occupants (proposal).

## 6. ESP32 and CAN enclosure

### Boards

| Board | Size (mm) | Notes | Source |
|---|---|---|---|
| ESP32-DevKitC V4 | PCB 48.26 x 27.94. Antenna sticks out 6.04 more (54.30 total). Pin rows 25.40 apart | Micro USB on the end opposite the antenna | https://dl.espressif.com/dl/schematics/esp32_devkitc_v4_dimensions.pdf |
| ESP32-S3-DevKitC-1 v1.1 | PCB 62.74 x 25.40. Antenna module extends past the PCB (amount not dimensioned). Pin rows 22.86 apart | Two micro USB ports on one end | https://dl.espressif.com/dl/schematics/esp_idf/DXF_ESP32-S3-DevKitC-1_V1.1_20220429.pdf |
| Adafruit CAN Pal (TJA1051T/3) | 20.3 x 20.2 x 4.0 | Switchable 120 ohm, 3.5 mm terminal block, 5 V made on board | size: search summary, https://shop.pimoroni.com/products/adafruit-can-pal-can-bus-transceiver-tja1051t-3 ; features: https://www.adafruit.com/product/5708 |
| Waveshare SN65HVD230 board | **not found** (listings disagree: 32 x 21 and 27 x 11) | 3.3 V | https://www.waveshare.com/sn65hvd230-can-board.htm |

- Heights with headers and wires: **not found**. Measure.
- The owner's ESP32 type is unknown and clones differ. Measure it with calipers before printing.
- Leave room for two transceivers until the car is chosen.
- No metal or carbon filled plastic around the antenna.

**CAN termination:** a car bus is normally already terminated. A tap must add no terminator. Turn off the CAN Pal switch. For other boards, measure CANH to CANL unpowered, and remove the resistor if it reads about 120 ohm.

### 12 V power

The car supply is not a clean 12 V.

| Event | Value | Source |
|---|---|---|
| Load dump, not suppressed (ISO 16750-2 test A) | 79 to 101 V, 0.5 to 4 ohm, 40 to 400 ms | https://www.ti.com/lit/ug/tiduc41a/tiduc41a.pdf (search summary) |
| Load dump, centrally suppressed | clamped to 35 V | https://www.ti.com/lit/pdf/snoaaa1 (search summary) |
| Cranking dip and reverse battery test levels | **not found** | see https://www.ti.com/lit/ug/tiduc42/tiduc42.pdf |

- Never wire 12 V to the dev board's 5V pin. Use a regulator.
- Use one supply at a time: USB, 5V pin or 3V3 pin. Espressif board guides.
- Two ways that both fit an enclosure: (a) a bought automotive USB adapter feeding the board's USB port; (b) your own input with an inline fuse at the source, reverse polarity protection, a load dump rated TVS and a wide input buck. (a) needs less proof work.
- The OBD-II power pin is usually live with the ignition off. Not sourced here. Check on the car.

### Connectors and strain relief (proposal)

- Every cable clamped to the enclosure before it reaches a solder joint or header. Loose jumper wires will shake off.
- Screw terminals or locking connectors, not push on Dupont leads.
- CANH and CANL as a twisted pair with a short stub.
- Box screwed or taped down, away from pedals and airbags, with USB reachable for flashing and the reset and boot buttons reachable or unneeded.
- A way to unplug the whole unit from the car quickly, within the driver's or passenger's reach.

## 7. Summary table

| Requirement | Value | Source | How sure |
|---|---|---|---|
| Phone size, mass | 149.61 x 71.45 x 7.95 mm, 177 g | [D], [S] | high |
| Main lens centre | 13.62 from side, 31.34 from top end | [D] | high (which lens is main: inferred) |
| Camera keep-out | 84 deg (main), 123 deg (other), no magnets in 26.06 x 43.62 | [D] | high |
| Other keep-outs on the back | no magnets but MagSafe; no metal in the 57.5 circle; compass; two near the top; antennas | [D] | high |
| MagSafe | centre 35.72 / 74.81, 54.1 / 46.0 ring | [D], [G] | high |
| USB-C opening | 12.45 x 6.60, 14 mm clear outward | [D], [G] | high |
| Port direction | driver's right | code read, Apple orientation convention | medium, check on device |
| Pitch / yaw limits (openpilot) | -5.2..+9.7 / +-3.96 deg | calibrationd.py v1.0 | high |
| Aim today (no calibration) | +-0.5 deg yaw and pitch, +-1 deg roll | proposal from repo measurements | medium to low |
| Play | under 0.25 to 0.5 deg (0.65 to 1.3 mm at 150 mm) | proposal | medium to low |
| Position | lens on centre line, high, below trim | comma setup guide | high |
| Lens offset | under 20 mm | proposal | low |
| Glass angle range | 20 to 50 deg above horizontal; typical 30 | Federal Register (typical only) | low, measure |
| Comma wedge | 0 and 8.1 deg | measured from STL | high |
| Material | ASA, ABS or PC; not PLA or PETG | data sheets | medium to high |
| Tape | VHB 5952, 93 C long term | 3M (search summary) | medium |
| Phone ambient | 0 to 35 C | Apple | high |
| Legal position | depends on place; California top centre doubtful | statutes | medium |
| Airbags | keep all parts out of deployment zones | NHTSA, car manual | car specific, unknown |
| DevKitC V4 / S3 PCB | 48.26 x 27.94 / 62.74 x 25.40 | Espressif drawings | high for genuine boards |
| Transceiver boards | CAN Pal 20.3 x 20.2; Waveshare unknown | retailers | medium / none |
| Power input survival | up to 101 V load dump if unsuppressed | TI | medium |
| Vibration | not measured | | none |
