# Demo safety plan

Read on 2026-12-27, repo facts and section 2 added on 2026-12-28. **This is not legal advice. The owner's location is unknown.**

Marks: a statement with a link or file is sourced. **[plan]** is my proposal, including every number without a source. **[inference]** is my reading of sources. Nothing here has been tested.

## 0. Facts that shape the plan

- NHTSA has an open investigation into comma's own devices: [PE26007](https://api.nhtsa.gov/investigations?offset=0&max=50&sort=openDate&order=desc), opened 2026-09-21. Five crashes into stopped or slow vehicles in the same lane, two of them with three deaths in total. It says it will also evaluate forks. It is an open investigation with no finding.
- This project has no driver monitoring, no calibration and uses one camera (`README.md`, "What this deliberately does not do").
- `MODEL_CMD` never sends CAN by itself (`link/PROTOCOL.md`). `control/` holds car-specific code for one platform, VW MQB (Jetta MK7 numbers), that turns the model's desired curvature into steering frames. It has never been connected to a car, nor to `firmware/gate` or `link/`, and nothing in the app produces several inputs it requires before it will engage, calibration among them (`control/README.md`).
- The gate is written to build with car transmission locked (`GATE_CAR_TX_ENABLED 0` in `firmware/gate/gate.h`). Keep it that way through stage 2.
- The phone app uses private Apple interfaces and can stop without warning **[inference]**. So can iOS, on heat or memory.

### What comma requires

openpilot [docs/SAFETY.md](https://github.com/commaai/openpilot/blob/master/docs/SAFETY.md):

> openpilot is a failsafe passive system and it requires the driver to be alert and to pay attention at all times.

> 1. The driver must always be capable to immediately retake manual control of the vehicle, by stepping on the brake pedal or by pressing the cancel button.
> 2. The vehicle must not alter its trajectory too quickly for the driver to safely react.

Its footnote: the lateral limits translate to 0.9 seconds of maximum actuation to reach 1 m of lateral deviation.

On forks:

> Do not disable or nerf driver monitoring

> Do not disable or nerf excessive actuation checks

> If your fork modifies any of the code in `opendbc/safety/`: your fork cannot use the openpilot trademark, your fork must preserve the full safety test suite and all tests must pass

> comma.ai strongly discourages the use of openpilot forks with safety code either missing or not fully meeting the above requirements.

opendbc [README](https://github.com/commaai/opendbc#safety-model): the panda boots in `SAFETY_SILENT`, where "the CAN buses are forced to be silent", and the safety firmware "provides and enforces the openpilot safety".

[LIMITATIONS.md](https://github.com/commaai/openpilot/blob/master/docs/LIMITATIONS.md): "openpilot ALC may not steer to avoid stopped or slow-moving vehicles, cross traffic, construction barriers or cones, motorcycles, children, pedestrians, animals, or other objects on the road."

Against these **[inference]**: this project does not meet the driver monitoring point, having none. Running the unchanged `opendbc/safety` headers keeps comma's torque and rate limits only if the relay, forwarding, heartbeat and tick code around them also behave like panda's, and passing opendbc's tests does not test that code. If the headers are ever changed, the trademark rule applies to a project with "openpilot" in its name.

## 1. Rules for every stage

- **Hand and foot override.** The driver must be able to overpower the steering by hand and stop with the brake, with the system in any state, including crashed. The brake must remain the car's own system. Nothing from this project is ever attached to brake, pedal or steering hardware.
- In opendbc, a brake press ends `controls_allowed` (`safety.h`, `disengage_on_press`). Hand override depends on the car's steering unit and on the torque limits of that car's safety mode. Test it on each car, do not assume it.
- **No longitudinal control** unless a later decision adds it, with its own tests **[plan]**.
- **Physical switch back to stock.** One switch within reach of the safety driver that removes power from the intercept relay coil, so that the contacts join camera and car **[plan]**. It must work with the ESP32 hung. It does not replace the harder restore: ignition off, remove the harness, plug the camera back into its own connector. Unplugging only a harness box leaves the camera disconnected ([comma harness README](https://github.com/commaai/hardware/blob/master/harness/README.md)).
- The stop button in the gate (`gate_set_estop`) is a second layer, in software. It is not the switch.
- Do not switch from stock to intercept while moving **[plan]**. Switching to stock at any time is the safe direction, though the car may still log a camera fault **[inference]**.
- Phone in Do Not Disturb, Auto-Lock off (the app's live view does not hold the screen awake itself), nothing else running **[plan]**.

### Roles **[plan]**

| Role | Does | Does not |
|---|---|---|
| Safety driver | Sits in the driver seat, hands on wheel, foot over brake, owns the switch, may end any test without giving a reason. Licensed, knows the car | Look at the phone or laptop |
| Operator | Front or rear passenger. Runs phone and laptop, calls engage and disengage, keeps the log | Drive |
| Spotter (stages 3 and 4) | Stands outside the test area with a way to call stop, watches for people | Stand in front of or behind the car |

One person cannot hold two of these.

## 2. The car's own safety functions

While the relay intercepts, the camera side of the car reaches the rest only through the firmware, and the safety mode blocks some messages outright. The block starts when a car mode is entered, engaged or not, whether or not anything sends a replacement. It applies to the whole address, so every signal in a blocked message is lost unless the replacement carries it.

**Per-car step, before stage 3 [plan].** Repeat for each car, safety mode and param:

1. List the blocked addresses from the mode's transmit list (`check_relay`) and its forward hook in `opendbc/safety/modes/`.
2. Look up every signal of those messages in the car's DBC. Note what the replacement sends for each.
3. From the car's manual, DBC and wiring, find out which ECU sends automatic emergency braking (AEB), forward collision warning (FCW) and the lane functions, and on which side of the relay it sits.
4. In the stage 1 log, confirm which messages are really on which side.
5. Write down which functions stay, which go and which are unknown. Tell the safety driver.

**Treat stock AEB, FCW and lane functions as unavailable until shown otherwise for that car [plan].** A message being forwarded does not show that the function works: forwarding adds delay, stops when the firmware stops forwarding, and the sending or receiving ECU may react to a missing or changed message by switching the function off. None of this was tested.

A mode can block the message that carries AEB. In Honda Nidec mode, `0x1FA` (brake command) from the camera is forwarded only while the camera's own AEB request is set and its brake value is at least openpilot's (`modes/honda.h`).

### VW Jetta (opendbc `VOLKSWAGEN_JETTA_MK7`, MQB)

A likely fallback car. Derived from opendbc 38bf7e4 (`modes/volkswagen_mqb.h`, `safety.h`, `dbc/vw_mqb.dbc`, `car/volkswagen/`) and `control/`, and checked by running the gate on a computer with car transmission enabled: of all 11-bit addresses, only the three below are not forwarded. Never run against a car. opendbc lists the platform for 2019-23 only.

opendbc's harness for this car is J533, at the CAN gateway, not at the camera (`values.py`). With it, the side behind the relay holds the camera and also the ACC radar.

| Blocked | Direction | What the original carries (DBC) | What the replacement in `control/` sends | What is lost or unknown |
|---|---|---|---|---|
| `HCA_01` 0x126 | camera to car | Lane assist steering torque and status, steering wheel vibration, and Emergency Assist requests: ACC state (`EA_ACC_Sollstatus`), new target speed (`EA_ACC_Wunschgeschwindigkeit`), warning jerk to ESP (`EA_Ruckfreigabe`, `EA_Ruckprofil`) | openpilot torque and status. The Emergency Assist fields are zero or "no request". The vibration amplitude is zero | Stock lane keeping steering. Emergency Assist requests never reach the car |
| `LDW_02` 0x397 | camera to car | Lane assist cluster texts, lane display, warning chime, vibration settings, warnings, distance and time to line crossing, status lamps, heated windscreen and fault flags | openpilot's lane display, lamps and "take over" text. With the J533 harness it copies nothing from the camera | Stock lane departure warnings, chime, texts and fault indication |
| `LH_EPS_03` 0x09F | car to camera side (camera and radar) | Steering unit status: lane assist state, raw steering angle, driver torque and quality bit, steering type, `EPS_DSR_Status`, `EPS_AWA_Status`, angle quality bit | A copy in which, while openpilot steers, the driver torque can be a simulated value, so that Emergency Assist does not see hands off. `EPS_DSR_Status`, `EPS_AWA_Status` and both quality bits are zero. Sent only if configured with a factory lane assist camera | The camera side no longer sees the true driver torque, so its hands-off detection does not reflect the driver. How the camera and radar react to the zeroed fields is unknown |

If `control/` is not running, nothing replaces any of the three.

Forwarded, not blocked, from the camera side to the car:

- `ACC_10` 0x117: FCW stages, AEB brake pre-fill, partial and full braking requests, and a steering torque offset request (`AWV_AWA_*`).
- `ACC_15` 0x2A9: the FCW and AEB status and warning display.
- The ACC messages and everything else.

So in this stock ACC build the AEB request is not replaced, but with a J533 harness it crosses the ESP32 in software. **[inference]** "AWA" looks like an evasive steering assist; since `EPS_AWA_Status` is zeroed towards its sender, assume that function is gone. Whether AEB, FCW or Front Assist stay active with the relay intercepting is **not established**. openpilot longitudinal, which would also block the radar's ACC messages, exists only in `ALLOW_DEBUG` builds, which this gate refuses to compile. With a camera connector harness instead of J533, opendbc expects the radar on the car side; that wiring was not analysed here.

## 3. Stages

Do not skip a stage. Any change to the car port, safety code, gate, firmware or link sends you back to stage 0 **[plan]**. All entry conditions, abort criteria and pass numbers below are **[plan]**.

### Stage 0. Bench, no car

- **Entry:** firmware builds with car transmission locked. Unit tests of gate and protocol pass.
- **Connected:** ESP32, transceivers, relay, switch, phone or simulator, a second CAN node, bench power. Nothing from a car.
- **Can go wrong:** wrong wiring or termination, relay that opens when unpowered, firmware that transmits while SILENT, stale commands accepted after a link drop.
- **Abort:** any frame on the bus in SILENT. Relay not passing through with power removed.
- **Evidence to move on:** logs showing no frame and no ACK in SILENT and listen-only, including with injected errors; continuity through the relay with power off, switch open, and ESP32 held in reset; heartbeat loss leads to SILENT within the specified time, measured, for app kill, screen lock, cable pull and Wi-Fi off; replayed recordings of the chosen car give the expected blocked and allowed messages; opendbc safety tests pass at the vendored commit; 1 hour run with no fault.

### Stage 1. Listen only, parked car

- **Entry:** stage 0 evidence. Car owner's written permission. Manual read for airbag zones. Relay absent or not wired to the car.
- **Connected:** one transceiver on OBD-II, or a tap at the camera connector with no relay. Car in park, parking brake on, ignition on.
- **Can go wrong:** the node disturbs the bus (see the ESP32 listen-only erratum in `CAR_INTERFACE.md`), an added terminator, a short while probing, flat 12 V battery, stored fault codes.
- **Abort:** any new warning light or message. Disconnect, cycle ignition, read codes.
- **Evidence:** a log with bit rate and message IDs, zero transmissions, no new codes before and after. For the camera bus: the steering message identified and checked for authentication, and the messages of section 2 found on the expected side.

### Stage 2. Shadow mode: phone in a moving car, no output

- **Entry:** legal mount position (section 5). Phone model output recorded to file. Someone other than the driver operates the phone.
- **Connected:** the phone in its mount. Optionally the stage 1 listener, secured, listen only. No relay, no transmit wiring. The driver drives normally.
- **Can go wrong:** distraction, mount falling into the footwell or an airbag path, phone overheating, view obstructed.
- **Abort:** driver looks at the screen, phone or mount moves, temperature warning, any loose cable near pedals.
- **Evidence:** several drives, in day, night and rain if the demo will see them, each with: frame rate and dropped frames, inference time and its worst case, thermal state over time, calibration state (none exists today), and the model's curvature compared with what the driver did. List every moment the model was clearly wrong, especially stopped or slow vehicles ahead. **[inference]** Stage 3 should not start while calibration is missing: the repo's own tests show yaw and pitch errors move the outputs.

### Stage 3. Steering commands, car stationary

- **Entry:** a car port with limits from opendbc and tests (`control/` has one for VW MQB, not yet joined to the gate or link); calibration; the per-car list of section 2; a build with transmission enabled, made on purpose; stage 0 repeated with that build.
- **Connected:** full harness with relay and switch. Park, parking brake, wheels chocked. Private ground.
- **Note:** many cars ignore steering commands when stopped. 62 of 342 upstream entries have a minimum steering speed.
- **Wheels raised:** do not raise the car by default. If a test needs turning wheels, it needs rated stands on solid ground and someone who knows that car's lifting points and how its stability and parking systems react. **[inference]** Unequal wheel speeds can put driver assistance into fault.
- **Can go wrong:** wheel turns suddenly and catches a hand or arm; engine or motor on in a car that can roll; relay chatter; faults stored in the steering unit.
- **Abort:** movement larger or faster than commanded, commands continuing after disengage, any warning light, anyone near the front wheels.
- **Evidence:** commanded and measured steering logged together; hand override works with little effort at every command level; brake press, switch, stop button, app kill and cable pull each end actuation, timed; switch back to stock leaves the car with no warnings and the stock lane assist working.

### Stage 4. Closed private area, low speed

- **Entry:** stage 3 evidence. Area closed to the public, with written permission of its owner, run-off room on every side, no people inside except driver and operator. Insurer consulted in writing (section 6). A safety driver who has practised overrides.
- **Connected:** as stage 3, everything fixed down.
- **Speed:** start at walking pace; raise only between runs; cap about 20 km/h unless the car needs more to accept commands, and then only with a larger area.
- **Can go wrong:** sharp or late steering, no response to an obstacle (expected, see LIMITATIONS), app crash mid turn, driver trusting the system, spectators wandering in.
- **Abort:** driver override needed for any unplanned reason, person or vehicle enters, warning light, fault latched, link stale, temperature warning. After an abort, find the cause before the next run.
- **Evidence:** repeated runs on the same marked course with logs, every intervention explained.

### Stage 5. Anything beyond

Public roads with actuation are **not part of this plan** **[plan]**. Reasons: no driver monitoring, private interfaces, no validation comparable to comma's software-in-the-loop, hardware-in-the-loop and in-vehicle tests, an open federal investigation into the much more mature original, and unsettled law and insurance. A demo for an audience is shadow mode on a road, or stage 3 or 4 on private ground with spectators behind a barrier.

## 4. Read aloud before every run **[plan]**

Operator reads, driver answers "yes" to each.

1. You are the driver. You are responsible for the car.
2. Hands on the wheel, foot over the brake.
3. You know where the switch is. Show me.
4. You can override by hand and by brake at any time, and you do not need to ask.
5. Anyone can call "stop". Stop means brake, then switch.
6. No one stands in front of or behind the car.
7. No warning lights now.
8. Mount and cables are fixed and clear of pedals, wheel and airbags.
9. Phone is not hot, not charging in sun.
10. Build is the logged version. Stage number is (say it).
11. The area is clear.
12. Treat the car's emergency braking, warnings and lane assist as off.

## 5. Phone heat, battery and mounting law

### Heat and battery

[Apple](https://support.apple.com/118431): "iPhone and iPad devices are designed for use where the ambient temperature is between 0º and 35º C (32º to 95º F)." When too hot, charging slows or stops, the display dims or goes black, and "The camera flash or other camera features might be temporarily disabled". Some features run at lower frame rates. Apple also says not to leave a device in a car.

**[inference]** A phone behind a windscreen in sun, running camera and Neural Engine while charging, can pass 35º C ambient. A lost camera or slower inference is a functional failure, so it is an abort condition. Do not leave the phone in the parked car. Do not use a swollen or damaged phone. MagSafe charging adds heat. Carry it in a way that does not cover vents or seats if it must be put down hot.

Vibration: Apple warns that high-amplitude vibration, naming high-power motorcycle engines, can degrade the camera's stabilisation and focus ([102175](https://support.apple.com/102175)). It says nothing specific about cars.

Mount strength, printed materials and airbag keep-outs are in `hardware/MOUNT_REQUIREMENTS.md`.

### Phone on the windscreen

| Place | What the text says |
|---|---|
| California, [VC 26708](https://california.public.law/codes/vehicle_code_section_26708) (unofficial copy, shown as updated 2026-01-01) | No object on the windscreen, or in the car obstructing the view, except listed cases. A portable GPS may sit in a 7 inch square in the lower corner farthest from the driver, or a 5 inch square in the lower corner nearest the driver and outside an airbag zone, if used only for navigation. A video event recorder has its own rule that includes a 5 inch square at the top centre |
| California, [VC 23123.5](https://california.public.law/codes/vehicle_code_section_23123.5) | A phone may be hand-operated while driving only if mounted like a GPS under 26708, or on dashboard or centre console "in a manner that does not hinder the driver's view of the road", and then only with a single swipe or tap |
| Germany | StVO 23(1) makes the driver responsible for an unimpaired view, 23(1a) restricts handheld use ([text](https://dejure.org/gesetze/StVO/23.html), as reported in `hardware/MOUNT_REQUIREMENTS.md`; my fetch was refused) |
| UK | [Construction and Use reg 30 and 104](https://www.legislation.gov.uk/uksi/1986/1078/regulation/104): full view of the road, and proper control. [Highway Code rule 149](https://www.gov.uk/guidance/the-highway-code/general-rules-techniques-and-advice-for-all-drivers-and-riders-103-to-158): no hand-held phone for any purpose while driving |

**[inference]** The openpilot camera position (high, centre of the windscreen) does not clearly fit any California exception for a phone running driving software. This matters from stage 2. A dashboard mount is the other wording in 23123.5.

## 6. Testing driver assistance on public roads, insurance, warranty

This matters for stage 2 lightly and for stage 5 heavily.

### United States, federal

- 49 U.S.C. 30122(b): a manufacturer, distributor, dealer, rental company or repair business "may not knowingly make inoperative any part of a device or element of design" installed under a federal safety standard ([text](https://www.law.cornell.edu/uscode/text/49/30122)). NHTSA interpretation letters say this does not reach owners working on their own vehicles; state law governs that ([example](https://www.nhtsa.gov/interpretations/07-004114as), from a search summary, letter not opened). **[inference]** A paid shop or a company doing the install is in a different position.
- In October 2016 NHTSA sent comma a special order asking it to show its planned aftermarket device met safety requirements; comma cancelled that product ([TechCrunch](https://techcrunch.com/2016/10/28/comma-ai-cancels-the-comma-one-following-nhtsa-letter/), from a search summary).
- PE26007, above.

### California as an example state

The autonomous vehicle statute, [VC 38750](https://california.public.law/codes/vehicle_code_section_38750), and the DMV testing rules cover SAE levels 3 to 5. **[inference]** Level 2 assistance with an attentive driver is outside that permit system. Ordinary traffic law, mounting law and negligence still apply. From a search summary; the current DMV text was not checked.

### Germany and EU

- StVZO 19(2): the operating permit lapses if a change means "eine Gefährdung von Verkehrsteilnehmern zu erwarten ist" (danger to road users is to be expected), among other cases ([text](https://dejure.org/gesetze/StVZO/19.html)). **[inference]** A device that injects steering commands without approval is very likely to be treated this way. Ask TÜV or a lawyer before any road use. I found no source that addresses openpilot retrofits.
- Vehicles and components need type approval, and UN Regulation 79 limits automatically commanded steering ([overview](https://www.nortonrosefulbright.com/en/knowledge/publications/0e91a75d/autonomous-vehicles-the-legal-landscape-in-germany), from a search summary).

### UK

- The government [Code of Practice for automated vehicle trialling](https://www.gov.uk/government/publications/trialling-automated-vehicle-technologies-in-public/code-of-practice-automated-vehicle-trialling) says it "has not been developed with a view to the testing and development of driver assistance systems ... or to trials carried out on private test tracks or other areas not accessible by the public". For trials it covers: "it is a legal requirement that there is a safety driver ready, able and willing to override the vehicle."
- Road traffic and construction and use law apply to a modified car on any public road or place. Check whether the chosen private area counts as public.

### Insurance

- Germany, [VVG 23(1)](https://dejure.org/gesetze/VVG/23.html): after concluding the contract, the policyholder may not increase the insured risk, or let someone else do so, without the insurer's consent; an increase noticed later must be reported.
- UK: disclosure when buying a policy falls under the [Consumer Insurance (Disclosure and Representations) Act 2012](https://www.legislation.gov.uk/ukpga/2012/6). Duties during the policy term depend on the wording **[inference]**.
- US: depends on the policy. I found only non-authoritative guides saying undisclosed modifications can affect cover.
- Ask the insurer of the demo car in writing before stage 3. **[inference]** If the car is borrowed or rented, assume no cover until the owner and insurer say otherwise.

### Warranty

- US: a warrantor may not condition a warranty on using brand-named parts or services ([15 U.S.C. 2302(c)](https://www.law.cornell.edu/uscode/text/15/2302)). The FTC's position is that an aftermarket part alone does not void a warranty, but damage it causes need not be covered ([FTC, 2022](https://consumer.ftc.gov/consumer-alerts/2022/07/ftc-says-companies-warranty-restrictions-were-illegal), from a search summary).
- **[inference]** Splicing car wiring is harder to defend than a plug-in harness. Never cut car wires.

## Not established

- The owner's country or state, the car, and whether a private area is available.
- Any insurer's position on this setup.
- How the chosen car behaves on loss of camera messages, on relay switching and on hand override.
- Temperature of an iPhone 17 behind a windscreen under this load.
