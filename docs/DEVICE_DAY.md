# First day with the phone

Goal: one unattended run on the iPhone that answers what the Neural Engine will take, how fast it is, and how close
its numbers are.

Nothing below has been run on a Mac or an iPhone. Developer Mode and the basic `devicectl` commands were checked
against Apple's documentation. Steps marked (unverified) are from memory or from third parties, and the script's header
lists the options it could not check.

## You need

- A Mac with a current Xcode. It must support the iOS version on the phone (iOS 26 needs Xcode 26 or later).
- The iPhone 17 and a USB cable.
- An Apple ID. A free one works.
- A charger for the phone.

## Set up, once

On the Mac:

1. Install Xcode from the Mac App Store. Open it once. Accept the licence and let it install the iOS components.
2. Install [Homebrew](https://brew.sh), then run `brew install xcodegen`.
3. In Xcode: Settings, Accounts, add your Apple ID. It gives you a "Personal Team".
4. Get the code and open the project:

       git clone https://github.com/sharsharshar/openpilot-iphone.git
       cd openpilot-iphone/ios && xcodegen generate && open OpenpilotPhone.xcodeproj

On the phone:

5. Plug it in, unlock it, and answer "Trust This Computer" with Trust. Wait until Xcode shows it at the top of the window.
6. Turn on Developer Mode: Settings, Privacy & Security, Developer Mode. The switch appears only after the phone has
   been paired with Xcode. Restart when asked, then tap Enable and enter your passcode.
7. Set Settings, Display & Brightness, Auto-Lock to Never for the session.

Back in Xcode:

8. Select the OpenpilotPhone target, then Signing & Capabilities. Choose your Personal Team. Change the bundle
   identifier to something of your own, like `com.yourname.openpilotphone`. Pick the phone at the top of the window
   and press Run once. This creates your signing certificate.
9. If the phone says "Untrusted Developer": Settings, General, VPN & Device Management, your Apple ID, Trust
   (unverified). Then press Run again.
10. Read your team id (unverified):

        security find-certificate -c "Apple Development" -p | openssl x509 -noout -subject

    It is the ten characters after `OU=`. Write `ios/Config/Local.xcconfig` (git ignores it):

        DEVELOPMENT_TEAM = XXXXXXXXXX
        PRODUCT_BUNDLE_IDENTIFIER = com.yourname.openpilotphone

    `xcodegen generate` rewrites the project, so settings you choose in Xcode are lost. Keep them in this file.

## Run it

With the phone unlocked and on the cable, in the `openpilot-iphone` folder:

    sh scripts/run_on_phone.sh

This builds, installs, starts the ladder and copies `ane_ladder.txt` and `ane_ladder.json` to
`ios/phone-results/<time>/`. Leave the app in front. If the app dies, the script starts it again and the ladder skips
the step it died in.

Without the script: run the app from Xcode, tap "Run ANE ladder", then "Share the ladder report" (AirDrop to the Mac).
The files also show in the Files app under On My iPhone, Openpilot Phone.

Other things the script does: `selftest`, `selftest-ane`, `probe`, `live`, `fetch`. `FRESH=1` restarts an unfinished
ladder from the beginning. The "Backend" picker in the app runs the live camera view on either route.

Limits, so you can plan: each timing loop stops after 200 runs or 60 seconds, each 40-step error check after 60
seconds, a compile or load is given up after 180 seconds, and the search for a failing piece stops after 7 minutes per
program. How long a whole ladder takes on the phone is not known.

Send back the whole `ios/phone-results/<time>/` folder, pass or fail. The report holds the phone model and iOS
version, not personal data.

## Reading the report

The top of `ane_ladder.txt` is one line per step: status, compile and load seconds, median and p95 evaluate
milliseconds, output error, pass. Details and Apple's own error text follow.

Errors are compared with the float32 reference outputs in `fixtures/`. `pass = 1` means every step was inside the
self-test limits (mean difference under 0.05, largest under 3.0); `steps` is how many were checked, 80 when nothing
was cut short for being slow. The model runs at 20 frames per second, so a frame
has 50 ms for packing, evaluating and unpacking together.

| step | what it asks | if it fails |
|---|---|---|
| `env` | are the private classes there, what does the phone say about its Neural Engine | missing classes: the direct route is closed on this iOS; read the `coreml` steps |
| `identity` | can an app compile, load and run one convolution | compile error: Apple's text says why (sandbox, entitlement, format). Wrong values: our surface layout is wrong; the `modelAttributes` lines show what the model reports. `assume_layout = 1`: the report could not be used and 64-byte rows gave the right values; later steps then use them too |
| `io_order` | with several inputs, which order do they bind in | the number `order` is what worked: 0 as reported, 1 by name, 2 by signature |
| `state` | do small inputs work, and the carried state | `rank4_needed = 1`: inputs must have four dimensions; later steps then use that |
| `piece1` ... | the model cut short, longer each step | the first failing piece narrows down where the compiler stops |
| `whole_dropin_io16` | the model with all the exact Neural Engine rewrites (no `linear`) | see `chain_` below |
| `whole_A_io16` | the model with only the four smallest exact rewrites | same |
| `whole_base_io16` | the shipped model, float16 inputs | same |
| `whole_coremlc` | the MIL Core ML's own compiler wrote, unchanged | same |
| `chain_...` | runs only for a program that failed whole: which operations are refused | `REFUSED alone` names them with Apple's text. `covers the whole program` means the model still runs, with the refused operations done on the CPU. That is a fallback for correct numbers, not for speed. `STOPPED` means something other than the compiler failed, so nothing is concluded about operations. The table shows how many pieces ran on the Neural Engine (`ane_pieces`) |
| `qos` | does the priority class change the evaluate time | |
| `coreml_...` | the same model through Core ML, each compute setting | large errors here are a finding: on the iOS 26 simulator Core ML gives different numbers for this model |
| `plan_...` | where Core ML itself would put each operation | |

A step marked `crashed` ended the app. Its title says which program and how far. After a new build the ladder starts over;
the older report is kept on the phone as `ane_ladder_before.json`.

Useful lines to search for: `ASSUMPTION` (the model did not report something and we guessed), `copied each step`
(the state could not be carried without copying), `compiled before: 1` (the compile time is a cached one).

## Every 7 days

A free Apple ID's signing lasts 7 days. After that the app will not open. Run the script again with the phone
plugged in. A free account also allows only a few such apps on the phone at once.

## If something goes wrong

- `No profiles for ...` or `failed to register bundle identifier`: pick another bundle identifier in
  `ios/Config/Local.xcconfig`.
- The script cannot pick the phone: `xcrun devicectl list devices`, then `DEVICE="<name>" sh scripts/run_on_phone.sh`.
- `devicectl` refuses an option: `xcrun devicectl help device process launch` shows what your Xcode takes. Use the
  button in the app meanwhile.
- The phone gets hot: the report records the thermal state of every step. Let it cool and use `FRESH=1`.

## The first drive

The phone only watches: it calibrates, runs the model and records. It controls nothing. None of this has run on a
phone yet, so treat the first drive as a test of the recording itself.

Before, parked:

1. Run the app once and allow Camera and Location (keep Precise Location on) and, if asked, Motion. Turn off Portrait
   Orientation Lock in Control Center.
2. Mount the phone as in [MOUNT_REQUIREMENTS.md](../hardware/MOUNT_REQUIREMENTS.md): screen to the driver, USB port to
   the driver's right. Clean the windscreen in front of the lens. Plug in the charger. Check the law where you drive.
3. On level ground, check the "Mount:" line: right way round, little roll, about level. It cannot see left or right aim:
   line that up by eye. After moving the phone, tap "Reset calibration".
4. Record half a minute, stop, and open the video in the Files app: road the right way up and sharp far away.
5. Check the free space line (about 8 GB an hour, plus about 10 GB if all the automatic RAW photo bursts run).
6. Before pulling away, tap "Record drive", or switch on "Record by itself" with its start speed.

During: drive as you always do. The driver never touches or reads the phone; a passenger may, or use the auto-start.
Calibration needs straight driving faster than 25 km/h with a GPS fix: at least half a minute of it, likely a few
minutes on a real road. The app keeps the screen on; leave it in front, because going to the background ends the
recording.

After, parked: tap "Stop recording" (it also ends by itself after ten minutes of standing still). Copy the folder from Files, On My
iPhone, Openpilot Phone, `drives`, or through Finder, into `drives/` on the computer and run
[drive_check](../experiments/drive_check/README.md):

    python experiments/drive_check/drive_check.py drives/<folder>

Calibration is kept for the next drive. Reset it whenever the phone has been remounted.

Privacy: a recording shows roads, people, number plates and where you were. Nothing uploads it, but a phone backup may
include it. Keep it out of git and delete it when done.

Heat: a phone behind a windscreen in sun gets hot. Apple gives 0 to 35 C for use. Watch the "phone:" line; at HOT, stop
and cool it (air conditioning, never the heater vent). iOS may dim the screen or stop the camera on its own.

## The car

Not part of this day. Read [DEMO_SAFETY.md](DEMO_SAFETY.md) before the phone goes anywhere near a car. The app's
"Car link" section only connects and shows the bridge's state; the camera pipeline sends nothing over it.
