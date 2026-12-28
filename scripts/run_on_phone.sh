#!/bin/sh
# Builds the app, installs it on the iPhone on the cable, runs one thing and copies the result files back. macOS.
#
#   sh scripts/run_on_phone.sh [ladder|selftest|selftest-ane|probe|live|fetch]     (default: ladder)
#
# ladder        the unattended ANE ladder (resumes if the app died in a rung); -fresh with FRESH=1
# selftest      Core ML against the reference fixtures;  selftest-ane: the same through the direct route
# probe         the older ANE probe (experiments/ane_probe)
# live          just launch the app
# fetch         only copy the result files from the phone
#
# Environment, all optional:
#   DEVELOPMENT_TEAM   your team id; or put it in ios/Local.xcconfig (docs/DEVICE_DAY.md)
#   BUNDLE_ID          bundle identifier; default from ios/Local.xcconfig, else com.example.openpilotphone
#   DEVICE             device name or UDID; default: the only iPhone devicectl lists
#   PROGRAM            ANE program for selftest-ane (dropin_io16, A_io16, base_io16, coremlc)
#   SKIP_BUILD=1       use the app already on the phone
#
# Not run on a Mac. Checked against Apple's "Interacting with devices using the command line": list devices,
# device install app, device process launch, device copy from and the appDataContainer options. Not checked there
# (third-party reports or memory): --console, --terminate-existing, app flags after "--", the key names in the
# device list's JSON, and xcodebuild's -allowProvisioning... options.
set -eu
cd "$(dirname "$0")/.."
MODE=${1:-ladder}
case "$MODE" in ladder|selftest|selftest-ane|probe|live|fetch) ;; *) sed -n '2,23p' "$0"; exit 2 ;; esac

xcconfig_value() {   # value of $1 in ios/Local.xcconfig, or nothing
    [ -f ios/Local.xcconfig ] && sed -n "s|^[[:space:]]*$1[[:space:]]*=[[:space:]]*\([^ /]*\).*|\1|p" ios/Local.xcconfig | tail -n 1 || true
}
BUNDLE_ID=${BUNDLE_ID:-$(xcconfig_value PRODUCT_BUNDLE_IDENTIFIER)}
BUNDLE_ID=${BUNDLE_ID:-com.example.openpilotphone}
TEAM=${DEVELOPMENT_TEAM:-$(xcconfig_value DEVELOPMENT_TEAM)}
OUT=ios/phone-results/$(date +%Y%m%d-%H%M%S)

command -v xcrun >/dev/null || { echo "xcrun not found: this needs a Mac with Xcode"; exit 1; }

# ---- the phone -------------------------------------------------------------------------------------------------------
if [ -z "${DEVICE:-}" ]; then
    LIST=$(mktemp)
    xcrun devicectl list devices --json-output "$LIST" >/dev/null
    DEVICE=$(python3 -I - "$LIST" <<'PY'
import json, sys
devices = json.load(open(sys.argv[1])).get("result", {}).get("devices", [])
phones = [d["hardwareProperties"]["udid"] for d in devices
          if d.get("hardwareProperties", {}).get("deviceType") == "iPhone" and d.get("hardwareProperties", {}).get("udid")]
print(phones[0] if len(phones) == 1 else "")
PY
)
    rm -f "$LIST"
    if [ -z "$DEVICE" ]; then
        xcrun devicectl list devices
        echo "Could not pick the iPhone by itself. Run again with DEVICE=<its name or UDID>."
        exit 1
    fi
fi
echo "device: $DEVICE   bundle id: $BUNDLE_ID"

# ---- build and install ----------------------------------------------------------------------------------------------
if [ "$MODE" != fetch ] && [ -z "${SKIP_BUILD:-}" ]; then
    command -v xcodegen >/dev/null || { echo "xcodegen not found: brew install xcodegen"; exit 1; }
    if [ -z "$TEAM" ]; then
        echo "No team id. Put DEVELOPMENT_TEAM in ios/Local.xcconfig or in the environment (docs/DEVICE_DAY.md, step 4)."
        exit 1
    fi
    (cd ios && xcodegen generate)
    mkdir -p build/device
    if ! xcodebuild -project ios/OpenpilotPhone.xcodeproj -scheme OpenpilotPhone -configuration Release \
            -destination "platform=iOS,id=$DEVICE" -derivedDataPath build/device \
            -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
            DEVELOPMENT_TEAM="$TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" build > build/device/xcodebuild.log 2>&1; then
        grep -E "error:|error :" build/device/xcodebuild.log | head -n 30
        echo "Build failed. Full log: build/device/xcodebuild.log"
        exit 1
    fi
    xcrun devicectl device install app --device "$DEVICE" build/device/Build/Products/Release-iphoneos/OpenpilotPhone.app
fi

# ---- run and copy back ----------------------------------------------------------------------------------------------
mkdir -p "$OUT"

# The phone must be unlocked. --console shows the app's output and returns when the app ends.
launch() {
    xcrun devicectl device process launch --console --terminate-existing --device "$DEVICE" "$BUNDLE_ID" -- "$@" 2>&1 |
        tee -a "$OUT/console.log" || true
}

fetch() {   # $@: file names in the app's Documents folder
    for f in "$@"; do
        if xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
                --source "Documents/$f" --destination "$OUT/$f" >/dev/null 2>&1; then
            echo "copied $OUT/$f"
        else
            echo "no $f on the phone (or it could not be copied)"
        fi
    done
}

PROGRAM=${PROGRAM:-dropin_io16}
case "$MODE" in
ladder)
    FIRST=${FRESH:+-fresh}
    attempt=1
    while [ "$attempt" -le 30 ]; do
        echo "---- ladder, launch $attempt ----"
        # shellcheck disable=SC2086
        launch -aneladder -exitwhendone $FIRST
        FIRST=
        fetch ane_ladder.txt ane_ladder.json
        if grep -q '"finished" : true' "$OUT/ane_ladder.json" 2>/dev/null; then break; fi
        echo "The ladder did not finish (the app ended or was stopped). Launching again: it skips the rung it died in."
        echo "Press Ctrl-C to stop here."
        sleep 10
        attempt=$((attempt + 1))
    done
    [ -f "$OUT/ane_ladder.txt" ] && sed -n '1,45p' "$OUT/ane_ladder.txt"
    ;;
selftest)     launch -selftest -units all -exitwhendone; fetch selftest.txt ;;
selftest-ane) launch -selftest -backend ane -program "$PROGRAM" -exitwhendone; fetch "selftest_ane_$PROGRAM.txt" ;;
probe)        echo "The probe does not exit by itself: press Ctrl-C after ANEPROBE DONE, then run: sh $0 fetch"
              launch -aneprobe; fetch aneprobe.txt ;;
live)         launch ;;
fetch)        fetch ane_ladder.txt ane_ladder.json selftest.txt "selftest_ane_$PROGRAM.txt" aneprobe.txt ;;
esac
echo "results: $OUT"
