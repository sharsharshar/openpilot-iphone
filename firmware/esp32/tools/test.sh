#!/usr/bin/env bash
# Every firmware check that needs no hardware. Export ESP-IDF 5.5.1 first (qemu-system-xtensa on the path too).
# Usage: test.sh SCRATCH_DIR [PY=<python of firmware/sim> OPENDBC=<pinned clone>]   (the last two add the phone end to end run)
# Fetches esp_tinyusb from the ESP component registry. Builds run one after another. Linux; macOS is not tested.
set -euo pipefail
S=$(mkdir -p "$1" && cd "$1" && pwd)
shift
for a in "$@"; do export "${a?}"; done
proj="$(cd "$(dirname "$0")/.." && pwd)"
cd "$proj"
openssl rand -hex 32 > "$S/test.key"
echo bench-only-password > "$S/test.wifi"
printf 'CONFIG_OPL_KEY_FILE="%s"\nCONFIG_OPL_WIFI_PASS_FILE="%s"\n' "$S/test.key" "$S/test.wifi" > "$S/sdk.keys"
echo CONFIG_OPL_CAR_TX_ENABLED=y > "$S/sdk.tx"
printf 'CONFIG_OPL_CAR_TX_ENABLED=y\nCONFIG_OPL_KEY_FILE="%s"\n' "$S/missing.key" > "$S/sdk.nokey"
echo CONFIG_OPL_TRANSPORT_USB_NCM=y > "$S/sdk.ncm"

build() {  # name target defaults...
  local name=$1
  shift
  if ! tools/build.sh "$S/$name" "$@" > "$S/$name.log" 2>&1; then
    echo "BUILD FAILED $name, see $S/$name.log"
    exit 1
  fi
  if grep -E "(main|gate|node)/[^ ]*: warning:" "$S/$name.log"; then exit 1; fi
  echo "built $name: $(stat -c %s "$S/$name/opl_bridge.bin") byte image"
}

build esp32-wifi         esp32   "$S/sdk.keys"
build esp32-wifi-tx      esp32   "$S/sdk.keys" "$S/sdk.tx"
build esp32s3-wifi       esp32s3 "$S/sdk.keys"
build esp32s3-wifi-tx    esp32s3 "$S/sdk.keys" "$S/sdk.tx"
build esp32s3-ncm-tx     esp32s3 "$S/sdk.keys" "$S/sdk.ncm" "$S/sdk.tx"
build esp32s2-wifi-tx    esp32s2 "$S/sdk.keys" "$S/sdk.tx"
build esp32c5-wifi-tx    esp32c5 "$S/sdk.keys" "$S/sdk.tx"
build esp32c6-wifi-tx    esp32c6 "$S/sdk.keys" "$S/sdk.tx"
build esp32p4-ncm-tx     esp32p4 "$S/sdk.keys" "$S/sdk.tx"

if tools/build.sh "$S/nokey" esp32 "$S/sdk.nokey" > "$S/nokey.log" 2>&1 || ! grep -q "needs a provisioned key" "$S/nokey.log"; then
  echo "FAILED: a car transmit build without a key must stop with the key message"
  exit 1
fi
echo "car transmit without a key: refused"

host/build.sh "$S/native_tx" 1
host/build.sh "$S/native_locked" 0
"$S/native_tx" > "$S/native_tx.txt"
"$S/native_locked" > "$S/native_locked.txt"
build selftest-esp32        esp32   sdkconfig.selftest "$S/sdk.keys" "$S/sdk.tx"
build selftest-esp32-locked esp32   sdkconfig.selftest
build selftest-esp32s3      esp32s3 sdkconfig.selftest "$S/sdk.keys" "$S/sdk.tx"
compare() {  # build chip native
  python tools/qemu.py "$S/$1" "$2" --timeout 600 > "$S/$1.qemu.txt" || { echo "FAILED: $1 did not finish in QEMU"; exit 1; }
  echo "== $1 against native"
  python tools/compare.py "$S/$3.txt" "$S/$1.qemu.txt"
  grep -E "^(TIMING|ST stack_free)" "$S/$1.qemu.txt"
}
compare selftest-esp32        esp32   native_tx
compare selftest-esp32-locked esp32   native_locked
compare selftest-esp32s3      esp32s3 native_tx

build qemu-e2e esp32 sdkconfig.qemu_e2e "$S/sdk.keys" "$S/sdk.tx"
if [ -n "${PY:-}" ] && [ -n "${OPENDBC:-}" ]; then
  BUILD="$S/host" OPENDBC="$OPENDBC" PYTHONDONTWRITEBYTECODE=1 timeout 300 "$PY" tools/qemu_e2e.py "$S/qemu-e2e" "$S/test.key" \
    > "$S/e2e.txt" 2>&1 || { echo "FAILED: end to end, see $S/e2e.txt"; exit 1; }
  grep -E "^(phone|MODEL_CMD lines|gate task|QEMU)" "$S/e2e.txt"
else
  echo "end to end with the phone process: skipped (no PY and OPENDBC)"
fi
echo "ALL FIRMWARE CHECKS PASSED"
