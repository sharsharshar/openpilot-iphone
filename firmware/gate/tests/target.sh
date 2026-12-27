#!/usr/bin/env bash
# ESP32 checks. Needs an activated ESP-IDF (. export.sh). Usage: target.sh PY=<python> BUILD=<dir>
#  1. gate.c with -Wall -Wextra -Werror for esp32 and esp32s3, locked and unlocked, with code and RAM size
#  2. if qemu-system-xtensa is there: the host trace replayed on an emulated ESP32
set -euo pipefail
for a in "$@"; do export "${a?}"; done
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE="$(dirname "$TESTS")"
PY="${PY:-python3}"
BUILD="${BUILD:-$TESTS/build}"
mkdir -p "$BUILD/xtensa"

FLAGS="-std=gnu11 -Os -mlongcalls -ffunction-sections -fdata-sections -fsingle-precision-constant -Wall -Wextra -Wstrict-prototypes -Werror"
for chip in esp32 esp32s3; do
  for unlocked in 0 1; do
    obj="$BUILD/xtensa/gate_${chip}_$unlocked.o"
    # shellcheck disable=SC2086
    "xtensa-$chip-elf-gcc" $FLAGS -DGATE_CAR_TX_ENABLED=$unlocked -I"$GATE" -I"$GATE/vendor" -c "$GATE/gate.c" -o "$obj"
    "xtensa-$chip-elf-size" -A "$obj" | awk -v n="$chip GATE_CAR_TX_ENABLED=$unlocked" '
      $1 ~ /^\.(text|literal)/ { code += $2 } $1 ~ /^\.rodata/ { ro += $2 } $1 ~ /^\.data/ { data += $2 } $1 ~ /^\.bss/ { bss += $2 }
      END { printf "  %s: code %d B, constants %d B, RAM %d B (data %d + bss %d)\n", n, code, ro, data + bss, data, bss }'
  done
done
echo "xtensa compile ok (-Wall -Wextra -Werror)"

if ! command -v qemu-system-xtensa >/dev/null || ! command -v idf.py >/dev/null; then
  echo "QEMU replay SKIPPED: qemu-system-xtensa or idf.py not on PATH"
  exit 0
fi
"$PY" -B "$TESTS/make_trace.py" "$BUILD/target/trace"
rm -rf "$BUILD/target/idf" "$BUILD/target/sdkconfig"
idf.py -C "$TESTS/target" -B "$BUILD/target/idf" -DSDKCONFIG="$BUILD/target/sdkconfig" -DGATE_TRACE_DIR="$BUILD/target/trace" \
  -DIDF_TARGET=esp32 build > "$BUILD/target/build.log" 2>&1 || { tail -40 "$BUILD/target/build.log"; exit 1; }
(cd "$BUILD/target/idf" && python -m esptool --chip esp32 merge_bin --fill-flash-size 4MB -o flash.bin @flash_args >/dev/null)
: > "$BUILD/target/qemu.log"
qemu-system-xtensa -machine esp32 -nographic -no-reboot -drive file="$BUILD/target/idf/flash.bin",if=mtd,format=raw \
  < /dev/null > "$BUILD/target/qemu.log" 2>&1 &
qemu=$!
for _ in $(seq 120); do
  if grep -q "GATE REPLAY\|Guru Meditation\|abort()" "$BUILD/target/qemu.log" || ! kill -0 $qemu 2>/dev/null; then break; fi
  sleep 1
done
kill $qemu 2>/dev/null || true
grep -E "^op |GATE REPLAY|Guru|abort" "$BUILD/target/qemu.log" || { tail -20 "$BUILD/target/qemu.log"; exit 1; }
grep -q "GATE REPLAY .* mismatches=0 " "$BUILD/target/qemu.log"
echo "QEMU replay ok"
