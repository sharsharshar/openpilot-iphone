#!/bin/sh
# Host test of the platform layer, no ESP-IDF needed. Usage: run_tests.sh [BUILD=<dir>] [SRC=<repository>]
# SRC: build the firmware sources of another tree (an old commit, a mutant) with the stubs and scenarios of this one.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
SRC=$here/../../..
BUILD=
for a in "$@"; do export "${a?}"; done
if [ -z "$BUILD" ]; then BUILD=$(mktemp -d); trap 'rm -rf "$BUILD"' EXIT; fi
mkdir -p "$BUILD"
CC=${CC:-cc}
main=$SRC/firmware/esp32/main
inc="-I$here/stubs -I$main -I$SRC/firmware/node -I$SRC/firmware/gate -I$SRC/link -I$SRC/firmware/sim"
gate="-std=gnu11 -O1 -g -DGATE_CAR_TX_ENABLED=1"
if $CC -Werror -fsingle-precision-constant -x c -c /dev/null -o "$BUILD/probe.o" 2>/dev/null; then gate="$gate -fsingle-precision-constant"; fi
warn="-Wall -Wextra -Werror -Wno-unused-parameter"
build() {  # output controllers
  o=$BUILD/obj-$2
  mkdir -p "$o"
  $CC $gate $warn $inc -I"$SRC/firmware/gate/vendor" -c "$SRC/firmware/gate/gate.c" -o "$o/gate.o"
  for src in "$main/app_main.c" "$main/can_bus.c" "$main/net.c" "$main/safety_io.c" "$SRC/firmware/node/node.c" \
             "$SRC/link/opl_proto.c" "$SRC/firmware/sim/car.c" "$here/platform.c"; do
    $CC -std=gnu11 -O1 -g $warn $inc -DSOC_TWAI_CONTROLLER_NUM="$2" -c "$src" -o "$o/$(basename "$src" .c).o"
  done
  $CC "$o"/*.o -lm -o "$1"
}
build "$BUILD/platform" 2
build "$BUILD/platform1" 1
fail=0
for s in drive busoff0 busoff2 deaf0 deaf2 stucktx0 stucktx2 relaystuck nocantx phonedeath reconnect junkflood; do
  "$BUILD/platform" $s || fail=1
done
"$BUILD/platform1" onecontroller || fail=1
[ $fail = 0 ] && echo "platform host test passed" || { echo "platform host test FAILED"; exit 1; }
