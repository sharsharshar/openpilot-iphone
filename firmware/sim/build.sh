#!/bin/sh
# Builds the virtual bridge. Usage: build.sh [OUTPUT]   (default firmware/sim/build/sim). Linux; macOS is not tested.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$here/../..
out=${1:-$here/build/sim}
obj=$(mktemp -d)
trap 'rm -rf "$obj"' EXIT
mkdir -p "$(dirname "$out")"
CC=${CC:-cc}
inc="-I$root/firmware/gate -I$root/firmware/node -I$root/link -I$here"
# gate.c gets what it gets on the ESP32, as far as a host compiler allows. clang has no single-precision-constant.
gate="-std=gnu11 -Os -funsigned-char -ffp-contract=fast"
if $CC -Werror -fsingle-precision-constant -x c -c /dev/null -o "$obj/probe.o" 2>/dev/null; then gate="$gate -fsingle-precision-constant"; fi
warn="-Wall -Wextra -Werror"
$CC $gate $warn -g $inc -I"$root/firmware/gate/vendor" -DGATE_CAR_TX_ENABLED=1 -c "$root/firmware/gate/gate.c" -o "$obj/gate.o"
for src in "$root/firmware/node/node.c" "$root/link/opl_proto.c" "$here/car.c" "$here/sim.c"; do
  $CC -std=c11 -O2 -g $warn $inc ${SIM_CFLAGS:-} -c "$src" -o "$obj/$(basename "$src" .c).o"
done
$CC ${SIM_LDFLAGS:-} "$obj"/*.o -o "$out"
