#!/bin/sh
# Builds the self-test script natively. Usage: build.sh OUTPUT [0|1]   (1: car modes allowed, the default)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$here/../../..
out=$1
tx=${2:-1}
obj=$(mktemp -d)
trap 'rm -rf "$obj"' EXIT
CC=${CC:-cc}
inc="-I$root/firmware/gate -I$root/firmware/node -I$root/link -I$root/firmware/sim -I$here/../main"
gate="-std=gnu11 -Os -funsigned-char -ffp-contract=fast"
if $CC -Werror -fsingle-precision-constant -x c -c /dev/null -o "$obj/probe.o" 2>/dev/null; then gate="$gate -fsingle-precision-constant"; fi
warn="-Wall -Wextra -Werror -Wno-unused-parameter"
$CC $gate $warn $inc -I"$root/firmware/gate/vendor" -DGATE_CAR_TX_ENABLED=$tx -c "$root/firmware/gate/gate.c" -o "$obj/gate.o"
for src in "$root/firmware/node/node.c" "$root/link/opl_proto.c"; do
  $CC -std=gnu11 -O2 -funsigned-char $warn $inc -c "$src" -o "$obj/$(basename "$src" .c).o"
done
for src in "$root/firmware/sim/car.c" "$here/../main/selftest_script.c" "$here/main.c"; do
  $CC -std=gnu11 -O2 -funsigned-char -ffp-contract=off $warn $inc -c "$src" -o "$obj/$(basename "$src" .c).o"
done
$CC "$obj"/*.o -o "$out"
