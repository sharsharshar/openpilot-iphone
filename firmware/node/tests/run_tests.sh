#!/bin/sh
# node.c unit tests, car modes allowed and locked, with AddressSanitizer and UBSan. Usage: run_tests.sh [BUILD_DIR]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$here/../../..
build=${1:-${BUILD:-$here/build}}
mkdir -p "$build"
CC=${CC:-cc}
san="-g -fsanitize=address,undefined -fno-sanitize-recover=all"
inc="-I$root/firmware/gate -I$root/firmware/node -I$root/firmware/sim -I$root/link"
gate="-std=gnu11 -Os -funsigned-char -ffp-contract=fast"
if $CC -Werror -fsingle-precision-constant -x c -c /dev/null -o "$build/probe.o" 2>/dev/null; then gate="$gate -fsingle-precision-constant"; fi
for tx in 1 0; do
  $CC $gate -Wall -Wextra -Werror $san $inc -I"$root/firmware/gate/vendor" -DGATE_CAR_TX_ENABLED=$tx -c "$root/firmware/gate/gate.c" -o "$build/gate$tx.o"
  $CC -std=c11 -Wall -Wextra -Werror -O1 $san $inc -DGATE_CAR_TX_ENABLED=$tx "$here/test_node.c" "$root/firmware/node/node.c" \
    "$root/firmware/sim/car.c" "$root/link/opl_proto.c" "$root/link/opl_client.c" "$build/gate$tx.o" -o "$build/test_node$tx"
  "$build/test_node$tx"
done
