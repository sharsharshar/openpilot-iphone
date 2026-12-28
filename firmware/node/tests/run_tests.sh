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
  $CC -std=c11 -Wall -Wextra -Werror -O1 $san $inc -DGATE_CAR_TX_ENABLED=$tx "$here/test_node.c" "$here/peek.c" \
    "$root/firmware/sim/car.c" "$root/link/opl_proto.c" "$root/link/opl_client.c" "$build/gate$tx.o" -o "$build/test_node$tx"
  "$build/test_node$tx"
done

# Long drives with a phone clock of its own and a bad network. Optimised: hours of simulated time.
$CC $gate -Wall -Wextra -Werror $inc -I"$root/firmware/gate/vendor" -DGATE_CAR_TX_ENABLED=1 -c "$root/firmware/gate/gate.c" -o "$build/gate_drive.o"
$CC -std=c11 -Wall -Wextra -Werror -O2 $inc -DGATE_CAR_TX_ENABLED=1 "$here/test_drive.c" "$root/firmware/node/node.c" \
  "$root/firmware/sim/car.c" "$root/link/opl_proto.c" "$root/link/opl_client.c" "$build/gate_drive.o" -o "$build/test_drive"
pids=""
for i in 0 1 2 3; do
  "$build/test_drive" "$i" 4 >"$build/drive$i.log" &
  pids="$pids $!"
done
failed=0
for p in $pids; do wait "$p" || failed=1; done
cat "$build"/drive[0-3].log
[ "$failed" = 0 ]
