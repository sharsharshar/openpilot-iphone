#!/bin/sh
# Compiles ios/OpenpilotPhone/CarLink.swift with a Swift toolchain (SWIFTC) and runs it against the stand-in bridge.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
link=$here/..
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
SWIFTC=${SWIFTC:-swiftc}
CC=${CC:-cc}
PORT=${PORT:-47817}
for f in opl_proto opl_client; do $CC -std=c11 -Wall -Wextra -Werror -O2 -I"$link" -c "$link/$f.c" -o "$out/$f.o"; done
$CC -std=c11 -Wall -Wextra -Werror -O2 -I"$link" "$link/tools/opl_fakebridge.c" "$out/opl_proto.o" -o "$out/bridge"
printf '#include "opl_proto.h"\n#include "opl_client.h"\n#include <ifaddrs.h>\n#include <net/if.h>\n' >"$out/bridging.h"
cp "$here/carlink_main.swift" "$out/main.swift"
$SWIFTC -swift-version 5 -warnings-as-errors -import-objc-header "$out/bridging.h" -Xcc -I"$link" \
  "$link/../ios/OpenpilotPhone/CarLink.swift" "$out/main.swift" "$out/opl_proto.o" "$out/opl_client.o" -o "$out/carlink_test"
head -c 32 /dev/urandom >"$out/key"
"$out/bridge" -k "$out/key" -p "$PORT" -t 4.5 >"$out/bridge.log" &
"$out/bridge" -k "$out/key" -p $((PORT + 1)) -t 12 -o >"$out/old.log" &
sleep 0.2
"$out/carlink_test" "$out/key" "$PORT" || { cat "$out/bridge.log"; exit 1; }
cat "$out/bridge.log"
echo "CarLink test passed"
