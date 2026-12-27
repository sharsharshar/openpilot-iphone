#!/bin/sh
# ANEDirect and ANEChain against fake private classes, so that everything but Apple's compiler is exercised. macOS:
#   sh experiments/ane_direct/tests/run_fake_tests.sh [-v]
set -e
cd "$(dirname "$0")/.."
B=$(mktemp -d)
trap 'rm -rf "$B"' EXIT
FLAGS="-g -O1 -Wall -Wextra -Wno-unused-parameter -Wno-unused-command-line-argument -fsanitize=address,undefined -fno-sanitize-recover=undefined -Isrc -Itests"
for f in src/anecore.c src/ANEChain.c src/ANEDirect.m tests/fake_ane.m tests/test_anedirect.m; do
    xcrun clang $FLAGS -fobjc-arc -c "$f" -o "$B/$(basename "${f%.*}").o"
done
xcrun clang $FLAGS "$B"/*.o -framework Foundation -framework IOSurface -o "$B/test_anedirect"
"$B/test_anedirect" "$@"
