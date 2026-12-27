#!/bin/sh
# Codec and client tests under ASan + UBSan, then a decoder fuzz run. FUZZ_SECONDS=0 skips fuzzing. CC picks the compiler.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
link=$here/..
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
CC=${CC:-cc}
FUZZ_SECONDS=${FUZZ_SECONDS:-60}
FLAGS="-std=c11 -Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -I$link -I$here"
SRC="$link/opl_proto.c $link/opl_client.c"
for t in test_proto test_client; do
  $CC $FLAGS $SRC "$here/$t.c" -o "$out/$t"
  "$out/$t"
done
if [ "$FUZZ_SECONDS" -gt 0 ]; then
  if command -v clang >/dev/null && clang -std=c11 -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -g -O1 \
       -I"$link" -I"$here" $SRC "$here/fuzz.c" -o "$out/fuzz" 2>"$out/fuzz.err"; then
    mkdir "$out/corpus"
    "$out/fuzz" -max_total_time="$FUZZ_SECONDS" -max_len=1600 -print_final_stats=1 -artifact_prefix="$out/" "$out/corpus" \
      >"$out/fuzz.log" 2>&1 || { tail -50 "$out/fuzz.log"; exit 1; }
    grep -E "^Done|stat::number_of_executed|cov:" "$out/fuzz.log" | tail -3
  else
    echo "libFuzzer not available, using the random mutator"
    $CC $FLAGS -DOPL_RANDOM_FUZZ $SRC "$here/fuzz.c" -o "$out/fuzz"
    "$out/fuzz" "$FUZZ_SECONDS"
  fi
fi
echo "all link tests passed"
