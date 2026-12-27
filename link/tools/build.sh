#!/bin/sh
# Builds the bench client and the stand-in bridge into link/tools/build. macOS and Linux.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/build"
for p in opl_bench opl_fakebridge; do
  ${CC:-cc} -std=c11 -Wall -Wextra -Werror -O2 -I"$here/.." "$here/$p.c" "$here/../opl_proto.c" "$here/../opl_client.c" -o "$here/build/$p"
done
echo "built $here/build/opl_bench and $here/build/opl_fakebridge"
