#!/usr/bin/env bash
# One firmware build in its own folder, with its own sdkconfig, so that variants do not disturb each other.
# Usage: build.sh BUILD_DIR TARGET [extra sdkconfig defaults file ...]    (IDF exported; run from anywhere)
# Do not run two different targets at once: they share managed_components/ and dependencies.lock in the project folder.
set -euo pipefail
proj="$(cd "$(dirname "$0")/.." && pwd)"
dir=$(mkdir -p "$1" && cd "$1" && pwd)
target=$2
shift 2
defaults="$proj/sdkconfig.defaults"
for f in "$@"; do defaults="$defaults;$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"; done
rm -f "$dir/sdkconfig"
idf.py -C "$proj" -B "$dir" -DIDF_TARGET="$target" -DSDKCONFIG="$dir/sdkconfig" -DSDKCONFIG_DEFAULTS="$defaults" build
