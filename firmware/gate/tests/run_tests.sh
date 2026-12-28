#!/usr/bin/env bash
# All gate checks. Usage: run_tests.sh PY=<python> [OPENDBC=<clone>] [BUILD=<dir>]
#   PY       Python 3.11 or 3.12 with: numpy pycapnp pycryptodome tqdm cffi
#   OPENDBC  clone of commaai/opendbc at the pinned commit; cloned into BUILD when not given
# A C compiler (cc) is needed. The ESP32 step runs when ESP-IDF is activated (. export.sh), else it is reported as skipped.
set -uo pipefail
for a in "$@"; do export "${a?}"; done
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE="$(dirname "$TESTS")"
PY="${PY:-python3}"
export BUILD="${BUILD:-$TESTS/build}"
export OPENDBC="${OPENDBC:-$BUILD/opendbc}"
export PYTHONDONTWRITEBYTECODE=1
COMMIT=38bf7e4dfdb7c31ef66bec2af7ef30f3ddf01331
mkdir -p "$BUILD"

if [ ! -d "$OPENDBC/.git" ]; then
  git clone --filter=blob:none https://github.com/commaai/opendbc "$OPENDBC" || exit 1
  git -C "$OPENDBC" checkout --quiet "$COMMIT" || exit 1
fi
if [ "$(git -C "$OPENDBC" rev-parse HEAD)" != "$COMMIT" ]; then
  echo "OPENDBC is not at $COMMIT"
  exit 1
fi

failed=()
skipped=()
step() {
  local name="$1"
  shift
  echo "== $name"
  "$@" || failed+=("$name")
}

step "vendor equals pinned commit" "$GATE/verify_vendor.sh" "$OPENDBC"
step "gate rules" "$PY" "$TESTS/test_rules.py"
step "release rules" "$PY" "$TESTS/test_release.py"
step "differential against upstream" "$PY" "$TESTS/test_differential.py"
step "mutation check" "$PY" "$TESTS/mutate.py"
step "upstream suite on vendored headers, upstream flags" "$PY" "$TESTS/upstream.py" upstream
step "upstream suite on vendored headers, ESP32 flags" "$PY" "$TESTS/upstream.py" esp32
if command -v xtensa-esp32-elf-gcc >/dev/null; then
  step "ESP32 compile and replay" "$TESTS/target.sh"
else
  skipped+=("ESP32 compile and replay (xtensa-esp32-elf-gcc not on PATH)")
fi

for s in "${skipped[@]+"${skipped[@]}"}"; do echo "SKIPPED: $s"; done
if [ "${#failed[@]}" -ne 0 ]; then
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
echo "all gate checks that ran passed"
