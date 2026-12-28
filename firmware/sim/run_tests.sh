#!/usr/bin/env bash
# Node unit tests and mutation check, end to end scenarios against the virtual bridge, and the full chain with opendbc's Ford code.
# Usage: run_tests.sh [PY=<python>] [OPENDBC=<clone>] [BUILD=<dir>] [REPEATS=N] [LOSS_SECONDS=S]
#   PY        Python 3.11 or 3.12 with: numpy pycapnp pycryptodome cffi
#   OPENDBC   clone of commaai/opendbc at the pinned commit; cloned into BUILD when not given
#   REPEATS   repeats of every scenario, for min/median/max (default 1, about 3 minutes; each repeat adds about as much)
# Runs at most two checks at once. Needs a C compiler. Linux; macOS is not tested.
set -uo pipefail
for a in "$@"; do export "${a?}"; done
SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PY="${PY:-python3}"
export BUILD="${BUILD:-$SIM/build}"
export OPENDBC="${OPENDBC:-$BUILD/opendbc}"
export REPEATS="${REPEATS:-1}"
export LOSS_SECONDS="${LOSS_SECONDS:-8}"
export PYTHONDONTWRITEBYTECODE=1
COMMIT=38bf7e4dfdb7c31ef66bec2af7ef30f3ddf01331
LOGS="$BUILD/logs"
rm -rf "$LOGS"
mkdir -p "$LOGS"

if [ ! -d "$OPENDBC/.git" ]; then
  git clone --filter=blob:none https://github.com/commaai/opendbc "$OPENDBC" || exit 1
  git -C "$OPENDBC" checkout --quiet "$COMMIT" || exit 1
fi
if [ "$(git -C "$OPENDBC" rev-parse HEAD)" != "$COMMIT" ]; then
  echo "OPENDBC is not at $COMMIT"
  exit 1
fi
(cd "$SIM" && "$PY" -c 'import common; common.prepare()') || exit 1
export NO_BUILD=1

# name, then the command
job() {
  local name="$1"
  shift
  "$@" >"$LOGS/$name.log" 2>&1
  echo $? >"$LOGS/$name.status"
}
e2e() { "$PY" "$SIM/test_e2e.py" --no-build --repeats "$REPEATS" --loss-seconds "$LOSS_SECONDS" "$@"; }
export -f job e2e
export SIM LOGS

xargs -P 2 -I{} bash -c '{}' <<'JOBS'
job 1-node "$SIM/../node/tests/run_tests.sh" "$BUILD/unit"
job 2-chain "$PY" "$SIM/full_chain.py"
job 8-node-mutants "$PY" "$SIM/../node/tests/mutate.py"
job 3-e2e e2e normal kill freeze freeze_short hang stall reboot second_phone
job 4-e2e e2e kill_ignition_off kill_link_release link_cut bridge_restart wrong_key replay_live replay_after_reboot
job 5-e2e e2e withheld_hello estop brake cruise_off firmware_hang relay_stuck rough_network
job 6-loss e2e loss
job 7-e2e e2e no_can_tx camera_side_dead car_side_dead forward_fails cannot_intercept relay_stuck_at_entry
JOBS

failed=()
for name in 1-node 2-chain 3-e2e 4-e2e 5-e2e 6-loss 7-e2e 8-node-mutants; do
  echo "== $name"
  grep -v '^CANParser: ' "$LOGS/$name.log"   # opendbc's parser notes messages not yet received at start
  [ "$(cat "$LOGS/$name.status" 2>/dev/null)" = 0 ] || failed+=("$name")
done
if [ "${#failed[@]}" -ne 0 ]; then
  echo "FAILED: ${failed[*]}"
  exit 1
fi
echo "all node and simulator checks passed"
