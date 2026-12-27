#!/usr/bin/env bash
# All tests for control/. Each part runs in about a minute or less.
#
#   control/tests/run_tests.sh [part...]      parts: compile diff safety sanitize replay   (default: all but replay)
#
# Environment (all optional):
#   OPENDBC_SRC, OPENPILOT_SRC   existing git clones to take the pinned versions from (else cloned from GitHub)
#   CONTROL_BUILD                build directory (default control/tests/.build)
#   PYTHON                       a python with numpy pycapnp cffi zstandard (else a venv is made)
#   XTENSA_ENV                   ESP-IDF export script, to compile for the ESP32 (else that part is skipped)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CTL=$(dirname "$HERE")
BUILD=${CONTROL_BUILD:-$HERE/.build}
OPENDBC_PIN=66b4002800e30b0ca28f91f73e7dd872da147c76   # opendbc_repo at openpilot v1.0
OPENPILOT_TAG=v1.0
PARTS=${*:-compile diff safety sanitize}
mkdir -p "$BUILD"
WARN="-std=c11 -Wall -Wextra -Werror"
INC="-I$CTL/include -I$CTL/cars"
SRC="$CTL/src/op_lateral.c $CTL/src/op_control.c $CTL/cars/vw_mqb.c"

prepare() {
  if [ -z "${PYTHON:-}" ]; then
    [ -x "$BUILD/venv/bin/python" ] || { python3 -m venv "$BUILD/venv" && "$BUILD/venv/bin/pip" -q install numpy pycapnp cffi zstandard; }
    PYTHON=$BUILD/venv/bin/python
  fi
  if [ ! -f "$BUILD/opendbc/.ok" ]; then
    local src=${OPENDBC_SRC:-$BUILD/opendbc.git}
    [ -d "$src" ] || git clone -q --filter=blob:none https://github.com/commaai/opendbc "$src"
    git -C "$src" cat-file -e "$OPENDBC_PIN" 2>/dev/null || git -C "$src" fetch -q --depth 1 origin "$OPENDBC_PIN"
    mkdir -p "$BUILD/opendbc" && git -C "$src" archive "$OPENDBC_PIN" | tar x -C "$BUILD/opendbc" && touch "$BUILD/opendbc/.ok"
  fi
  if [ ! -f "$BUILD/openpilot/.ok" ]; then
    local src=${OPENPILOT_SRC:-$BUILD/openpilot.git}
    [ -d "$src" ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 --branch $OPENPILOT_TAG https://github.com/commaai/openpilot "$src"
    mkdir -p "$BUILD/openpilot" && git -C "$src" -c filter.lfs.required=false -c filter.lfs.smudge=cat -c filter.lfs.process= archive \
      "$OPENPILOT_TAG" openpilot/__init__.py openpilot/cereal openpilot/common openpilot/selfdrive/__init__.py \
      openpilot/selfdrive/controls openpilot/selfdrive/selfdrived openpilot/selfdrive/car openpilot/selfdrive/locationd \
      openpilot/selfdrive/modeld/__init__.py | tar x -C "$BUILD/openpilot" && touch "$BUILD/openpilot/.ok"
  fi
  export OPENDBC_DIR=$BUILD/opendbc OPENPILOT_DIR=$BUILD/openpilot PYTHONDONTWRITEBYTECODE=1
}

build_lib() {  # name, extra flags...
  local name=$1; shift
  gcc $WARN -O2 -g -fPIC -shared "$@" $INC $SRC "$HERE/test_api.c" -o "$BUILD/lib_$name.so" -lm
}

py() { (cd "$HERE" && "$PYTHON" -B "$@"); }

for part in $PARTS; do
  echo "=== $part"
  case $part in
    compile)   # warnings are errors on every compiler, both number types
      for cc in gcc clang; do
        for d in "" -DOP_DOUBLE; do
          for f in $SRC "$HERE/test_api.c" "$HERE/fuzz.c"; do $cc $WARN -O2 $d $INC -c "$f" -o "$BUILD/o.o"; done
        done
        echo "$cc: ok (compiled)"
      done
      if [ -n "${XTENSA_ENV:-}" ]; then
        (set +u; source "$XTENSA_ENV"
         for cc in xtensa-esp32-elf-gcc xtensa-esp32s3-elf-gcc; do
           for d in "" -DOP_DOUBLE; do
             for f in $SRC; do $cc $WARN -O2 -mlongcalls $d $INC -c "$f" -o "$BUILD/o.o"; done
           done
           echo "$cc: ok (compiled only, not run)"
         done)
      else
        echo "xtensa: SKIPPED, set XTENSA_ENV"
      fi
      ;;
    diff)
      prepare
      build_lib double -DOP_DOUBLE; build_lib float
      py event_table_test.py
      echo "--- double build: must be identical to openpilot"
      OPCTL_LIB=$BUILD/lib_double.so py diff_test.py lateral --steps 20000
      OPCTL_LIB=$BUILD/lib_double.so py diff_test.py controller --steps 6000
      OPCTL_LIB=$BUILD/lib_double.so py diff_test.py loop --steps 3000
      echo "--- float build: differences are reported"
      OPCTL_LIB=$BUILD/lib_float.so py diff_test.py lateral --steps 20000
      OPCTL_LIB=$BUILD/lib_float.so py diff_test.py loop --steps 3000
      ;;
    safety)
      prepare
      build_lib float
      OPCTL_LIB=$BUILD/lib_float.so py safety_test.py
      ;;
    sanitize)
      for d in "" -DOP_DOUBLE; do
        for cc in gcc clang; do
          $cc $WARN -O1 -g $d -fsanitize=address,undefined -fno-sanitize-recover=all $INC $SRC "$HERE/fuzz.c" -o "$BUILD/fuzz" -lm
          echo -n "$cc ${d:-float} asan+ubsan "; "$BUILD/fuzz" 400000
        done
      done
      prepare
      build_lib san -DOP_DOUBLE -fsanitize=address,undefined -fno-sanitize-recover=all
      echo "differential test under asan+ubsan:"
      # leak checking is off: it would report the Python interpreter itself
      LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)" ASAN_OPTIONS=detect_leaks=0 \
        OPCTL_LIB=$BUILD/lib_san.so py diff_test.py loop --steps 1000
      ;;
    replay)
      prepare
      build_lib double -DOP_DOUBLE
      OPCTL_LIB=$BUILD/lib_double.so py replay_test.py
      ;;
    *) echo "unknown part $part"; exit 2 ;;
  esac
done
echo "=== done: $PARTS"
