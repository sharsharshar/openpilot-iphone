#!/bin/sh
# Tests of the portable part of the direct ANE runner. Linux or macOS:
#   sh experiments/ane_direct/tests/run_tests.sh
# CC picks the compiler (default clang if there is one). PY, when it has numpy and torch, also runs check_programs.py
# (a few minutes).
set -e
cd "$(dirname "$0")/.."
ROOT=../..
B=$(mktemp -d)
trap 'rm -rf "$B"' EXIT
CC=${CC:-$(command -v clang || command -v gcc)}
W=$ROOT/coreml/driving_supercombo.mlpackage/Data/com.apple.CoreML/weights/weight.bin

"$CC" -std=c99 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc \
    src/anecore.c tests/test_anecore.c -o "$B/test_anecore" -lm
"$B/test_anecore" $ROOT/ios/ANEPrograms $W

"$CC" -std=c99 -O2 -Wall -Wextra -Werror -Isrc src/anecore.c tests/anetool.c -o "$B/anetool" -lm
if "${PY:-python3}" -c "import numpy, torch" 2>/dev/null; then
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} "${PY:-python3}" -B tests/check_programs.py "$B/anetool"
else
    echo "check_programs.py skipped: ${PY:-python3} has no numpy and torch"
fi
