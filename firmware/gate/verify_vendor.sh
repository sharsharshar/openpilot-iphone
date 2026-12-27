#!/usr/bin/env bash
# Checks that vendor/ equals the pinned opendbc commit.
# Usage: verify_vendor.sh [path to an opendbc git clone that has the commit]
set -euo pipefail

COMMIT=38bf7e4dfdb7c31ef66bec2af7ef30f3ddf01331
V="$(cd "$(dirname "${BASH_SOURCE[0]}")/vendor" && pwd)"
CLONE="${1:-}"
fail=0

listed="$(grep -E '^[0-9a-f]{64}  ' "$V/README.md")"
present="$(cd "$V" && find . -type f ! -name README.md | sed 's|^\./||' | LC_ALL=C sort)"
expected="$(echo "$listed" | awk '{print $2}' | LC_ALL=C sort)"

if [ "$present" != "$expected" ]; then
  echo "file list in vendor/ differs from vendor/README.md"
  diff <(echo "$expected") <(echo "$present") || true
  fail=1
fi
if ! (cd "$V" && echo "$listed" | sha256sum --check --quiet); then
  fail=1
fi

if [ -n "$CLONE" ]; then
  for f in $present; do
    if ! git -C "$CLONE" show "$COMMIT:$f" | cmp -s - "$V/$f"; then
      echo "differs from $COMMIT: $f"
      fail=1
    fi
  done
  # a header upstream has that vendor/ lacks
  for f in $(git -C "$CLONE" ls-tree -r --name-only "$COMMIT" opendbc/safety | grep -E '^opendbc/safety/(modes/)?[^/]+\.h$'); do
    if [ ! -f "$V/$f" ]; then
      echo "missing: $f"
      fail=1
    fi
  done
  against="clone at $COMMIT"
else
  against="sha256 list only (no clone given)"
fi

if [ "$fail" -ne 0 ]; then
  echo "VENDOR CHECK FAILED"
  exit 1
fi
echo "vendor check ok: $(echo "$present" | wc -l) files, $against"
