#!/usr/bin/env python3
"""Compares the "ST " lines of a native self-test run with those of a run on the emulated chip.
usage: compare.py NATIVE.txt TARGET.log"""
import sys


def lines(path):
  return [s.strip() for s in open(path, errors="replace") if s.startswith("ST ") and not s.startswith("ST stack_free")]


def main():
  native, target = lines(sys.argv[1]), lines(sys.argv[2])
  steps = sum(1 for s in native if s.split()[1].isdigit())
  differ = [(i, a, b) for i, (a, b) in enumerate(zip(native, target)) if a != b]
  print(f"native lines {len(native)}, target lines {len(target)}, steps {steps}, differing {len(differ)}")
  total = [s for s in native if s.startswith("ST total")]
  print(total[0] if total else "no total line in the native run")
  for i, a, b in differ[:3]:
    print(f"line {i}: native  {a}\n          target  {b}")
  sys.exit(0 if native and native == target and total else 1)


if __name__ == "__main__":
  main()
