#!/usr/bin/env python3
"""Upstream's safety test suite against a library built from OUR vendored headers.

Upstream's tree is copied, its safety headers are deleted and vendor/ is put in their place. Configurations:
  upstream  upstream's own compiler flags (-O0, ALLOW_DEBUG, UBSan, single-precision constants)
  esp32     the same with what the ESP32 build changes: -Os, unsigned char, fused multiply-add
Upstream's test classes need ALLOW_DEBUG. The release build (what the ESP32 runs) is compiled by test_release_build and test_globals,
and its decisions are covered by test_differential.py.
"""
import collections
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys

import common as c

KEYS = ("ran", "passed", "failed", "errors", "skipped tests", "skipped classes")
OPT_UPSTREAM = "'-g', '-O0', '-fno-omit-frame-pointer'"


def prepare(config: str):
  tree = c.BUILD / f"upstream_{config}"
  shutil.rmtree(tree, ignore_errors=True)
  shutil.copytree(c.OPENDBC, tree, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.so", "*.os"))
  safety = tree / "opendbc/safety"
  for header in [*safety.glob("*.h"), *safety.glob("modes/*.h")]:
    header.unlink()
  vendor = c.GATE / "vendor/opendbc/safety"
  for header in [*vendor.glob("*.h"), *vendor.glob("modes/*.h")]:
    shutil.copy(header, safety / header.relative_to(vendor))
  if config == "esp32":
    extra = [f for f in c.host_flags() if f in ("-Os", "-funsigned-char", "-ffp-contract=fast", "-mfma")]
    py = safety / "tests/libsafety/libsafety_py.py"
    text = py.read_text()
    assert text.count(OPT_UPSTREAM) == 1, "upstream's flag list changed"
    py.write_text(text.replace(OPT_UPSTREAM, "'-g', '-fno-omit-frame-pointer', " + ", ".join(repr(f) for f in extra)))
    print(f"  extra flags: {' '.join(extra)}")
  return tree


# runs one module and counts each outcome: unittest's summary line mixes skipped tests with skipped classes
RUNNER = """
import collections, json, sys, unittest
class Result(unittest.TextTestResult):
  passed = 0
  def addSuccess(self, test):
    super().addSuccess(test)
    Result.passed += 1
r = unittest.TextTestRunner(resultclass=Result).run(unittest.defaultTestLoader.loadTestsFromName(sys.argv[1]))
classes = sum(str(t).startswith("setUpClass") for t, _ in r.skipped)
print("COUNTS " + json.dumps({"ran": r.testsRun, "passed": Result.passed, "failed": len(r.failures), "errors": len(r.errors),
                              "skipped tests": len(r.skipped) - classes, "skipped classes": classes, "ok": r.wasSuccessful()}))
"""


def run_module(tree, module: str):
  p = subprocess.run([sys.executable, "-B", "-c", RUNNER, f"opendbc.safety.tests.{module}"], cwd=tree, capture_output=True, text=True,
                     env={"PYTHONPATH": str(tree), "PATH": "/usr/bin:/bin"})
  line = re.search(r"^COUNTS (.*)$", p.stdout, re.MULTILINE)
  counts = json.loads(line.group(1)) if line else {"ok": False}
  return module, counts, p.stderr


def main():
  config = sys.argv[1]
  tree = prepare(config)
  modules = sorted(p.stem for p in (tree / "opendbc/safety/tests").glob("test_*.py"))
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
    results = list(pool.map(lambda m: run_module(tree, m), modules))
  total = collections.Counter()
  bad = []
  for module, counts, log in results:
    total.update({k: v for k, v in counts.items() if k != "ok"})
    if not counts["ok"]:
      bad.append(module)
      print(f"  {module} FAILED: {counts}\n{log[-3000:]}")
  print(f"upstream suite [{config}]: {len(modules)} modules, " + ", ".join(f"{k} {total[k]}" for k in KEYS))
  return 1 if bad else 0


if __name__ == "__main__":
  sys.exit(main())
