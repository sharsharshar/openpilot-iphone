"""Compares the event tables in op_control.c with openpilot's EVENTS dict, bit by bit. Exact and exhaustive, so a
missing disengage rule is found even when no scenario happens to need it."""
import os
import re
import sys

import cbind
import upstream as up  # noqa: F401  (sets the import paths and stand-ins)
from openpilot.selfdrive.selfdrived.events import ET, EVENTS, EventName

SRC = os.environ.get("OPCTL_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "op_control.c"))
text = open(SRC).read().replace("\\\n", " ")
TABLES = {"ET_ENABLE": ET.ENABLE, "ET_PRE_ENABLE": ET.PRE_ENABLE, "ET_USER_DISABLE": ET.USER_DISABLE,
          "ET_SOFT_DISABLE": ET.SOFT_DISABLE, "ET_IMMEDIATE_DISABLE": ET.IMMEDIATE_DISABLE, "ET_NO_ENTRY": ET.NO_ENTRY}
bad = checked = 0
for macro, et in [*TABLES.items(), ("ET_OVERRIDE", None)]:
  body = re.search(rf"#define {macro} (.*)", text).group(1)
  mine = set(re.findall(r"OP_EV_(\w+)", body))
  kinds = {et} if et else {ET.OVERRIDE_LATERAL, ET.OVERRIDE_LONGITUDINAL}
  theirs = {n for n in cbind.EVENTS if kinds & set(EVENTS.get(getattr(EventName, n), {}))}
  checked += len(cbind.EVENTS)
  for n in sorted(mine ^ theirs):
    bad += 1
    print(f"  {macro}: {n} is only in {'the C code' if n in mine else 'openpilot'}")
print(f"event tables: {checked} entries compared, {bad} differences")
sys.exit(bool(bad))
