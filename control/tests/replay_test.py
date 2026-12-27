"""Replay recorded Jetta MK7 CAN from commaai/commaCarSegments (MIT licence, on Hugging Face) through the C
code and openpilot, and compare everything. The model is not in these recordings, so its inputs are made up,
the same for both. Recordings are cached in the build directory and are not to be committed.

Only the model year letter of the VIN is read and printed.
"""
import argparse
import collections
import ctypes as C
import json
import os
import urllib.request

import cbind
import upstream as up  # noqa: I001  (sets the path for opendbc and openpilot)
import sim
import diff_test as d

import zstandard
from openpilot.cereal import log

BASE = "https://huggingface.co/datasets/commaai/commaCarSegments/resolve/main/"
YEARS = dict(zip("JKLMNPRSTV", range(2018, 2028), strict=True))


def fetch(cache, rel):
  path = os.path.join(cache, rel.replace("/", "_"))
  if not os.path.exists(path):
    with urllib.request.urlopen(BASE + rel, timeout=60) as r, open(path + ".tmp", "wb") as f:
      f.write(r.read())
    os.rename(path + ".tmp", path)
  return path


def read(path):
  batches, info = [], None
  with open(path, "rb") as f:
    dat = zstandard.ZstdDecompressor().stream_reader(f).read()
  for e in log.Event.read_multiple_bytes(dat):
    w = e.which()
    if w == "can":
      batches.append((e.logMonoTime, [(m.address, bytes(m.dat), m.src) for m in e.can if m.src < 3]))
    elif w == "carParams" and info is None:
      cp = e.carParams
      info = (YEARS.get(cp.carVin[9:10], "unknown"), str(cp.networkLocation))
  return batches, info or ("unknown", "unknown")


def config(batches):
  """The same detection CarInterface does from its fingerprint."""
  seen = collections.defaultdict(set)
  for _, frames in batches[:500]:
    for a, _, b in frames:
      seen[b].add(a)
  auto = 0xAD in seen[0]
  return dict(gateway_harness=any(a in seen[1] for a in (0x40, 0x86, 0xB2, 0xFD)), stock_hca_present=0x126 in seen[2],
              has_bsm=0x30F in seen[0], transmission=0 if auto else 1)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--per-device", type=int, default=1)  # about a minute; 2 takes about two
  args = ap.parse_args()
  cache = os.path.join(os.path.dirname(os.environ["OPCTL_LIB"]), "segments")
  os.makedirs(cache, exist_ok=True)
  with open(fetch(cache, "database.json")) as f:
    db = json.load(f)
  names = db.get("platforms", db)["VOLKSWAGEN_JETTA_MK7"]
  by_device = collections.defaultdict(list)
  for n in names:
    by_device[n.split("/")[0]].append("segments/" + "/".join(n.split("/")[:3]) + "/rlog.zst")
  print(f"dataset lists {len(names)} VOLKSWAGEN_JETTA_MK7 segments from {len(by_device)} devices")

  lib = d.lib
  st = d.Stats()
  counts = collections.Counter()
  years, crc_bad, addrs_checked = collections.Counter(), collections.Counter(), collections.Counter()
  checked = {0x9F, 0x86, 0x106, 0xFD, 0x120, 0x121, 0x12B, 0x30C, 0x122, 0x117, 0x30F, 0x126}
  lib.vw_mqb_crc.restype = C.c_uint8
  lib.vw_mqb_crc.argtypes = [C.c_uint32, C.c_char_p]
  for di, dev in enumerate(sorted(by_device)):
    segs = by_device[dev]
    picked = [segs[i * len(segs) // args.per_device] for i in range(min(args.per_device, len(segs)))]
    device_years = set()
    for si, rel in enumerate(picked):
      batches, (year, location) = read(fetch(cache, rel))
      if not batches:
        continue
      device_years.add((year, location))
      cfg = config(batches)
      me, ref = cbind.Ctl(lib, cfg), up.Upstream(cfg)
      model = sim.Model(di * 10 + si)
      inp = cbind.Inputs()
      lib.t_inputs_default(C.byref(inp))
      fake = type("Car", (), {"v_target": 1.0, "s": {"v": 0.0, "angle": 0.0}})()
      allowed = False
      t0 = batches[0][0] - 10_000_000
      for k, (t, frames) in enumerate([(t0, [])] + batches):
        for a, dat, b in frames:
          if a in checked and len(dat) == 8 and b in (0, 2):
            addrs_checked[a] += 1
            crc_bad[a] += lib.vw_mqb_crc(a, dat) != dat[0]
        model.step(inp, fake, allowed)
        inp.imu_ok = False
        me.rx(frames, t)
        cs, out, tx = me.step(t, inp)
        rcs, events, rcc, rtx = ref.step(t, frames, inp, out.cc.steer_required)
        where = f"device {di} segment {si} step {k}"
        d.compare_cs(st, cs, rcs, where)
        d.compare_frames(st, tx, rtx, where)
        mine = sorted(n for i, n in enumerate(cbind.EVENTS) if out.events >> i & 1)
        st.eq("events", mine, sorted(events - {"driverDistracted2"}), where)
        st.num("cc.torque", out.cc.torque, rcc.actuators.torque)
        st.num("cc.curvature", out.cc.curvature, rcc.actuators.curvature)
        allowed = cs.cruise_enabled
        counts.update(steps=1, can_valid=cs.can_valid, cruise_enabled=cs.cruise_enabled, lat_active=out.cc.lat_active,
                      steering_pressed=cs.steering_pressed, moving=not cs.standstill)
        counts["max_speed_kph"] = max(counts["max_speed_kph"], int(cs.v_ego * 3.6))
      me.close()
      counts["segments"] += 1
    years.update(device_years)
  print("devices by (model year from VIN, harness location in the log): " + str(dict(years)))
  print("replay: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
  print(f"checksums on recorded frames: {sum(addrs_checked.values())} checked over "
        f"{len(addrs_checked)} messages, {sum(crc_bad.values())} differ")
  bad = st.report(floats_must_match=True)
  print("RESULT: " + ("FAIL" if bad else "identical"))
  return int(bad)


if __name__ == "__main__":
  raise SystemExit(main())
