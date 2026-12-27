"""A made up VW MQB car: CAN frames with valid checksums and counters, built with opendbc's CANPacker.

Signals move as random walks plus events. `faults=False` gives ordinary driving (engage, override, brake,
cancel, stop and go); `faults=True` adds everything that can go wrong.
"""
import math
import random

from opendbc.can import CANPacker

PERIOD = {"LH_EPS_03": 1, "LWI_01": 1, "ESP_19": 1, "ESP_05": 2, "TSK_06": 2, "Motor_20": 2, "Motor_14": 10,
          "GRA_ACC_01": 3, "Gateway_72": 10, "Gateway_73": 5, "Airbag_02": 20, "Kombi_01": 10, "Blinkmodi_02": 100,
          "ESP_21": 2, "ACC_02": 6, "ACC_06": 2, "ACC_10": 2, "SWA_01": 5, "HCA_01": 2, "LDW_02": 10}


class Car:
  def __init__(self, seed, cfg, faults=False):
    self.r = random.Random(seed)
    self.cfg, self.faults = cfg, faults
    self.packer = CANPacker("vw_mqb")
    self.k = 0
    self.s = dict(v=0.0, angle=0.0, torque=0.0, tsk=2, brake=0, gas=0, cancel=0, door=0, belt=3, gear=8, reverse=0,
                  hca=3, esp_off=0, esp_on=0, hold=0, epb=0, limiter=0, gap=3, setspeed=80.0, aeb=0, fcw=0, blink_l=0,
                  blink_r=0, ea=0, set=0, resume=0)
    self.pulse = {}
    self.silent = set()
    self.all_quiet_until = 0
    self.corrupt = 0.0
    self.angle_des = self.v_target = 0.0

  def _set(self, key, val, frames, base):
    self.s[key] = val
    self.pulse[key] = [self.k + frames, base]

  def evolve(self):
    r, s, k = self.r, self.s, self.k
    for key, (end, base) in list(self.pulse.items()):
      if k >= end:
        s[key] = base
        del self.pulse[key]
    # speed: drives off, cruises, sometimes stops
    if k % 700 == 0:
      self.v_target = r.choice([0.0, 0.0, 3.0, 8.0, 15.0, 25.0, 33.0])
    s["v"] = max(0.0, s["v"] + max(-0.04, min(0.03, self.v_target - s["v"])))
    if self.v_target == 0 and s["v"] < 0.05:
      s["v"] = 0.0
      s["hold"] = 1
    else:
      s["hold"] = 0
    if k % 150 == 0:
      self.angle_des = r.choice([0.0, r.uniform(-8, 8), r.uniform(-60, 60), r.uniform(-400, 400)])
    s["angle"] += max(-2.0, min(2.0, self.angle_des - s["angle"])) + r.uniform(-0.15, 0.15)
    s["torque"] = max(-700, min(700, s["torque"] * 0.9 + r.gauss(0, 6)))
    if r.random() < 0.004:
      self._set("torque", r.choice([-1, 1]) * r.uniform(60, 450), r.randint(20, 200), 0.0)
    # cruise: the driver sets it again after anything that drops it
    # the car does not engage while the brake or the cancel button is held
    if s["tsk"] < 3 and s["brake"] == 0 and s["cancel"] == 0 and r.random() < 0.02:
      s["tsk"] = 3
      self._set("set", 1, 20, 0)
    if s["tsk"] >= 3 and r.random() < 0.0008:
      s["tsk"] = 2
    if r.random() < 0.0015:
      self._set("brake", 1, r.randint(5, 150), 0)
      s["tsk"] = 2
    if r.random() < 0.002:
      self._set("gas", 1, r.randint(5, 150), 0)
    if r.random() < 0.001:
      self._set("cancel", 1, r.randint(3, 20), 0)
      s["tsk"] = 2
    if r.random() < 0.002:
      self._set(r.choice(["blink_l", "blink_r"]), 1, r.randint(50, 300), 0)
    if r.random() < 0.002:
      s["ea"] ^= 1
    if not self.faults:
      return
    p = lambda x: r.random() < x
    if p(0.0015): self._set("brake", 1, r.randint(5, 150), 0)     # cruise stays on: only the pedal check can disengage
    if p(0.0008): self._set("door", 1, r.randint(5, 500), 0)
    if p(0.0006): self._set("belt", 0, r.randint(5, 500), 3)
    if p(0.0012): self._set("gear", r.choice([0, 1, 5, 6, 7, 9, 10, 13, 14, 15]), r.randint(5, 400), 8)
    if p(0.0008): self._set("reverse", 1, r.randint(5, 200), 0)
    if p(0.0015): self._set("hca", r.choice([0, 1, 2, 4, 5, 8]), r.randint(2, 400), 3)
    if p(0.0005): self._set("esp_off", 1, r.randint(5, 300), 0)
    if p(0.0008): self._set("esp_on", 1, r.randint(2, 100), 0)
    if p(0.0005): self._set("epb", 1, r.randint(5, 300), 0)
    if p(0.0005): self._set("tsk", r.choice([0, 1, 4, 5, 6, 7]), r.randint(5, 300), 2)
    if p(0.0004): self._set("limiter", 1, r.randint(5, 300), 0)
    if p(0.0004): self._set("gap", 0, r.randint(5, 300), 3)
    if p(0.0005): self._set("aeb", 1, r.randint(5, 100), 0)
    if p(0.0005): self._set("fcw", 1, r.randint(5, 100), 0)
    if p(0.0008): s["setspeed"] = r.choice([0.0, 30.0, 80.0, 130.0, 327.04])
    if p(0.0003):
      self.v_target = r.choice([42.0, 50.0])
      s["v"] = 43.0
    if p(0.0006):                                    # a message goes quiet
      name = r.choice(list(PERIOD))
      self.silent.add(name)
      self.pulse["_silent" + name] = [k + r.randint(5, 1500), None]
    for name in list(self.silent):
      if "_silent" + name not in self.pulse:
        self.silent.discard(name)
    if p(0.0004): self.all_quiet_until = k + r.randint(10, 150)     # the whole bus goes quiet
    if p(0.001): self.corrupt = r.choice([0.02, 0.3, 1.0])
    if p(0.01): self.corrupt = 0.0

  def values(self, name):
    s = self.s
    if name == "LH_EPS_03":
      return {"EPS_Lenkmoment": int(abs(s["torque"])), "EPS_VZ_Lenkmoment": s["torque"] < 0, "EPS_HCA_Status": s["hca"],
              "EPS_Berechneter_LW": min(613.0, abs(s["angle"])), "EPS_VZ_BLW": s["angle"] < 0, "EPS_Lenkungstyp": 1,
              "EPS_DSR_Status": 3}
    if name == "LWI_01":
      return {"LWI_Lenkradwinkel": abs(s["angle"]), "LWI_VZ_Lenkradwinkel": s["angle"] < 0,
              "LWI_Lenkradw_Geschw": self.r.randint(0, 60) * 5, "LWI_VZ_Lenkradw_Geschw": self.r.randint(0, 1)}
    if name == "ESP_19":
      kph = s["v"] * 3.6
      n = lambda: max(0.0, kph + self.r.uniform(-0.3, 0.3)) if kph > 0 else 0.0
      return {"ESP_HL_Radgeschw_02": n(), "ESP_HR_Radgeschw_02": n(), "ESP_VL_Radgeschw_02": n(), "ESP_VR_Radgeschw_02": n()}
    if name == "ESP_05": return {"ESP_Fahrer_bremst": s["brake"] and self.k % 40 < 30}
    if name == "Motor_14": return {"MO_Fahrer_bremst": s["brake"]}
    if name == "TSK_06": return {"TSK_Status": s["tsk"], "TSK_Limiter_ausgewaehlt": s["limiter"]}
    if name == "Motor_20": return {"MO_Fahrpedalrohwert_01": 20.0 if s["gas"] else 0.0}
    if name == "GRA_ACC_01":
      return {"GRA_Hauptschalter": 1, "GRA_Abbrechen": s["cancel"], "GRA_Tip_Setzen": s["set"], "GRA_Tip_Wiederaufnahme": s["resume"],
              "GRA_Typ_Hauptschalter": 1, "GRA_Codierung": 2, "GRA_Tip_Stufe_2": 1, "GRA_ButtonTypeInfo": 2}
    if name == "Gateway_72":
      d = {k: 0 for k in ["ZV_FT_offen", "ZV_BT_offen", "ZV_HFS_offen", "ZV_HBFS_offen", "ZV_HD_offen"]}
      if s["door"]:
        d[self.r.choice(list(d))] = 1
      d["BCM1_Rueckfahrlicht_Schalter"] = s["reverse"]
      return d
    if name == "Gateway_73": return {"GE_Fahrstufe": s["gear"]}
    if name == "Airbag_02": return {"AB_Gurtschloss_FA": s["belt"]}
    if name == "Kombi_01": return {"KBI_Handbremse": s["epb"], "KBI_angez_Geschw": s["v"] * 3.6}
    if name == "Blinkmodi_02": return {"Comfort_Signal_Left": s["blink_l"], "Comfort_Signal_Right": s["blink_r"]}
    if name == "ESP_21":
      return {"ESP_Tastung_passiv": s["esp_off"], "ESP_Haltebestaetigung": s["hold"], "ESP_Eingriff": s["esp_on"]}
    if name == "ACC_02": return {"ACC_Wunschgeschw_02": s["setspeed"], "ACC_Gesetzte_Zeitluecke": s["gap"]}
    if name == "ACC_06": return {"ACC_Typ": 1}
    if name == "ACC_10":
      return {"AWV2_Freigabe": s["fcw"], "ANB_Teilbremsung_Freigabe": s["aeb"] and self.k % 2,
              "ANB_Zielbremsung_Freigabe": s["aeb"] and not self.k % 2}
    if name == "SWA_01":
      return {"SWA_Infostufe_SWA_li": s["blink_r"], "SWA_Warnung_SWA_li": 0, "SWA_Infostufe_SWA_re": 0, "SWA_Warnung_SWA_re": s["blink_l"]}
    if name == "HCA_01": return {"EA_Ruckfreigabe": s["ea"] and self.k % 3 == 0, "EA_ACC_Sollstatus": 0}
    if name == "LDW_02":
      return {"LDW_SW_Warnung_links": self.r.randint(0, 1), "LDW_SW_Warnung_rechts": self.r.randint(0, 1),
              "LDW_Seite_DLCTLC": self.r.randint(0, 1), "LDW_DLC": self.r.randint(-125, 125) * 0.01,
              "LDW_TLC": self.r.randint(0, 30) * 0.1}
    raise KeyError(name)

  def frames(self):
    """All frames of one 10 ms period as (addr, bytes, bus)."""
    self.evolve()
    out = []
    gw = self.cfg["gateway_harness"]
    ext = 2 if gw else 0
    for name, period in PERIOD.items():
      if self.k % period or name in self.silent or self.k < self.all_quiet_until:
        continue
      if name == "HCA_01" and not self.cfg["stock_hca_present"]: continue
      if name == "LDW_02" and gw: continue
      if name == "SWA_01" and not self.cfg["has_bsm"]: continue
      bus = ext if name.startswith("ACC_") or name == "SWA_01" else 2 if name in ("HCA_01", "LDW_02") else 0
      addr, dat, bus = self.packer.make_can_msg(name, bus, self.values(name))
      if self.corrupt and self.r.random() < self.corrupt * 0.1:
        dat = bytearray(dat)
        dat[self.r.randrange(len(dat))] ^= 1 << self.r.randrange(8)
        dat = bytes(dat)
      if self.corrupt and self.r.random() < self.corrupt * 0.1:
        continue                                     # dropped frame: the counter skips
      out.append((addr, dat, bus))
    self.k += 1
    return out


class Model:
  """What the phone would feed in besides CAN."""
  def __init__(self, seed, faults=False):
    self.r = random.Random(seed * 7919 + 1)
    self.faults = faults
    self.k = 0
    self.curv = 0.0
    self.target = 0.0
    self.v = dict(sr=15.6, stiff=1.0, off=0.0, roll=0.0)
    self.bad = {}

  def step(self, inp, car, controls_allowed):
    r, k = self.r, self.k
    self.k += 1
    if k % 120 == 0:
      self.target = r.choice([0.0, r.uniform(-0.003, 0.003), r.uniform(-0.02, 0.02), r.uniform(-0.25, 0.25)])
    step = 0.3 if r.random() < 0.002 else 0.0006
    self.curv += max(-step, min(step, self.target - self.curv)) + r.gauss(0, 0.00005)
    if k % 2000 == 0:
      self.v = dict(sr=r.uniform(13, 18), stiff=r.uniform(0.6, 1.4), off=r.uniform(-5, 5), roll=r.uniform(-0.08, 0.08))
    inp.desired_curvature = self.curv
    inp.steer_ratio, inp.stiffness_factor = self.v["sr"], self.v["stiff"]
    inp.angle_offset_deg, inp.roll = self.v["off"], self.v["roll"] + r.gauss(0, 0.001)
    inp.model_should_stop = car.v_target == 0
    inp.allow_auto_resume = True
    good = ["vehicle_params_ok", "model_ok", "calibration_ok", "localizer_ok", "driver_monitoring_ok"]
    for name in good:
      if self.faults and r.random() < 0.0004:
        self.bad[name] = k + r.randint(2, 600)
      setattr(inp, name, self.bad.get(name, 0) <= k)
    inp.gate_controls_allowed = controls_allowed
    inp.left_lane_depart = k % 997 < 30
    inp.right_lane_depart = k % 1409 < 30
    inp.imu_ok = True
    v = car.s["v"]
    inp.imu_yaw_rate = -math.radians(car.s["angle"]) / (self.v["sr"] * 2.71) * v / (1 + 0.0015 * v * v)
    inp.imu_accel_x = 0.0
    if self.faults:
      if r.random() < 0.0005: self.bad["take_over"] = k + r.randint(5, 300)
      if r.random() < 0.0002: self.bad["relay"] = k + r.randint(5, 50)
      if r.random() < 0.0002: self.bad["rxinv"] = k + r.randint(5, 50)
      if r.random() < 0.0002: self.bad["mismatch"] = k + r.randint(150, 400)
      if r.random() < 0.0003: self.bad["crash"] = k + r.randint(150, 400)
      if r.random() < 0.0006: self.bad["gasoff"] = k + r.randint(300, 2000)
      inp.take_over_requested = self.bad.get("take_over", 0) > k
      inp.relay_malfunction = self.bad.get("relay", 0) > k
      inp.gate_rx_invalid = self.bad.get("rxinv", 0) > k
      if self.bad.get("mismatch", 0) > k:
        inp.gate_controls_allowed = False
      if self.bad.get("crash", 0) > k:
        inp.imu_yaw_rate = 1.5 if car.s["angle"] < 0 else -1.5
      inp.disengage_on_accelerator = self.bad.get("gasoff", 0) > k
    return inp
