"""CAN traffic for five car brands, built with upstream's own test helpers (packer, counters, checksums)."""
import common as c  # noqa: F401  (puts OPENDBC on sys.path)

from opendbc.safety.tests import test_honda, test_hyundai_canfd, test_tesla, test_toyota, test_volkswagen_mqb
from opendbc.safety.tests.common import CANPackerSafety


class Car:
  name: str
  cls: type
  mode: int
  cmd_range = 200       # steering command sweep, in the units the message helper takes

  def __init__(self):
    self.m = self.cls.__new__(self.cls)      # message helpers only: no setUp, no library calls
    self.m.packer = CANPackerSafety(self.cls.DBC)

  @property
  def param(self) -> int:
    p = self.cls.SAFETY_PARAM
    return int(p.fget(self.m) if isinstance(p, property) else p)

  # state is a dict: speed, brake, gas, cruise, torque_meas, torque_driver, angle
  def background(self, s: dict) -> list:
    """Every message the mode's RX checks want."""
    raise NotImplementedError

  def command(self, value: float, req: int):
    return self.m._torque_cmd_msg(int(value), req)

  def engage(self) -> list:
    """What the driver does right before the car reports cruise engaged."""
    return []

  def extra(self, rng, s: dict) -> list:
    """Other traffic: buttons and frames from the camera side."""
    return []


class Toyota(Car):
  name, cls, mode = "toyota", test_toyota.TestToyotaSafetyTorque, c.TOYOTA

  def background(self, s):
    m = self.m
    return [m._speed_msg(s["speed"]), m._user_brake_msg(s["brake"]),
            m.packer.make_can_msg_safety("PCM_CRUISE", 0, {"CRUISE_ACTIVE": s["cruise"], "GAS_RELEASED": not s["gas"]}),
            m._torque_meas_msg(s["torque_meas"], s["torque_driver"])]


class HondaNidec(Car):
  name, cls, mode, cmd_range = "honda_nidec", test_honda.TestHondaNidecPcmSafety, c.HONDA_NIDEC, 4000

  def background(self, s):
    m = self.m
    pt = m._powertrain_data_msg(cruise_on=s["cruise"], brake_pressed=s["brake"], gas_pressed=s["gas"])
    return [m._speed_msg(s["speed"]), pt, m._acc_state_msg(True), m._button_msg(0), m._rx_brake_msg(0)]

  def command(self, value, req):
    return self.m._send_steer_msg(int(value) if req else 0)

  def extra(self, rng, s):
    return [self.m._send_brake_msg(rng.randrange(0, 300)), self.m._button_msg(rng.choice([0, 0, 2, 3, 4]))]


class HyundaiCanfd(Car):
  name, cls, mode, cmd_range = "hyundai_canfd", test_hyundai_canfd.TestHyundaiCanfdLKASteeringEV, c.HYUNDAI_CANFD, 320

  def background(self, s):
    m = self.m
    return [m._speed_msg(s["speed"]), m._user_brake_msg(s["brake"]), m._user_gas_msg(s["gas"]), m._pcm_status_msg(s["cruise"]),
            m._torque_driver_msg(s["torque_driver"]), m._button_msg(0, bus=m.PT_BUS)]

  def engage(self):
    return [self.m._button_msg(2, bus=self.m.PT_BUS)]  # SET: stock longitudinal only engages after a button

  def extra(self, rng, s):
    return [self.m._button_msg(rng.choice([0, 0, 1, 2, 4]), bus=self.m.PT_BUS)]


class Tesla(Car):
  name, cls, mode, cmd_range = "tesla", test_tesla.TestTeslaStockSafety, c.TESLA, 40

  def __init__(self):
    super().__init__()
    from opendbc.can import CANDefine
    define = CANDefine(test_tesla.TESLA_DBC)
    self.m.autopark_states = {d: v for v, d in define.dv["DI_state"]["DI_autoparkState"].items()}
    self.m.acc_states = {d: v for v, d in define.dv["DAS_control"]["DAS_accState"].items()}
    self.m.define = define

  def background(self, s):
    m = self.m
    # upstream has two helpers for ESP_B (second speed, standstill); a car sends one frame with both
    esp_b = m.packer.make_can_msg_safety("ESP_B", 0, {"ESP_vehicleSpeed": s["speed"] * 3.6, "ESP_wheelSpeedsQF": 1,
                                                      "ESP_vehicleStandstillSts": int(s["speed"] <= 0.1)})
    return [m._speed_msg(s["speed"]), esp_b, m._angle_meas_msg(s["angle"]),
            m._user_brake_msg(s["brake"]), m._user_gas_msg(s["gas"]), m._pcm_status_msg(s["cruise"], s.get("autopark", 0)),
            m.packer.make_can_msg_safety("UI_warning", 0, {}), m._long_control_msg(0, bus=2),
            m._angle_cmd_msg(0, False, increment_timer=False, bus=2)]

  def command(self, value, req):
    return self.m._angle_cmd_msg(value, req, increment_timer=False)


class VolkswagenMqb(Car):
  name, cls, mode, cmd_range = "vw_mqb", test_volkswagen_mqb.TestVolkswagenMqbStockSafety, c.VW_MQB, 350

  @property
  def param(self):
    return 0

  def background(self, s):
    m = self.m
    return [m._speed_msg(s["speed"]), m._motor_14_msg(s["brake"]), m._esp_05_msg(s["brake"]), m._user_gas_msg(30 if s["gas"] else 0),
            m._tsk_status_msg(s["cruise"]), m._torque_driver_msg(s["torque_driver"]),
            m._gra_acc_01_msg(bus=0)]

  def extra(self, rng, s):
    return [self.m._gra_acc_01_msg(cancel=rng.random() < 0.2, resume=rng.random() < 0.2)]


CARS = [Toyota, HondaNidec, HyundaiCanfd, Tesla, VolkswagenMqb]


def new_state() -> dict:
  return {"speed": 10.0, "brake": False, "gas": False, "cruise": False, "torque_meas": 0, "torque_driver": 0, "angle": 0.0}


def drive(g, car: Car, s: dict, cycles: int, cruise: bool, heartbeat: bool | None = True):
  """Play the car for cycles of 100 ms with the phone's heartbeat every 10 ms."""
  if cruise and not s["cruise"]:
    for msg in car.engage():
      g.rx(msg)
  s["cruise"] = cruise
  for _ in range(cycles):
    for msg in car.background(s):
      g.rx(msg)
    g.run(100_000, heartbeat=heartbeat)


def engaged(g, car: Car, s: dict):
  """Ignition on, car mode, driving, cruise engaged."""
  g.lib.gate_set_ignition_line(True)
  g.tick()
  assert g.set_mode(car.mode, car.param) == 0
  drive(g, car, s, 20, False, heartbeat=False)
  drive(g, car, s, 3, True)
