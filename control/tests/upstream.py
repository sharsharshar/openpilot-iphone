"""openpilot v1.0's own code as the reference: CarState and CarController from opendbc, events and state
machine from selfdrived.py, lateral control from controlsd.py. Only the process plumbing around them
(messaging, params, hardware) is replaced by small stand-ins.

Needs OPENDBC_DIR and OPENPILOT_DIR: exports of the pinned versions (run_tests.sh makes them).
"""
import os
import sys
import types
from types import SimpleNamespace as NS

sys.path[:0] = [os.environ["OPENDBC_DIR"], os.environ["OPENPILOT_DIR"]]
# opendbc imports every brand; only Toyota's message signing needs Crypto, and it does not load under ASan
for name in ["Crypto", "Crypto.Hash", "Crypto.Cipher"]:
  sys.modules[name] = types.ModuleType(name)
sys.modules["Crypto.Hash"].CMAC = sys.modules["Crypto.Cipher"].AES = None

from opendbc.car import structs  # noqa: E402
from opendbc.car.can_definitions import CanData  # noqa: E402
from opendbc.car.volkswagen.interface import CarInterface  # noqa: E402
from opendbc.car.volkswagen.values import CAR  # noqa: E402

car = structs.car
PARAMS = {}


def stub(name, **attrs):
  m = types.ModuleType(name)
  m.__dict__.update(attrs)
  sys.modules[name] = m
  return m


class Params:
  def get(self, key, block=False, return_default=False):
    return PARAMS.get(key)

  def get_bool(self, key):
    return bool(PARAMS.get(key))

  def put_bool(self, *a, **k): pass
  def put(self, *a, **k): pass
  def remove(self, *a, **k): pass


from opendbc.car.carlog import carlog  # noqa: E402
carlog.setLevel(100)                              # the sim makes the parser complain on purpose


class Log:
  def __getattr__(self, name):
    return lambda *a, **k: None


class Ratekeeper:
  lagging = False

  def __init__(self, *a, **k): pass


from openpilot.cereal import log  # noqa: E402


def new_message(name, *a, **k):
  dat = log.Event.new_message()
  dat.init(name)
  return dat


class PubMaster:
  def __init__(self, *a):
    self.sent = {}

  def send(self, name, msg):
    self.sent[name] = msg


def log_from_bytes(data, schema=None):
  with (schema or log.Event).from_bytes(data) as msg:
    return msg.as_builder().as_reader()


messaging = stub("openpilot.cereal.messaging", new_message=new_message, PubMaster=PubMaster, log_from_bytes=log_from_bytes,
                 SubMaster=lambda *a, **k: FakeSM(), sub_sock=lambda *a, **k: None, recv_one=lambda s: None)
import openpilot.cereal  # noqa: E402
openpilot.cereal.messaging = messaging
stub("openpilot.cereal.visionipc", VisionStreamType=NS())
stub("msgq")
stub("msgq.visionipc", VisionIpcClient=None)
stub("openpilot.common.params", Params=Params)
stub("openpilot.common.realtime", DT_CTRL=0.01, DT_MDL=0.05, Priority=NS(CTRL_HIGH=53), Ratekeeper=Ratekeeper,
     config_realtime_process=lambda *a: None)
stub("openpilot.common.swaglog", cloudlog=Log())
stub("openpilot.common.git", get_short_branch=lambda: "test")
stub("openpilot.common.gps", get_gps_location_service=lambda p: "gpsLocation")
stub("openpilot.common.version", get_build_metadata=lambda: NS(openpilot=NS(comma_remote=False), tested_channel=False))
stub("openpilot.common.hardware", HARDWARE=NS(get_device_type=lambda: "pc"), PC=True)
stub("openpilot.selfdrive.locationd.calibrationd", MIN_SPEED_FILTER=6.7)


class Pose:
  @staticmethod
  def from_device_motion(m):
    return m


class PoseCalibrator:
  def feed_extrinsics_calibration(self, *a): pass

  def build_calibrated_pose(self, p):
    return p


stub("openpilot.selfdrive.locationd.helpers", Pose=Pose, PoseCalibrator=PoseCalibrator)
stub("openpilot.selfdrive.modeld")
stub("openpilot.selfdrive.modeld.modeld", LAT_SMOOTH_SECONDS=0.0)    # value in modeld.py at v1.0


class LongControl:
  long_control_state = "off"
  pid = NS(p=0.0, i=0.0, f=0.0)

  def __init__(self, CP): pass
  def reset(self): pass
  def update(self, *a): return 0.0


stub("openpilot.selfdrive.controls.lib.longcontrol", LongControl=LongControl)


class AlertManager:
  def add_many(self, *a): pass


stub("openpilot.selfdrive.selfdrived.alertmanager", AlertManager=AlertManager, set_offroad_alert=lambda *a, **k: None)

from openpilot.selfdrive.controls import controlsd  # noqa: E402
from openpilot.selfdrive.selfdrived import selfdrived  # noqa: E402

GEARS = car.CarState.GearShifter


class FakeSM(dict):
  def __init__(self):
    super().__init__()
    self.seen, self.updated, self.valid, self.recv_frame, self.alive, self.logMonoTime = ({} for _ in range(6))
    self.frame = 0
    self.ok = True
    self.freq_ok = {}

  def all_checks(self, names=None):
    return self.ok

  def all_alive(self, names=None):
    return True

  def all_freq_ok(self, names=None):
    return True


def car_params(cfg):
  fp = {0: {}, 1: {}, 2: {}, 3: {}}
  if cfg["transmission"] == 0: fp[0][0xAD] = 8
  if cfg["has_bsm"]: fp[0][0x30F] = 8
  if cfg["gateway_harness"]: fp[1][0x40] = 8
  if cfg["stock_hca_present"]: fp[2][0x126] = 8
  return CarInterface.get_params(CAR.VOLKSWAGEN_JETTA_MK7, fp, [], False, False, False)


class Upstream:
  def __init__(self, cfg, upstream_timing=False):
    CP = car_params(cfg)
    self.CP, self.upstream_timing = CP, upstream_timing
    PARAMS.clear()
    PARAMS.update(CarParams=CP.to_bytes(), IsLdwEnabled=True, OpenpilotEnabledToggle=True, LongitudinalPersonality=1)
    self.CI = CarInterface(CP)
    self.ctl = controlsd.Controls()
    self.sd = selfdrived.SelfdriveD(CP=CP.as_reader() if hasattr(CP, "as_reader") else CP)
    self.sd.initialized, self.sd.startup_event, self.sd.startup_cruise_checked = True, None, True
    self.CS = None
    cs0 = new_message("controlsState").controlsState
    cs0.lateralControlState.init("pidState")
    self.controls_state = cs0
    self.car_control = car.CarControl.new_message()
    self.pending = car.CarControl.new_message()
    self.actuators_out = structs.CarControl.Actuators()
    self.frame = 0

  def update_state(self, t_ns, frames):
    self.CS = self.CI.update([(t_ns, [CanData(a, bytes(d), b) for a, d, b in frames])])
    return self.CS

  def apply(self, CC, t_ns):
    actuators, sends = self.CI.apply(CC.as_reader(), t_ns)
    return actuators, [(s[0], bytes(s[1]), s[2]) for s in sends]

  def _selfdrived(self, inp, CS):
    sd, sm = self.sd, self.sd.sm
    sm.frame = self.frame
    sm.ok = inp.model_ok
    sm.seen = {"deviceMotion": True, "vehicleParameters": True, "modelV2": True, "managerState": False}
    sm.updated = {k: False for k in ["extrinsicsCalibration", "deviceMotion", "userBookmark", "driverMonitoringState"]}
    sm.updated["deviceMotion"] = inp.imu_ok
    sm.valid = {"driverAssistance": True}
    sm.recv_frame = {k: 0 for k in ["lateralManeuverPlan", "alertDebug", "managerState"]}
    sm.recv_frame.update(gpsLocation=max(1, self.frame), accelerometer=self.frame, gyroscope=self.frame)
    status = log.ExtrinsicsCalibration.Status
    level = log.DriverMonitoringState.AlertLevel.two if inp.take_over_requested else log.DriverMonitoringState.AlertLevel.none
    sm["controlsState"] = self.controls_state
    sm["modelV2"] = NS(meta=NS(laneChangeState=log.LaneChangeState.off, hardBrakePredicted=False), frameDropPerc=0,
                       action=NS(desiredCurvature=inp.desired_curvature))
    sm["deviceState"] = NS(thermalStatus=log.DeviceState.ThermalStatus.ok, freeSpacePercent=50, memoryUsagePercent=10,
                           chestnutPresent=False, fanSpeedPercentDesired=0)
    sm["peripheralState"] = NS(pandaType=log.PandaState.PandaType.unknown, fanSpeedRpm=1000)
    sm["driverMonitoringState"] = NS(lockout=not inp.driver_monitoring_ok, alwaysOnLockout=False, alertLevel=level,
                                     visionPolicyState=NS(alwaysOnSleep=NS(warning=False), uncertainOffroadAlertPercent=0),
                                     activePolicy=log.DriverMonitoringState.MonitoringPolicy.vision, noResponseForceDecel=False)
    sm["extrinsicsCalibration"] = NS(calStatus=status.calibrated if inp.calibration_ok else status.uncalibrated)
    sm["deviceMotion"] = NS(posenetOK=inp.localizer_ok, inputsOK=True, angular_velocity=NS(yaw=inp.imu_yaw_rate),
                            acceleration=NS(x=inp.imu_accel_x))
    sm["vehicleParameters"] = NS(valid=inp.vehicle_params_ok, roll=inp.roll)
    sm["pandaStates"] = [NS(safetyModel=self.CP.safetyConfigs[0].safetyModel, safetyParam=0, alternativeExperience=0,
                            safetyRxChecksInvalid=inp.gate_rx_invalid, controlsAllowed=inp.gate_controls_allowed,
                            faults=[log.PandaState.FaultType.relayMalfunction] if inp.relay_malfunction else [])]
    sm["driverAssistance"] = NS(leftLaneDeparture=inp.left_lane_depart, rightLaneDeparture=inp.right_lane_depart)
    sm["carControl"] = self.car_control
    sm["managerState"] = NS(processes=[])
    sm["radarState"] = None
    sm["longitudinalPlan"] = NS(fcw=False)

    # selfdrived.data_sample
    if not sd.enabled:
      sd.mismatch_counter = 0
    if sd.enabled and not inp.gate_controls_allowed:
      sd.mismatch_counter += 1
    sd.disengage_on_accelerator = inp.disengage_on_accelerator
    sd.update_events(CS)
    sd.enabled, sd.active = sd.state_machine.update(sd.events)
    sd.CS_prev = CS
    names = {v: k for k, v in selfdrived.EventName.schema.enumerants.items()}
    return {names[e] for e in sd.events.names}

  def _controlsd(self, inp, CS, steer_required, co):
    sm = self.ctl.sm
    sm.seen, sm.updated, sm.recv_frame = {}, {}, {}
    sm.valid = {"lateralManeuverPlan": False, "driverAssistance": True}
    sm.logMonoTime = {"longitudinalPlan": 0, "modelV2": 0}
    visual = car.CarControl.HUDControl.VisualAlert
    sm["carState"] = CS
    sm["vehicleParameters"] = NS(stiffnessFactor=inp.stiffness_factor, steerRatio=inp.steer_ratio,
                                 angleOffsetDeg=inp.angle_offset_deg, roll=inp.roll)
    sm["selfdriveState"] = NS(enabled=self.sd.enabled, active=self.sd.active, state=self.sd.state_machine.state,
                              personality=NS(raw=1), alertHudVisual=visual.steerRequired if steer_required else visual.none)
    sm["modelV2"] = NS(meta=NS(laneChangeState=log.LaneChangeState.off), action=NS(desiredCurvature=inp.desired_curvature))
    sm["longitudinalPlan"] = NS(aTarget=0.0, shouldStop=inp.model_should_stop or not inp.allow_auto_resume, hasLead=False)
    sm["lateralDelay"] = NS(lateralDelay=self.CP.steerActuatorDelay)
    sm["onroadEvents"] = []
    sm["carOutput"] = NS(actuatorsOutput=co)
    sm["driverMonitoringState"] = NS(noResponseForceDecel=False)
    sm["driverAssistance"] = NS(leftLaneDeparture=inp.left_lane_depart, rightLaneDeparture=inp.right_lane_depart)
    CC, lac_log = self.ctl.state_control()
    self.ctl.publish(CC, lac_log)
    self.controls_state = self.ctl.pm.sent["controlsState"].controlsState
    return CC

  def step(self, t_ns, frames, inp, steer_required):
    """steer_required: the alert manager is not reproduced, so the HUD alert comes from the code under test."""
    CS = self.update_state(t_ns, frames)
    published = self.actuators_out
    sends = []
    if self.upstream_timing:
      self.actuators_out, sends = self.apply(self.pending, t_ns)
    events = self._selfdrived(inp, CS)
    CC = self._controlsd(inp, CS, steer_required, published)
    self.car_control = CC
    if self.upstream_timing:
      self.pending = CC
    else:
      self.actuators_out, sends = self.apply(CC, t_ns)
    self.frame += 1
    return CS, events, CC, sends
