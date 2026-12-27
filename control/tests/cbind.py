"""ctypes view of the C library built by run_tests.sh."""
import ctypes as C
import os


class Frame(C.Structure):
  _fields_ = [("addr", C.c_uint32), ("bus", C.c_uint8), ("len", C.c_uint8), ("data", C.c_uint8 * 8)]


CS_FLOATS = ["v_ego_raw", "v_ego", "a_ego", "steering_angle_deg", "steering_rate_deg", "steering_torque", "cruise_speed"]
CS_BOOLS = ["standstill", "steering_pressed", "steer_fault_temporary", "steer_fault_permanent", "gas_pressed", "brake_pressed",
            "parking_brake", "door_open", "seatbelt_unlatched", "esp_active", "esp_disabled", "stock_fcw", "stock_aeb",
            "car_faulted_non_critical", "cruise_available", "cruise_enabled", "cruise_standstill", "cruise_non_adaptive",
            "acc_faulted", "left_blinker", "right_blinker", "left_blindspot", "right_blindspot", "cancel_button_event"]


class CarState(C.Structure):
  _fields_ = [(n, C.c_float) for n in CS_FLOATS] + [(n, C.c_bool) for n in CS_BOOLS] + \
             [("gear", C.c_int), ("can_valid", C.c_bool), ("can_timeout", C.c_bool)]


class CarControl(C.Structure):
  _fields_ = [("enabled", C.c_bool), ("lat_active", C.c_bool), ("cancel", C.c_bool), ("resume", C.c_bool),
              ("torque", C.c_float), ("curvature", C.c_float), ("steering_angle_desired_deg", C.c_float),
              ("steer_required", C.c_bool), ("left_lane_visible", C.c_bool), ("right_lane_visible", C.c_bool),
              ("left_lane_depart", C.c_bool), ("right_lane_depart", C.c_bool)]


class Inputs(C.Structure):
  _fields_ = [("desired_curvature", C.c_float), ("model_should_stop", C.c_bool), ("allow_auto_resume", C.c_bool),
              ("steer_ratio", C.c_float), ("stiffness_factor", C.c_float), ("angle_offset_deg", C.c_float), ("roll", C.c_float),
              ("vehicle_params_ok", C.c_bool), ("model_ok", C.c_bool), ("calibration_ok", C.c_bool), ("localizer_ok", C.c_bool),
              ("driver_monitoring_ok", C.c_bool), ("take_over_requested", C.c_bool), ("gate_controls_allowed", C.c_bool),
              ("gate_rx_invalid", C.c_bool), ("relay_malfunction", C.c_bool), ("left_lane_depart", C.c_bool),
              ("right_lane_depart", C.c_bool), ("imu_yaw_rate", C.c_float), ("imu_accel_x", C.c_float), ("imu_ok", C.c_bool),
              ("disengage_on_accelerator", C.c_bool)]


class Out(C.Structure):
  _fields_ = [("cc", CarControl), ("state", C.c_int), ("enabled", C.c_bool), ("active", C.c_bool), ("curvature_limited", C.c_bool),
              ("saturated", C.c_bool), ("events", C.c_uint64)]


class Cfg(C.Structure):
  _fields_ = [("gateway_harness", C.c_bool), ("stock_hca_present", C.c_bool), ("has_bsm", C.c_bool), ("transmission", C.c_int)]


EVENTS = ["pcmEnable", "pcmDisable", "buttonCancel", "pedalPressed", "preEnableStandstill", "gasPressedOverride", "steerOverride",
          "doorOpen", "seatbeltNotLatched", "wrongGear", "reverseGear", "wrongCarMode", "espDisabled", "espActive", "stockFcw",
          "stockAeb", "speedTooHigh", "wrongCruiseMode", "parkBrake", "accFaulted", "steerUnavailable", "steerTempUnavailable",
          "steerTempUnavailableSilent", "calibrationIncomplete", "tooDistracted", "canError", "canBusMissing", "commIssue",
          "controlsMismatch", "relayMalfunction", "posenetInvalid", "paramsdTemporaryError", "excessiveActuation",
          "steerSaturated", "cruiseMismatch", "ldw"]
GEARS = ["unknown", "park", "drive", "neutral", "reverse", "sport", "low", "brake", "eco", "manumatic"]
STATES = ["disabled", "preEnabled", "enabled", "softDisabling", "overriding"]


def load(path=None):
  lib = C.CDLL(path or os.environ["OPCTL_LIB"])
  lib.t_new.restype = C.c_void_p
  lib.t_new.argtypes = [C.POINTER(Cfg), C.c_int]
  lib.t_free.argtypes = [C.c_void_p]
  lib.t_rx.argtypes = [C.c_void_p, C.c_uint32, C.c_int, C.c_char_p, C.c_int, C.c_uint64]
  lib.t_inputs_default.argtypes = [C.POINTER(Inputs)]
  lib.t_step.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(Inputs), C.POINTER(Frame), C.POINTER(Out), C.POINTER(CarState)]
  lib.t_state.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(CarState)]
  lib.t_control.argtypes = [C.c_void_p, C.POINTER(CarControl), C.POINTER(Frame), C.POINTER(C.c_float)]
  for name, t in [("frame", Frame), ("cs", CarState), ("cc", CarControl), ("in", Inputs), ("out", Out), ("cfg", Cfg)]:
    assert getattr(lib, "t_sizeof_" + name)() == C.sizeof(t), "layout mismatch " + name
  return lib


class Ctl:
  def __init__(self, lib, cfg, upstream_timing=False):
    self.lib = lib
    self.h = lib.t_new(C.byref(Cfg(**cfg)), int(upstream_timing))
    self.tx = (Frame * 8)()

  def close(self):
    self.lib.t_free(self.h)

  def rx(self, frames, t_ns):
    for addr, dat, bus in frames:
      self.lib.t_rx(self.h, addr, bus, bytes(dat), len(dat), t_ns)

  def _frames(self, n):
    return [(self.tx[i].addr, bytes(self.tx[i].data[:self.tx[i].len]), self.tx[i].bus) for i in range(n)]

  def step(self, t_ns, inputs):
    out, cs = Out(), CarState()
    n = self.lib.t_step(self.h, t_ns, C.byref(inputs), self.tx, C.byref(out), C.byref(cs))
    return cs, out, self._frames(n)

  def state(self, t_ns):
    cs = CarState()
    self.lib.t_state(self.h, t_ns, C.byref(cs))
    return cs

  def control(self, cc):
    tq = C.c_float()
    n = self.lib.t_control(self.h, C.byref(cc), self.tx, C.byref(tq))
    return self._frames(n), tq.value
