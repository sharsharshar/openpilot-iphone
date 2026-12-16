"""Pure numpy/tinygrad oracle for opcore. Functions are copied from upstream, file named in each comment.
openpilot: https://github.com/commaai/openpilot (MIT). tinygrad: https://github.com/tinygrad/tinygrad (MIT)."""
import ast, importlib.util, os, sys, types
import numpy as np
from oracle_parser import Parser
from upstream_constants import ModelConstants, Plan

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(HERE, "upstream")

# Output layout of the openpilot 1.0 small model (ONNX metadata `output_slices`; test_opcore.py checks this table against the
# model file). (start, end) per name, in the model's own order.
SLICES = dict(lane_lines=(0, 528), lane_lines_prob=(528, 536), road_edges=(536, 800), meta=(800, 855),
              desire_pred=(855, 887), pose=(887, 899), wide_from_device_euler=(899, 905), road_transform=(905, 917),
              plan=(917, 1907), lead=(1907, 2051), lead_prob=(2051, 2054), desire_state=(2054, 2062),
              action=(2062, 2066), hidden_state=(2066, 2578), pad=(2578, 2580))
OUT_LEN = 2580

def parse(row):
  """row: float32[2580] -> dict of parsed arrays (upstream Parser on slices, as modeld.py slice_outputs + parse_outputs do:
  every slice goes in, `action` is not parsed and stays the raw [1,4] slice)."""
  row = np.asarray(row, np.float32)
  assert row.shape == (OUT_LEN,), row.shape
  outs = {k: row[np.newaxis, a:b].copy() for k, (a, b) in SLICES.items()}
  return Parser().parse_outputs(outs)

# ---- upstream drive_helpers.py and modeld.get_action_from_model, executed from the verbatim copies in upstream/ ----------
def _load_upstream_module(name, filename, stubs):
  for m, attrs in stubs.items():            # the openpilot packages these files import, reduced to what they use
    mod = types.ModuleType(m); mod.__dict__.update(attrs); sys.modules[m] = mod
  spec = importlib.util.spec_from_file_location(name, os.path.join(UP, filename))
  mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
  return mod

_UP = None
def _upstream():
  """(upstream constants module, drive_helpers module, get_action_from_model function, Action stub class)."""
  global _UP
  if _UP is None:
    consts = _load_upstream_module("up_constants", "constants.py", {})
    dh = _load_upstream_module("up_drive_helpers", "drive_helpers.py", {
        "openpilot.common.constants": {"ACCELERATION_DUE_TO_GRAVITY": 9.81},     # openpilot/common/constants.py
        "openpilot.common.realtime": {"DT_CTRL": 0.01, "DT_MDL": 0.05}})         # openpilot/common/realtime.py
    class Action:                                                                # stands in for log.ModelDataV2.Action
      def __init__(self, desiredCurvature=0.0, desiredAcceleration=0.0, shouldStop=False):
        self.desiredCurvature, self.desiredAcceleration, self.shouldStop = desiredCurvature, desiredAcceleration, shouldStop
    log = types.SimpleNamespace(ModelDataV2=types.SimpleNamespace(Action=Action))
    # take get_action_from_model and the three constants it uses out of upstream/modeld.py by AST (the module itself needs tinygrad, capnp, ...)
    tree = ast.parse(open(os.path.join(UP, "modeld.py")).read())
    want = {"LAT_SMOOTH_SECONDS", "LONG_SMOOTH_SECONDS", "MIN_LAT_CONTROL_SPEED"}
    body = [n for n in tree.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in want)
            or (isinstance(n, ast.FunctionDef) and n.name == "get_action_from_model")]
    assert len(body) == 4, [getattr(n, "name", None) for n in body]
    ns = dict(np=np, log=log, get_accel_from_plan=dh.get_accel_from_plan, should_stop=dh.should_stop, smooth_value=dh.smooth_value,
              get_curvature_from_plan=dh.get_curvature_from_plan, ModelConstants=consts.ModelConstants, Plan=consts.Plan)
    exec(compile(ast.Module(body=body, type_ignores=[]), "upstream/modeld.py", "exec"), ns)
    _UP = (consts, dh, ns["get_action_from_model"], Action)
  return _UP

def get_action(outs, prev, lat_t, long_t, v_ego):
  """modeld.py get_action_from_model, called as modeld calls it: v_ego = max(vEgo, 0.), prev = (curvature, accel).
  `outs` is the parsed output dict; it has 'action' (the model's action slice), so upstream takes the `action` branch."""
  _, _, fn, Action = _upstream()
  a = fn(outs, Action(desiredCurvature=prev[0], desiredAcceleration=prev[1]), lat_t, long_t, max(v_ego, 0.))
  return float(a.desiredCurvature), float(a.desiredAcceleration), bool(a.shouldStop)

def result_fields(outs, curv, acc, stop):
  """Flatten parsed outputs into the op_result_t field layout (as modeld/fill_model_msg index them)."""
  plan = outs['plan'][0]
  return dict(desired_curvature=curv, desired_accel=acc, should_stop=int(stop),
              plan_pos=plan[:, Plan.POSITION], plan_vel=plan[:, Plan.VELOCITY],
              lane_lines=outs['lane_lines'][0],                 # (4,33,2) y,z
              lane_line_probs=outs['lane_lines_prob'][0, 1::2],  # fill_model_msg.py: [0,1::2]
              road_edges=outs['road_edges'][0],
              lead_prob=float(outs['lead_prob'][0, 0]),
              lead_xyv=outs['lead'][0, 0, 0, :3])               # hypothesis 0, t=0: x,y,v

# ---- openpilot/common/transformations/{orientation,camera,model}.py ----
def rot_from_euler(e):   # transformations.py euler2rot_single (Rz@Ry@Rx)
  phi, theta, psi = e
  cx, sx, cy, sy, cz, sz = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
  Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
  Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
  return Rz @ Ry @ Rx
device_frame_from_view_frame = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
view_frame_from_device_frame = device_frame_from_view_frame.T
MEDMODEL_CY = 47.6
medmodel_intrinsics = np.array([[910.0, 0, 256.0], [0, 910.0, MEDMODEL_CY], [0, 0, 1.0]])
sbigmodel_intrinsics = np.array([[455.0, 0, 256.0], [0, 455.0, 0.5 * (256 + MEDMODEL_CY)], [0, 0, 1.0]])
def _view_from_calib0(): return np.hstack((view_frame_from_device_frame.dot(rot_from_euler([0, 0, 0])), [[0], [0], [0]]))
calib_from_medmodel = np.linalg.inv(np.dot(medmodel_intrinsics, _view_from_calib0())[:, :3])
calib_from_sbigmodel = np.linalg.inv(np.dot(sbigmodel_intrinsics, _view_from_calib0())[:, :3])
def get_warp_matrix(device_from_calib_euler, intrinsics, bigmodel_frame=False):
  calib_from_model = calib_from_sbigmodel if bigmodel_frame else calib_from_medmodel
  device_from_calib = rot_from_euler(device_from_calib_euler)
  camera_from_calib = intrinsics @ view_frame_from_device_frame @ device_from_calib
  return camera_from_calib @ calib_from_model

# ---- tinygrad examples/openpilot/compile_warp.py (real tinygrad, CPU) ----
_tg = None
def tinygrad_warp(frame_flat, M, cam_w, cam_h, stride, y_height, uv_height, model_w=512, model_h=256):
  """Runs upstream make_frame_prepare on CPU. frame_flat: uint8 buffer of >= stride*(y_height+uv_height) bytes."""
  global _tg
  import os; os.environ.setdefault("DEV", "CPU")
  from tinygrad import Tensor, Device, Context
  def warp_perspective_tinygrad(src_flat, M_inv, dst_shape, src_shape, stride_pad, border_fill_val=None):  # verbatim
    w_dst, h_dst = dst_shape; h_src, w_src = src_shape
    x = Tensor.arange(w_dst).reshape(1, w_dst).expand(h_dst, w_dst).reshape(-1)
    y = Tensor.arange(h_dst).reshape(h_dst, 1).expand(h_dst, w_dst).reshape(-1)
    src_x = M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]
    src_y = M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]
    src_w = M_inv[2, 0] * x + M_inv[2, 1] * y + M_inv[2, 2]
    src_x = src_x / src_w; src_y = src_y / src_w
    x_nn_clipped = Tensor.round(src_x).clip(0, w_src - 1).cast('int')
    y_nn_clipped = Tensor.round(src_y).clip(0, h_src - 1).cast('int')
    return src_flat[y_nn_clipped * (w_src + stride_pad) + x_nn_clipped]
  def frames_to_tensor(frames):  # verbatim
    H = (frames.shape[0] * 2) // 3; W = frames.shape[1]
    return Tensor.cat(frames[0:H:2, 0::2], frames[1:H:2, 0::2], frames[0:H:2, 1::2], frames[1:H:2, 1::2],
                      frames[H:H+H//4].reshape((H//2, W//2)), frames[H+H//4:H+H//2].reshape((H//2, W//2)), dim=0).reshape((6, H//2, W//2))
  uv_offset = stride * y_height; stride_pad = stride - cam_w
  input_frame = Tensor(np.ascontiguousarray(frame_flat))
  M_inv = Tensor(np.asarray(M, np.float32))
  M_inv_uv = M_inv * Tensor([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]])
  uv = input_frame[uv_offset:uv_offset + uv_height * stride].reshape(uv_height, stride)
  with Context(SPLIT_REDUCEOP=0):
    y = warp_perspective_tinygrad(input_frame[:cam_h*stride], M_inv, (model_w, model_h), (cam_h, cam_w), stride_pad).realize()
    u = warp_perspective_tinygrad(uv[:cam_h//2, :cam_w:2].flatten(), M_inv_uv, (model_w//2, model_h//2), (cam_h//2, cam_w//2), 0).realize()
    v = warp_perspective_tinygrad(uv[:cam_h//2, 1:cam_w:2].flatten(), M_inv_uv, (model_w//2, model_h//2), (cam_h//2, cam_w//2), 0).realize()
  yuv = y.cat(u).cat(v).reshape((model_h * 3 // 2, model_w))
  return frames_to_tensor(yuv).numpy()
