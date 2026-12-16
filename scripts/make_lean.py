"""ONNX graph surgery: remove the frame queue from the driving model.

Usage: python -I make_lean.py [in.onnx] [out_dir]
  in.onnx  default models/driving_supercombo.onnx
  out_dir  default models/   -> driving_supercombo_lean.onnx (float16) and driving_supercombo_lean_fp32.onnx

What the original graph does with its two image inputs (checked below from the actual constants, not assumed):
  next_state_img_q = concat(state_img_q[:, 1:], new_img[:, None])           # drop oldest, append newest -> 5 frames
  for each camera c in (0, 1):  cam_c = next_state_img_q[c][0::4]            # frames 0 and 4 of the 5 = 4 steps ago, and now
                                 -> reshape [1, 12, 128, 256]                 # channels 0-5 = old frame, 6-11 = new frame
  x = concat(cam_0, cam_1, axis=1)                                            # [1, 24, 128, 256]
  x = (cast_to_model_dtype(x) - 127.5) / 63.75                                # then the convolutional network
So the network input is a pure function of the newest 5 frames of each camera. The lean model's new input is
`img_stack` [1, 24, 128, 256] float32 holding that concat, in raw 0..255 pixel values. The cast to the model dtype
and the Sub/Div normalisation stay INSIDE the model: pixel values are integers 0..255, which float32 and float16
both represent exactly, so the cast is lossless and the result is bit-for-bit what the original computed. No
normalisation is done by the caller. Everything downstream, and the two small queues, are untouched.
"""
import os, subprocess, sys
import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "driving_supercombo.onnx")
out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "models")

m = onnx.load(src); g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
by_out = {o: n for n in g.node for o in n.output}
users = {}
for n in g.node:
    for i in n.input: users.setdefault(i, []).append(n)

def const(name): return init[name].tolist()
def attr(n, k): return helper.get_attribute_value(next(a for a in n.attribute if a.name == k))
def only(lst, what):
    assert len(lst) == 1, (what, [n.name for n in lst]); return lst[0]

# ---- 1. derive what the graph selects, from its own constants (node names are not used) ----------------------------
vin = {i.name: i for i in g.input}
shape = lambda name: [d.dim_value for d in vin[name].type.tensor_type.shape.dim]
qshape = shape("state_img_q"); nshape = shape("new_img")            # [cams, queue, C, H, W] and [cams, C, H, W]
n_cams, q_len, C, H, W = qshape; assert nshape == [n_cams, C, H, W], (qshape, nshape)

# queue update: next_state_img_q = concat(state_img_q[:, 1:], new_img[:, None], axis=1)
q = by_out["next_state_img_q"]; assert q.op_type == "Concat" and attr(q, "axis") == 1
sl1 = by_out[q.input[0]]; un = by_out[q.input[1]]
assert sl1.op_type == "Slice" and sl1.input[0] == "state_img_q"
assert const(sl1.input[1]) == [1] and const(sl1.input[2])[0] >= q_len and const(sl1.input[3]) == [1] and const(sl1.input[4]) == [1]
assert un.op_type == "Unsqueeze" and un.input[0] == "new_img" and const(un.input[1]) == [1]
removed = {"next_state_img_q", sl1.output[0], un.output[0]}

# consumers of the queue: per camera Gather(camera index) -> Slice(start:end:step along the queue axis) -> Reshape to
# [1, frames*C, H, W]; the cameras are joined by a Concat on the channel axis.
cams, frame_sets, reshaped = [], [], []
for ga in sorted(users["next_state_img_q"], key=lambda n: int(init[n.input[1]])):
    assert ga.op_type == "Gather" and attr(ga, "axis") == 0 and ga.input[0] == "next_state_img_q"
    cams.append(int(init[ga.input[1]]))
    sl = only(users[ga.output[0]], "gather consumer"); assert sl.op_type == "Slice"
    starts, ends, axes, steps = (const(i) for i in sl.input[1:5])
    assert axes == [0] and len(starts) == 1 and len(steps) == 1, (starts, ends, axes, steps)   # axis 0 of [queue, C, H, W]
    frames = list(range(q_len))[slice(starts[0], ends[0] if ends[0] < 2**62 else None, steps[0])]
    frame_sets.append(frames)
    rs = only(users[sl.output[0]], "slice consumer"); assert rs.op_type == "Reshape"
    assert const(rs.input[1]) == [1, len(frames) * C, H, W], const(rs.input[1])
    reshaped.append(rs.output[0]); removed |= {ga.output[0], sl.output[0], rs.output[0]}
assert cams == list(range(n_cams)), cams
assert all(f == frame_sets[0] for f in frame_sets), frame_sets
frames = frame_sets[0]
cat = only(users[reshaped[0]], "reshape consumer")
assert cat.op_type == "Concat" and attr(cat, "axis") == 1 and list(cat.input) == reshaped
removed.add(cat.output[0])
# model dtype cast, then the normalisation (x - mean) / std
cast = only(users[cat.output[0]], "concat consumer"); assert cast.op_type == "Cast"
sub = only(users[cast.output[0]], "cast consumer"); assert sub.op_type == "Sub" and np.all(init[sub.input[1]] == 127.5), "unexpected mean"
div = only(users[sub.output[0]], "sub consumer"); assert div.op_type == "Div" and np.all(init[div.input[1]] == 63.75), "unexpected std"
# nothing else may read the queue, the new image or anything removed except the cast we keep
for n in g.node:
    if n.output[0] in removed: continue
    bad = [i for i in n.input if i in removed or i in ("state_img_q", "new_img")]
    assert not bad or n is cast, (n.name, bad)
assert [o.name for o in g.output if o.name in removed] == ["next_state_img_q"]
print(f"derived: queue [{q_len}] per camera = drop oldest + append new_img; frames {frames} of the {q_len} kept "
      f"(0 = oldest = {q_len - 1} steps ago, {q_len - 1} = newest); channels = per camera [old {C}, new {C}] for cameras {cams}; "
      f"x = (cast(x) - {float(init[sub.input[1]].flat[0])}) / {float(init[div.input[1]].flat[0])}")
assert frames == [0, 4] and len(frames) == 2, frames   # the app's C history (op_hist_*) is written for exactly this selection
stack_c = n_cams * len(frames) * C

# ---- 2. rebuild -------------------------------------------------------------------------------------------------
nodes = [n for n in g.node if n.output[0] not in removed]
for n in nodes:
    if n is cast: n.input[0] = "img_stack"      # keeps its `to` (the model dtype): float32 0..255 -> model dtype is lossless
del g.node[:]; g.node.extend(nodes)
keep_in = [i for i in g.input if i.name not in ("new_img", "state_img_q")]
del g.input[:]
g.input.append(helper.make_tensor_value_info("img_stack", TensorProto.FLOAT, [1, stack_c, H, W]))
g.input.extend(keep_in)
keep_out = [o for o in g.output if o.name != "next_state_img_q"]
del g.output[:]; g.output.extend(keep_out)
vi = [v for v in g.value_info if v.name not in removed]
del g.value_info[:]; g.value_info.extend(vi)
used = {i for n in g.node for i in n.input}
unused = [i for i in g.initializer if i.name not in used]
for i in unused: g.initializer.remove(i)
onnx.checker.check_model(m)
os.makedirs(out_dir, exist_ok=True)
p16 = os.path.join(out_dir, "driving_supercombo_lean.onnx"); p32 = os.path.join(out_dir, "driving_supercombo_lean_fp32.onnx")
onnx.save(m, p16)
print("inputs :", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input])
print("outputs:", [o.name for o in g.output])
print(f"removed {len(removed)} tensors' producers, {len(unused)} unused initializers; saved {p16}")
subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fp32.py"), p16, p32], check=True)
