"""Step 1 of the PyTorch route: can onnx2torch rebuild the ONNX graph as a torch module,
and does that module reproduce the reference outputs?
Usage: python -I try_onnx2torch.py <model.onnx> <reference.npz>"""
import sys, collections, traceback
import numpy as np, onnx, torch
import onnx2torch_shim  # noqa: fills opset-20 gaps
from onnx2torch import convert
from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY as REG

m = onnx.load(sys.argv[1])
opset = [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0]
ops = collections.Counter(n.op_type for n in m.graph.node)
try:
    tm = convert(m).eval()
    print("onnx2torch convert: OK")
except Exception as e:
    print("onnx2torch convert FAILED:", type(e).__name__, str(e)[:400]); sys.exit(1)

ref = np.load(sys.argv[2])
names = [i.name for i in m.graph.input if i.name not in {x.name for x in m.graph.initializer}]
print("input order:", names)
# state inputs: shapes and dtypes come from the model (they differ between openpilot releases); a state input X is paired with output next_X
TORCH_DT = {onnx.TensorProto.UINT8: torch.uint8, onnx.TensorProto.FLOAT: torch.float32}
out_names = [o.name for o in m.graph.output]
state_names = [n for n in names if "next_" + n in out_names]
state = {i.name: torch.zeros([d.dim_value for d in i.type.tensor_type.shape.dim], dtype=TORCH_DT[i.type.tensor_type.elem_type])
         for i in m.graph.input if i.name in state_names}
print("state inputs:", {k: tuple(v.shape) for k, v in state.items()}, "outputs:", out_names)
worst = 0.0; tot = 0.0; cnt = 0
try:
    with torch.no_grad():
        for t in range(len(ref["frames"])):
            feed = {"new_img": torch.from_numpy(ref["frames"][t]), "desire": torch.from_numpy(ref["desire"][t]),
                    "traffic_convention": torch.from_numpy(ref["traffic_convention"][t]), "action_t": torch.from_numpy(ref["action_t"][t]), **state}
            out = tm(*[feed[n] for n in names])
            res = dict(zip(out_names, out))
            o, state = res["outputs"], {n: res["next_" + n] for n in state}
            d = np.abs(o.float().numpy()[0] - ref["outputs"][t]); worst = max(worst, float(d.max())); tot += float(d.sum()); cnt += d.size
    print(f"torch module ran {len(ref['frames'])} steps; max abs diff vs ONNX reference: {worst:.5g}, mean abs diff {tot / cnt:.3g}")
    torch.save(tm, sys.argv[1].replace(".onnx", "_torch.pt"))
except Exception as e:
    traceback.print_exc(limit=3); print("torch run FAILED:", type(e).__name__, str(e)[:400])
