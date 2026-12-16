"""Print where each ONNX graph input goes: consumers, and the constants of Slice/Gather/Reshape nodes on the image path.
python -I trace_inputs.py model.onnx"""
import sys, onnx, numpy as np
from onnx import numpy_helper, helper
m = onnx.load(sys.argv[1], load_external_data=False); g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input: cons.setdefault(i, []).append(n)
def desc(n):
    ins = []
    for i in n.input:
        if i in init and init[i].size <= 8: ins.append(f"{i}={init[i].tolist()}")
        else: ins.append(i)
    at = {a.name: helper.get_attribute_value(a) for a in n.attribute if a.name in ("axis", "to", "perm")}
    return f"{n.op_type}({', '.join(ins)}) -> {list(n.output)} {at or ''}"
real_inputs = [i.name for i in g.input if i.name not in init]
for name in real_inputs:
    print("INPUT", name)
    for n in cons.get(name, []): print("   ", desc(n))
# follow image path from consumers of new_img / state_img_q two levels
seen = set()
def follow(t, depth):
    if depth == 0: return
    for n in cons.get(t, []):
        if n.name in seen: continue
        seen.add(n.name); print("  " * (4 - depth), desc(n))
        for o in n.output: follow(o, depth - 1)
print("--- image path")
for t in ("new_img", "state_img_q"): follow(t, 6)
print("--- outputs producers")
for o in g.output:
    n = prod[o.name]; print(o.name, "<-", desc(n))
