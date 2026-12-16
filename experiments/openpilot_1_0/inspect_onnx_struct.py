"""Structural summary of ONNX files: python -I inspect_onnx_struct.py a.onnx [b.onnx ...]"""
import sys, collections, hashlib, os, onnx
from onnx import TensorProto
def dims(vi):
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim]
for p in sys.argv[1:]:
    m = onnx.load(p, load_external_data=False)
    g = m.graph
    print("=== ", p, os.path.getsize(p), "bytes sha256", hashlib.sha256(open(p,'rb').read()).hexdigest())
    print("ir", m.ir_version, "opset", [(o.domain or "ai.onnx", o.version) for o in m.opset_import], "producer", m.producer_name, m.producer_version)
    print("nodes", len(g.node))
    print("inputs :", [(i.name, TensorProto.DataType.Name(i.type.tensor_type.elem_type), dims(i)) for i in g.input if i.name not in {x.name for x in g.initializer}])
    print("outputs:", [(o.name, TensorProto.DataType.Name(o.type.tensor_type.elem_type), dims(o)) for o in g.output])
    print("ops:", dict(collections.Counter(n.op_type for n in g.node).most_common()))
    dt = collections.Counter(); el = collections.Counter()
    for t in g.initializer:
        n = 1
        for d in t.dims: n *= d
        dt[TensorProto.DataType.Name(t.data_type)] += 1; el[TensorProto.DataType.Name(t.data_type)] += n
    print("initializers", len(g.initializer), "count by dtype", dict(dt), "elements", dict(el))
    for k in m.metadata_props:
        v = k.value
        print("meta", k.key, v if len(v) < 1500 else v[:1500] + f"...[{len(v)} chars]")
