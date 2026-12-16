"""Structural look at openpilot's big_driving_tinygrad.pkl WITHOUT executing it.
Allowlisted unpickler (the 16 tinygrad globals found by experiments/big_model/inspect_pkl.py in the 1.0-era file; weights are
replaced by (nbytes, offset) placeholders, no device is opened). Needs tinygrad at openpilot's pinned commit on sys.path.
python -I analyze_big_pkl.py big_driving_tinygrad.pkl"""
import sys, io, struct, pickle, base64, collections, re
ALLOWED = {('tinygrad.device','BufferSpec'),('tinygrad.dtype','AddrSpace'),('tinygrad.dtype','DType'),('tinygrad.engine.jit','CapturedJit'),
 ('tinygrad.engine.jit','_TinyJit'),('tinygrad.helpers','Target'),('tinygrad.renderer','Estimates'),('tinygrad.runtime.support.hcq2','HCQInfo'),
 ('tinygrad.uop','Ops'),('tinygrad.uop.ops','AxisType'),('tinygrad.uop.ops','CallInfo'),('tinygrad.uop.ops','KernelInfo'),
 ('tinygrad.uop.ops','NativeInfo'),('tinygrad.uop.ops','ParamArg'),('tinygrad.uop.ops','ProgramInfo'),('tinygrad.uop.ops','UOp')}
class SafeU(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) not in ALLOWED: raise pickle.UnpicklingError(f"not allowed: {m}.{n}")
        return super().find_class(m, n)
class SliceOnly(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) == ('builtins','slice'): return slice
        raise pickle.UnpicklingError(f"{m}.{n}")
class PH:
    def __init__(s, nbytes, off): s.nbytes, s.off = nbytes, off
path = sys.argv[1]
with open(path, 'rb') as f:
    n = struct.unpack('<q', f.read(8))[0]; ops = f.read(n)
ids = []
u = SafeU(io.BytesIO(ops)); u.persistent_load = lambda pid: (ids.append(pid), PH(*pid))[1]
j = u.load()
print("keys:", list(j))
for k in ('input_specs', 'output_specs'):
    print(k)
    for nm, (shape, dt, dev) in j[k].items(): print(f"  {nm:22s} {str(shape):22s} {dt:8s} {dev}")
md = j['metadata']
print("metadata keys:", list(md), {k: v for k, v in md.items() if k != 'metadata'} if True else '')
mm = md.get('metadata', {})
print("inner metadata keys:", list(mm), "| model_checkpoint:", mm.get('model_checkpoint'))
sl = SliceOnly(io.BytesIO(base64.b64decode(mm['output_slices']))).load()
print("output_slices:")
for k, s in sl.items(): print(f"  {k:24s} {s.start}:{s.stop}" + (f" ({s.stop - s.start})" if s.stop is not None and s.stop > 0 else " (open-ended)"))
lin = j['run'].captured._linear
topo = list(lin.toposort())
print("persistent-id buffers:", len(ids), "bytes", sum(i[0] for i in ids))
print("uop op counts:", dict(collections.Counter(x.op.name for x in topo).most_common(10)))
calls = [x for x in topo if x.op.name == 'CALL']
print("CALL uops:", len(calls))
for c in calls[:3]:
    a = c.arg
    print("  CALL arg type", type(a).__name__, {k: (type(v).__name__) for k, v in vars(a).items()} if hasattr(a, '__dict__') else [x for x in dir(a) if not x.startswith('_')][:20])
h = calls[0].arg.hcq
print("HCQInfo fields:", [x for x in dir(h) if not x.startswith('_')][:20])
try:
    est = [k[2] for k in h.kernels]
    print("device:", h.device, "| kernel launches:", len(h.kernels), "| sum Estimates ops %.4e lds %.4e mem %.4e" % (sum(e.ops for e in est), sum(e.lds for e in est), sum(e.mem for e in est)))
except Exception as e:
    print("kernel summary failed:", type(e).__name__, e)
