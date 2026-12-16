"""Decode the `output_slices` ONNX metadata (base64 of a pickle of {name: slice}).
Restricted unpickler: only builtins.slice is allowed; anything else aborts.
python -I decode_slices.py model.onnx [...]"""
import sys, base64, pickle, io, onnx
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) == ("builtins", "slice"): return slice
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")
for p in sys.argv[1:]:
    m = onnx.load(p, load_external_data=False)
    meta = {k.key: k.value for k in m.metadata_props}
    sl = U(io.BytesIO(base64.b64decode(meta["output_slices"]))).load()
    print("==", p, "| checkpoint:", meta.get("model_checkpoint"))
    for k, s in sl.items():
        print(f"  {k:24s} {s.start}:{s.stop}  ({(s.stop if s.stop is not None else 0) - s.start if s.stop and s.stop>0 else 'rest'})")
