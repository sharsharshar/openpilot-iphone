"""Prove on Linux that the lean model (frame queue removed, see make_lean.py) is the same model.

Usage: python -I verify_lean.py [lean_fp32.onnx] [reference.npz] [--wrong-frame]
  --wrong-frame  teeth check: deliberately select frame 1 instead of frame 0 as the "4 steps ago" image; passes only if
                 the result is far from the reference (> 1.0), proving the normal check can fail.

Keeps a 5-frame history per camera in plain numpy exactly as the app does (core/opcore.c op_hist_*), builds
img_stack each step, runs the lean float32 model with onnxruntime carrying only state_desire_q / state_feat_q,
and compares with the reference outputs of the ORIGINAL model (which carried the frame queue itself).
If models/driving_supercombo_fp32.onnx exists it is also run side by side to compare bit for bit.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

class NumpyHistory:
    """The last 5 model images per camera (uint8, zeros until filled). Frame layout [2 cams][6][128][256]."""
    def __init__(self, old_frame=0):
        self.old_frame = old_frame   # which of the 5 kept frames is the "4 steps ago" one (0 = oldest). Only the teeth check changes it.
        self.q = np.zeros((5, 2, 6, 128, 256), np.uint8)
    def push(self, frame):
        self.q = np.concatenate([self.q[1:], np.asarray(frame, np.uint8)[None]], axis=0)
    def stack(self):
        """[1, 24, 128, 256] float32: cam0 (frame 4 steps ago, newest), cam1 (same). Raw 0..255 values."""
        parts = [self.q[k, c] for c in (0, 1) for k in (self.old_frame, 4)]
        return np.concatenate(parts, axis=0)[None].astype(np.float32)

def main():
    import onnxruntime as ort
    wrong = "--wrong-frame" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    lean = args[0] if len(args) > 0 else os.path.join(ROOT, "models", "driving_supercombo_lean_fp32.onnx")
    refp = args[1] if len(args) > 1 else os.path.join(ROOT, "reference", "driving_reference_fp32.npz")
    ref = np.load(refp)
    sess = ort.InferenceSession(lean, providers=["CPUExecutionProvider"])
    print("lean inputs:", [(i.name, i.shape) for i in sess.get_inputs()])
    outs = [o.name for o in sess.get_outputs()]; print("lean outputs:", outs)
    full = os.path.join(ROOT, "models", "driving_supercombo_fp32.onnx")
    fsess = ort.InferenceSession(full, providers=["CPUExecutionProvider"]) if os.path.exists(full) else None
    hist = NumpyHistory(old_frame=1 if wrong else 0)
    # state shapes come from the models themselves (they differ between openpilot releases)
    st = {i.name: np.zeros(i.shape, np.float32) for i in sess.get_inputs() if i.name.startswith("state_")}
    fst = ({i.name: np.zeros(i.shape, np.uint8 if "uint8" in i.type else np.float32) for i in fsess.get_inputs() if i.name.startswith("state_")}
           if fsess is not None else {})
    print("state inputs:", {k: v.shape for k, v in st.items()})
    diffs, bitdiffs = [], []
    for t in range(len(ref["frames"])):
        hist.push(ref["frames"][t])
        feed = {"img_stack": hist.stack(), "desire": ref["desire"][t], "traffic_convention": ref["traffic_convention"][t],
                "action_t": ref["action_t"][t], **st}
        res = dict(zip(outs, sess.run(outs, feed)))
        st = {k: res["next_" + k] for k in st}
        diffs.append(float(np.abs(res["outputs"][0] - ref["outputs"][t]).max()))
        if fsess is not None:
            ff = {"new_img": ref["frames"][t], "desire": ref["desire"][t], "traffic_convention": ref["traffic_convention"][t],
                  "action_t": ref["action_t"][t], **fst}
            fo = [o.name for o in fsess.get_outputs()]; fr = dict(zip(fo, fsess.run(fo, ff)))
            fst = {k: fr["next_" + k] for k in fst}
            bitdiffs.append(float(np.abs(res["outputs"] - fr["outputs"]).max()))
    d = np.array(diffs)
    print(f"steps {len(d)}; max |lean - reference| per step, first 6: {np.array2string(d[:6], precision=2)}")
    print(f"early steps (history partly zeros, 0-3): max {d[:4].max():.3e}; later (4-39): max {d[4:].max():.3e}")
    print(f"overall max abs diff vs reference: {d.max():.3e}  (limit 1e-4)")
    if bitdiffs:
        print(f"lean vs original fp32 model run side by side: max abs diff {max(bitdiffs):.3e}")
    if wrong:
        ok = d.max() > 1.0
        print(f"teeth check (frame 1 instead of 0): max abs diff {d.max():.3f}, must be > 1.0")
        print("VERIFY_LEAN_TEETH", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    ok = d.max() < 1e-4 and (not bitdiffs or max(bitdiffs) == 0.0)
    print("VERIFY_LEAN", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
