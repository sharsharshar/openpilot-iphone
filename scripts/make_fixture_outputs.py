"""Regenerate the expected-output fixtures from the float32 model, from zero state, with the committed input frames.

Usage: python -I make_fixture_outputs.py [models/driving_supercombo_fp32.onnx]     (make_fp32.py writes that file)
Writes fixtures/outputs_f32.bin and fixtures/real_outputs_f32.bin ([40][OUT_LEN] float32 little-endian). The frame files
fixtures/frames_u8.bin and fixtures/real_frames_u8.bin are inputs and are never written.
  outputs_f32.bin       synthetic frames, desire[3] pulsed at step 20: the outputs stored in reference/driving_reference_fp32.npz
                        (made by reference_run.py; this script reruns the model and requires the same bytes)
  real_outputs_f32.bin  real road frames, no desire pulse
Both: traffic_convention [1,0], action_t [0.2, 0.5], state queues zero at step 0 and carried, onnxruntime CPU float32.
"""
import os, sys
import numpy as np, onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "driving_supercombo_fp32.onnx")
NF = 40

def run_model(frames, desire):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"]); outs = [o.name for o in sess.get_outputs()]
    st = {i.name: np.zeros(i.shape, np.uint8 if "uint8" in i.type else np.float32) for i in sess.get_inputs() if i.name.startswith("state_")}
    res = []
    for t in range(len(frames)):
        feed = {"new_img": frames[t], "desire": desire[t], "traffic_convention": np.array([[1, 0]], np.float32),
                "action_t": np.array([[0.2, 0.5]], np.float32), **st}
        o = dict(zip(outs, sess.run(outs, feed)))
        res.append(o["outputs"][0].astype(np.float32)); st = {k: o["next_" + k] for k in st}
    return np.stack(res)

ref = np.load(os.path.join(ROOT, "reference", "driving_reference_fp32.npz"))
fr = np.fromfile(os.path.join(ROOT, "fixtures", "frames_u8.bin"), np.uint8).reshape(NF, 2, 6, 128, 256)
assert np.array_equal(fr, ref["frames"]), "frames_u8.bin is not the reference run's frames"
syn = run_model(fr, ref["desire"])
assert np.array_equal(syn, ref["outputs"]), "model rerun differs from reference/driving_reference_fp32.npz"
syn.astype("<f4").tofile(os.path.join(ROOT, "fixtures", "outputs_f32.bin"))
real_fr = np.fromfile(os.path.join(ROOT, "fixtures", "real_frames_u8.bin"), np.uint8).reshape(NF, 2, 6, 128, 256)
real = run_model(real_fr, np.zeros((NF, 8), np.float32))
real.astype("<f4").tofile(os.path.join(ROOT, "fixtures", "real_outputs_f32.bin"))
print("wrote fixtures/outputs_f32.bin and fixtures/real_outputs_f32.bin", syn.shape, real.shape, "finite:", np.isfinite(syn).all() and np.isfinite(real).all())
