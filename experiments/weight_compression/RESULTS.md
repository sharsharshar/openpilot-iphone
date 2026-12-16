# Weight compression: accuracy cost on the small driving model

`quantize_study.py` replaces every Conv/Gemm/MatMul weight tensor (135 tensors, 29.9M weights) in the float32
ONNX model with its quantise-then-dequantise version, replays the 40-step reference with state carried
(onnxruntime, CPU), and compares the 2576 outputs with the reference. No fine-tuning.

| Weight format | Bits | Worst output diff | Worst per-step mean | Overall mean |
|---|---|---|---|---|
| float16 (what ships today) | 16 | 0.000 | 0.0000 | 0.00000 |
| 8-bit linear, per output channel | 8 | 75.860 | 1.1822 | 0.69808 |
| 8-bit linear, per tensor | 8 | 263.918 | 3.9920 | 3.13864 |
| 8-bit lookup table, 256 values per tensor | 8 | 138.923 | 2.9935 | 1.42448 |
| 6-bit lookup table, 64 values | 6 | 110.477 | 1.9719 | 1.32202 |
| 4-bit lookup table, 16 values | 4 | 175.943 | 2.4572 | 2.06762 |

The app's self-test limit is a per-step mean under 0.05 and a worst difference under 3.0. Every compressed
variant misses it by more than an order of magnitude.

Caveats: the reference frames are synthetic patterns, not road footage, and the model may be less sensitive on
real images. The lookup tables come from a simple 1-D k-means (12 iterations), not a tuned method, which is why
the 8-bit table is not better than the 6-bit one. No calibration data or fine-tuning was used.

# openpilot 1.0 small model (added 2026-12-16)

The study above is the v0.11.2 small model. `quantize_study.py` now reads the state shapes from the model, so it runs on either model: `python -I quantize_study.py <model fp32.onnx> <reference.npz of that model>`. Run on the old model and the old synthetic reference it prints exactly the table above (checked, every row). One row is new: "8-bit linear, per output channel (by node type)". The original row uses axis 0 of every weight tensor; that is the output channel for Conv weights and for Gemm weights with `transB=1`, but the input channel for MatMul weights [in, out] (12 percent of the quantised weights in the old model, 45 percent in the 1.0 model). The new row uses the output axis of the node that uses the weight.

1.0 model: 132 Conv/Gemm/MatMul weight tensors with at least 1024 elements, 34,211,840 weights (the old model: 135 tensors, 29,935,808). Same method: `reference/driving_reference_fp32.npz` (synthetic frames, 40 steps, regenerated with the 1.0 model at the migration commit), float32 model, state carried.

| Weight format | Bits | Worst output diff | Worst per-step mean | Overall mean |
|---|---|---|---|---|
| float16 (what ships today) | 16 | 0.000 | 0.0000 | 0.00000 |
| 8-bit linear, per output channel (axis 0, as above) | 8 | 29.072 | 0.4213 | 0.20583 |
| 8-bit linear, per output channel (by node type) | 8 | 28.646 | 0.4185 | 0.20375 |
| 8-bit linear, per tensor | 8 | 221.701 | 4.6699 | 3.34793 |
| 8-bit lookup table, 256 values per tensor | 8 | 71.232 | 1.5159 | 1.00652 |
| 6-bit lookup table, 64 values | 6 | 103.641 | 2.0658 | 1.31156 |
| 4-bit lookup table, 16 values | 4 | 136.811 | 1.9134 | 1.57942 |

Same caveats as above (synthetic frames, simple 1-D k-means tables, no calibration or fine-tuning). On real footage, in driving quantities and as multiples of the model's noise floor, for the 1.0 and the old model on six clips: `../real_footage/RESULTS.md`, section "openpilot 1.0 model".
