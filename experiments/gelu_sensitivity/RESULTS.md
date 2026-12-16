# GELU sensitivity of the small driving model

All 20 `Gelu` nodes in `driving_supercombo.onnx` use the tanh formula. `gelu_variants.py` swaps all of them
for another implementation in the float32 copy of the model, replays the 40-step reference with state
carried (onnxruntime, CPU), and compares the 2576 outputs with the reference.

Command: `python -I gelu_variants.py ../../models/driving_supercombo_fp32.onnx ../../reference/driving_reference_fp32.npz`
(the float32 copy is made by `scripts/make_fp32.py`).

| GELU implementation | max error of the function itself | worst output diff | worst per-step mean diff | overall mean diff |
|---|---|---|---|---|
| tanh formula (as shipped) | 0 | 0 | 0 | 0 |
| exact erf formula | 0.00047 | 3.498 | 0.0492 | 0.02235 |
| x * sigmoid(1.702 x) | 0.02066 | 132.152 | 2.2474 | 1.27011 |
| piecewise linear, 8 segments on [-6, 6] | 0.12447 | 294.453 | 4.6469 | 3.61326 |
| piecewise linear, 16 segments | 0.04778 | 189.540 | 2.5848 | 1.58891 |
| piecewise linear, 32 segments | 0.01346 | 135.559 | 2.0200 | 0.82674 |
| piecewise linear, 64 segments | 0.00347 | 45.073 | 0.6699 | 0.25558 |

For scale: float16 rounding alone gives worst 1.71, mean 0.010; Core ML on macOS 15 gives worst 2.39, mean 0.017;
Core ML on the iOS 26.2 simulator gives worst 5.9, mean 0.057.

Caveats: the reference frames are synthetic, not road footage. The piecewise-linear knots are uniform, not optimised.

## Is Core ML's built-in GELU the cause of the iOS 26 offset? No.

Branch `exp/gelu-explicit` carries a Core ML package converted with `GELU_EXPLICIT=1` (each GELU written out as
mul/add/tanh; the package has 0 `gelu` ops and 20 `tanh` ops). The app's normal CI ran against it (run 43692148001).

| Where | Built-in GELU (main): worst / mean | GELU written out: worst / mean | Self-test, written out |
|---|---|---|---|
| macOS 15, Python | 2.39 / 0.0174 | 2.98 / 0.0163 | n/a |
| iOS 18.6 simulator | 2.39 / 0.0175 | 2.98 / 0.0164 | FAIL (one step's mean was 0.056, limit 0.05) |
| iOS 26.2 simulator | 5.90 / 0.0569 | 6.41 / 0.0549 | FAIL |

Writing GELU out changes nothing material on iOS 26, so the offset there does not come from Core ML's GELU.
On iOS 18 the written-out form is about as accurate overall but trips the per-step limit once, so `main` keeps
the built-in GELU.

# openpilot 1.0 small model (added 2026-12-16)

The study above is the v0.11.2 small model, all 20 Gelu nodes `tanh`. The openpilot 1.0 small model has 37 Gelu nodes: **19 `approximate="none"` (exact erf), 18 `tanh`** (read from the file; the erf nodes are the ones between Conv layers, the tanh nodes are in the Gemm/MatMul part). `gelu_variants.py` now reads each node's form and the state shapes from the model, so it runs on either model: `python -I gelu_variants.py <model fp32.onnx> <reference.npz of that model>`. Rows of the old study are unchanged: run on the old model and the old synthetic reference it prints exactly the table above (checked, every row).

Meaning of the rows on the 1.0 model: "exact erf form" turns the 18 tanh nodes into erf; "tanh form, all nodes" (new row) turns the 19 erf nodes into tanh; sigmoid and piecewise linear replace all 37 nodes, and the piecewise-linear function approximates each node's own form.

1.0 model, `reference/driving_reference_fp32.npz` (synthetic frames, 40 steps, regenerated with the 1.0 model at the migration commit), float32 model, state carried, onnxruntime CPU. "max error of the function" is against the tanh form and against the erf form (they differ by 0.00047):

| GELU implementation | max function error vs tanh / vs erf | worst output diff | worst per-step mean diff | overall mean diff |
|---|---|---|---|---|
| as shipped (19 erf + 18 tanh) | - | 0 | 0 | 0 |
| tanh form, all nodes | 0 / 0.00047 | 0.462 | 0.0078 | 0.00548 |
| exact erf form | 0.00047 / 0 | 0.193 | 0.0035 | 0.00272 |
| x * sigmoid(1.702 x) | 0.02066 / 0.02033 | 13.780 | 0.4268 | 0.31822 |
| piecewise linear, 8 segments on [-6, 6] | 0.12447 / 0.12443 | 147.094 | 2.4085 | 1.29304 |
| piecewise linear, 16 segments | 0.04778 / 0.04778 | 85.975 | 1.5031 | 0.81564 |
| piecewise linear, 32 segments | 0.01346 / 0.01346 | 45.862 | 0.6673 | 0.29193 |
| piecewise linear, 64 segments | 0.00347 / 0.00347 | 16.296 | 0.2062 | 0.08088 |

Same caveats as above (synthetic frames; uniform knots). On real footage, in driving quantities and as multiples of the model's noise floor, for the 1.0 and the old model on six clips: `../real_footage/RESULTS.md`, section "openpilot 1.0 model".
