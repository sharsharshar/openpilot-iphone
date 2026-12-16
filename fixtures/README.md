# Fixtures

Each set is 40 consecutive 20 Hz steps: model input frames (`[40][2][6][128][256]` uint8, camera 0 = narrow,
camera 1 = wide) and the outputs the float32 reference model gave for them starting from zero state
(`[40][2580]` float32, little-endian). The outputs are those of the openpilot 1.0 small model (`models/driving_supercombo.onnx`,
see the README); the layout of the 2580 values is in `core/opcore.c` (`OFF_*`) and the model's `output_slices` metadata.

- `frames_u8.bin`, `outputs_f32.bin`: synthetic frames, with `desire[3]` pulsed at step 20. Checks the plumbing.
- `real_frames_u8.bin`, `real_outputs_f32.bin`: real road video, no desire pulse. The frames are video frames
  300..339 of segment 1 of route `98395b7c5b27882e|0000002b--2686b5a2d0`, the segment openpilot's own model-replay
  test uses, taken from comma's public `openpilotci` store and warped to model-input size with the C core and the
  calibration from that drive's log. The footage belongs to comma.ai; it is included here only as a small
  downsampled test input. Built by `experiments/real_footage/build_reference.py`.

The frame files are model inputs and did not change when the model was replaced (sha256 `7487008f...` and `3aee3ec5...`;
the image path of the 1.0 model is the same). The two output files were regenerated for the 1.0 model by
`scripts/make_fixture_outputs.py` (same procedure as before: float32 model from `scripts/make_fp32.py`, onnxruntime CPU,
zero state carried from step to step, `traffic_convention` [1,0], `action_t` [0.2, 0.5], desire as above). The synthetic
outputs are bitwise the outputs in `reference/driving_reference_fp32.npz`. The previous (v0.11.2, 2576 values per step) outputs
are in this repository's git history at commit 771449a and earlier.
