# openpilot 1.0 versus this port: facts

Date of work: 2026-12-16. Facts and measurements only. No design advice.

Tags used for each claim: **READ** = read in source. **RAN** = executed here. **INFERRED** = deduced, not shown directly.

## Sources and pins

| What | Value |
|---|---|
| openpilot master used | `6c03e6e9c2501340804721e3d69432996ac21758`, 2026-12-16 06:10 -0800, "modeld: run the big model on chestnut again (#39650)" |
| openpilot tag `v1.0` | `8773a6b3f7a92479638e2e97829a10d067f61e27`, 2026-12-13, "update release". Not an ancestor of master (release-branch commit). |
| openpilot tag `v0.11.2` | `6939d172e85e3b91f16d90cc8de72e8f938cc196`, 2026-10-14 (same commit as master "modeld: retry big model loading once (#39086)") |
| tinygrad pin, master and v1.0 | `9ae5c0bd3d41b172e156ad3298b7be17d9321afe`, 2026-11-27, "more test updates (#19642)" |
| tinygrad pin, v0.11.2 | `02e698160eed1751738212144a7ea2cfb160b3f1`, 2026-10-13 |
| panda pin, master and v1.0 | `2ac5253ddb7f7533b7f082796cb7016ef71fdd1e`, 2026-11-27 |
| panda pin, v0.11.2 | `a59195163c32a3a375ea6c86715dc08fd0984c1b`, 2026-10-14 |
| LFS store | `.lfsconfig` has no URL. `lfs.py` downloads `https://huggingface.co/buckets/commaai/openpilot-lfs/resolve/sha256/<oid>` (READ `lfs.py` lines 186-195). That URL worked here (RAN); every download below was checked against the pointer's sha256. |

Note on the older repo notes: `experiments/big_model/RESULTS.md` says LFS lives at `huggingface.co/commaai/openpilot-lfs.git/info/lfs`. Master now uses the bucket URL above (READ `lfs.py`).

Layout change: all code now sits under `openpilot/` (commit `5edc0bd`, 2026-06-21, "mv root dirs into nested openpilot"). Paths below are relative to the repo root.

Which openpilot version our model came from. The repo does not record it (`grep` over README, scripts, experiments finds only the checkpoint string in `experiments/big_model/analysis_small.txt`). I matched by hash (RAN, `sha256sum`):

- `models/driving_supercombo.onnx`: sha256 `65a08adc31d5c456219687d99b7bf5e44d61dae2d49ea67850e76105c7248cce`, 60,918,562 B.
- Same oid as the LFS pointer at tag `v0.11.2` and at commit `64f9b47b6ea7b622967acd7042148e7a92f0ccc4` (2026-09-14, "modeld: move history queues into ONNX (#38916)"), the commit that introduced it. Checkpoint metadata `6a7d09ad-bcc9-43bc-916d-29287e60cee2/200/a27b3122-733e-4a65-938b-acfebebbe5e8/100`.
- The `core/tests/oracle/upstream/*.py` copies are from a master of about mid November 2026. They are byte-identical to master HEAD for `constants.py`, `drive_helpers.py`, `fill_model_msg.py`, `parse_model_outputs.py`, `camera.py`, `model.py`, `orientation.py`, `transformations.py` (RAN `diff`). `upstream/modeld.py` differs from HEAD only in tinygrad API names, typing casts, and the recurrent-state swap (see Q3). `upstream/compile_warp.py` differs only in one import line.

---

## Q1. Small model: is it byte-identical to ours?

**No.** Master HEAD pointer: oid `586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c`, 69,699,274 B (READ). Ours is `65a08adc...`, 60,918,562 B. I downloaded the HEAD file and verified its sha256 (RAN).

History of `openpilot/selfdrive/modeld/models/driving_supercombo.onnx` (READ `git log` on the path, files downloaded and hashed, RAN):

| Commit | Date | Message | oid (first 12) | Bytes | Nodes | Output len |
|---|---|---|---|---|---|---|
| `64f9b47` | 2026-09-14 | modeld: move history queues into ONNX (#38916). **Ours; shipped in v0.11.2.** | `65a08adc31d5` | 60,918,562 | 377 | 2576 |
| `b3ab22e` | 2026-11-17 | Cheddar Model (#39255) | `350a47ea36e5` | 69,671,018 | 441 | 2580 |
| `e170f08` | 2026-11-24 | Smoked Cheddar Model (#39443) | `1fde7dcba064` | 69,700,577 | 440 | 2580 |
| `c162fdc` | 2026-11-25 | Crumbly Cheddar Model (#39451). **Shipped in tag v1.0.** | `962396e79095` | 69,699,272 | 440 | 2580 |
| `64dce15d2592b306701995c1ab32ed09e2802be0` | 2026-12-14 | Scarab Model (model rename) (#39636), author Harald Schäfer | `586696c9557d` | 69,699,274 | 440 | 2580 |

No commit touched the file between `64f9b47` and `b3ab22e` (READ `git log` on the path). Earlier commits on the path (`b361e95`, `93f5aa4`, ...) hold earlier models.

**Scarab versus Crumbly Cheddar.** The two files differ by 2 bytes in length and in serialization. Parsed with `onnx`, every field compares equal: all 440 nodes, all 351 initializers (raw bytes), inputs, outputs, value_info, both metadata entries, producer, opset (RAN, inline check). So Scarab has the same graph and weights as Crumbly Cheddar. The cause of the 2-byte serialization difference was not determined. The commit touches only the `.onnx` pointer (READ `git show --stat 64dce15`).

**Where the name "Scarab" appears in source.** Only in the commit message of `64dce15` ("Scarab Model (model rename) (#39636)" / "Scarab model"). A `git grep -i scarab` over `openpilot/selfdrive/modeld`, `openpilot/selfdrive/ui`, `openpilot/system/ui`, `openpilot/selfdrive/selfdrived`, `docs`, `README.md`, `RELEASES.md` at HEAD found nothing (RAN). I did not search the rest of the tree (a whole-tree grep would download every blob). The name is not in the ONNX metadata (`model_checkpoint` is `22843c35-4236-4971-bc3b-934fb0cddfc2/40960/b387361f-2abe-4fd3-b341-2f920dcd4aea/1`, identical to Crumbly Cheddar's). The task text says press calls the on-device small model "Scarab"; that is not stated anywhere I could read in source.

**Structure: ours (`64f9b47`) versus 1.0 (Scarab / Crumbly Cheddar).** Source: `inspect_ours_vs_1_0.txt`, `inspect_small_history.txt` (RAN `inspect_onnx_struct.py`).

| | ours | 1.0 |
|---|---|---|
| ONNX ir / opset / producer | 10 / 20 / pytorch 2.13.0+cu130 | 10 / 20 / pytorch 2.14.1+cu130 |
| nodes | 377 | 440 |
| initializers | 345 (315 fp16, 29 int64, 1 bool) | 351 (326 fp16, 24 int64, 1 bool) |
| fp16 weight elements | 30,003,201 | 34,297,606 |
| input `new_img` | uint8 [2,6,128,256] | same |
| input `desire` | float32 [8] | same |
| input `traffic_convention` | float32 [1,2] | same |
| input `action_t` | float32 [1,2] | same |
| input `state_img_q` | uint8 [2,5,6,128,256] | same |
| input `state_desire_q` | float32 **[100,1,8]** | float32 **[132,1,8]** |
| input `state_feat_q` | float32 **[96,1,512]** | float32 **[128,1,512]** |
| output `outputs` | float32 **[1,2576]** | float32 **[1,2580]** |
| outputs `next_state_img_q`, `next_state_desire_q`, `next_state_feat_q` | same shapes as the inputs | same shapes as the inputs |
| ops (top) | Gemm 82, Relu 64, Conv 60, Add 47, Gelu 20, Mul 19, LayerNormalization 2, MatMul 8, Softmax 1 | Add 67, Conv 61, Gemm 42, MatMul 42, Gelu 37, LayerNormalization 33, Mul 29, Softmax 5, Relu 1 |
| image normalisation | `Sub(mean)`/`Div(std)` named `model/sub`, `model/div` | `sub`, `div` (no `model/` prefix); mean 127.5, std 63.75 (RAN, initializers) |
| weight dtype | float16 | float16 |

What did not change (RAN `trace_inputs.py` on both files): the image path. Per camera the graph still gathers frames `[0::4]` of the 5-frame queue (the frame from 4 steps ago and the newest), reshapes to `[1,12,128,256]`, concatenates the two cameras, casts to fp16, subtracts 127.5, divides by 63.75. The state queues are still "drop oldest, append new" (`next_state_desire_q`, `next_state_feat_q`). The feature queue is read with stride 4 (`Slice ... step 4`) in both. The desire input in the new graph is reshaped `[1,1,-1]`.

**Output slice layout.** openpilot stores it in ONNX metadata `output_slices` (base64 of a pickle of `{name: slice}`; decoded with a restricted unpickler that allows only `builtins.slice`, RAN `decode_slices.py`). Same layout in `b3ab22e`, `e170f08`, `c162fdc`, `64dce15`:

| name | 1.0 slice | width | ours (`64f9b47`) slice |
|---|---|---|---|
| lane_lines | 0:528 | 528 | 117:645 |
| lane_lines_prob | 528:536 | 8 | 645:653 |
| road_edges | 536:800 | 264 | 653:917 |
| meta | 800:855 | 55 | 0:55 |
| desire_pred | 855:887 | 32 | 55:87 |
| pose | 887:899 | 12 | 87:99 |
| wide_from_device_euler | 899:905 | 6 | 99:105 |
| road_transform | 905:917 | 12 | 105:117 |
| plan | 917:1907 | 990 | 1576:2566 |
| lead | 1907:2051 | 144 | 917:1061 |
| lead_prob | 2051:2054 | 3 | 1061:1064 |
| desire_state | 2054:2062 | 8 | 2566:2574 |
| **action** | **2062:2066** | **4** | **absent** |
| hidden_state | 2066:2578 | 512 | 1064:1576 |
| pad | 2578:2580 | 2 | last 2 |

So the order changed, a 4-value `action` slice was added, and the total is 4 floats longer. Widths of all other slices are unchanged.

---

## Q2. What is "chestnut"?

**Hardware, not a model.** READ in `openpilot/system/hardware/chestnut/`, `openpilot/common/hardware/usb.py`, `openpilot/system/hardware/hardwared.py`, `openpilot/selfdrive/modeld/{modeld,helpers}.py`, `openpilot/cereal/log.capnp`, tinygrad `tinygrad/runtime/ops_amd.py`.

- It is a USB-attached external GPU enclosure that carries an AMD GPU. Evidence:
  - `flash.py` docstring: "chestnut (ASM2464) SPI flasher using data-USB EP0 control transfers". ROM product string `"USB 3.2 PCIe TinyEnclosure"`. ASM2464 is a USB-to-PCIe bridge chip (my knowledge, INFERRED for what the chip is).
  - `usb.py`: USB ids `(0xADD1, 0x0001)` and `(0x3801, 0x0001)`; bootloader ids `(0x174C, 0x2464)` and `(0x174C, 0x2463)`; firmware version `"8516b768"`, product string `custom 8516b768-CLEAN`.
  - `hardwared.py` class `Chestnut` flashes the firmware from the device (`sudo flash.py <fw>`, up to 3 attempts) before going onroad.
  - `status.py` / `monitoring.py` / `log.capnp` `ChestnutState`: supply voltage (mV) and current (mA), supply fault, PCIe link state (`pcieLtssm`), GPU temperature, memory temperature, power draw and limit (W), GPU usage, clock, fan RPM. Offroad alerts for "GPU unavailable", "power lost", "USB slow" (< 5000 Mbps), "overheated".
  - `modeld.py` `ChestnutGpuState` reads the AMD SMU (power management unit) through tinygrad's `Device["AMD"]`; `AM_POWER_LIMIT` defaults to 100 W.
- Branches: `nightly-chestnut`, `release-chestnut` exist (RAN `git ls-remote`); `status.py` has `CHESTNUT_RELEASE_BRANCHES = ("nightly-chestnut", "nightly-chestnut-dev")`.
- It is not a model name. The model that runs on it is called "big model" (file prefix `big_`). `experiments/big_model/RESULTS.md` titles it "chestnut"; that is shorthand for "the big model on the chestnut", not a model name.

**How openpilot talks to it** (READ):
- `modeld.py main()`: `CHESTNUT = chestnut_compiled() and (chestnut_present() or (cable_connected() and not usb_host_connected()))`. `chestnut_present()` scans `/sys/bus/usb/devices` for the USB id and the exact product string. A USB-C cable in the device port counts as "a chestnut on its way" unless a USB host is on that port.
- `helpers.load_oob()` picks the tinygrad device string `'USB+AMD:LLVM'` for the big model, `'QCOM'` on AGNOS (comma device OS), `'METAL'` on macOS, `'CPU:LLVM'` otherwise.
- tinygrad `ops_amd.py` class `USBIface` (lines ~816-830) enumerates USB devices with VID/PID `0xADD1:0x0001` and `0x3801:0x0001` (the same ids) and drives the AMD GPU from user space over USB (`tinygrad/runtime/support/usb.py`). `modeld.py` sets `AMDDevice.wait_timeout_ms = 3000` and `GMMU=0` ("for chestnut fast loading").
- `ModelState.pack_inputs()` comment: "Pack host inputs into one upload to reduce USB transfer overhead for the eGPU."

**What runs where** (READ `modeld.py`):
- On the host (comma device CPU): camera frame copy into one packed buffer, the 3x3 warp matrices, the desire/traffic/action_t floats, output parsing (numpy `Parser`), message filling, `DesireHelper`, and the tinygrad userspace driver.
- On the GPU behind USB: one upload of frames plus floats, then the camera warp (`big_driving_warp_<w>x<h>_tinygrad.pkl`, device AMD) and the big model (`big_driving_tinygrad.pkl`, device AMD) in one call chain. The recurrent state buffers stay in GPU memory; only the `outputs` vector `[1,18452]` is copied back to the CPU (`compile_copy(self.outputs['outputs'].to('CPU'))`).
- The small model is also loaded (`small_model = ModelState(..., False) if model is None or CHESTNUT`). If the big model raises at runtime, `modeld` logs "big model failed, fall back to small", sets Param `ChestnutActive=False` and continues with the small model. Load of the big model has a 60 s timeout (`BIG_MODEL_TIMEOUT`) and one retry through an onroad cycle (`ChestnutRetry`, `OnroadCycleRequested`). `modelV2.big` carries the flag.
- Devices: nothing in `modeld.py` checks the device type. Warp pickles exist for both camera sizes (1344x760 and 1928x1208). The on-device tests (`TestChestnutOnroad`, `TestChestnutDrive`) carry `@unittest.skipUnless(HARDWARE.get_device_type() == "mici")` (READ `openpilot/selfdrive/test/test_onroad.py`, from the diff of HEAD). So testing is on comma four ("mici") only.

**The HEAD commit.** `6c03e6e` (2026-12-16): reverts #39550. `chestnut_compiled()` goes from `return False` back to checking that the big pickle is a real file larger than 1024 B (not an LFS pointer) and that both warp pickles exist. It also re-adds a "Model replay" step with `--chestnut` to the `chestnut` CI job in `alfred.toml` and removes two `@unittest.skip("small model forced")`. #39550 "modeld: force small model" is `b4d203e`, 2026-12-02.

**Consequence for 1.0 as tagged.** At tag `v1.0` (`8773a6b`), `helpers.py` has `chestnut_compiled()` returning `False` (READ `git show v1.0:openpilot/selfdrive/modeld/helpers.py`). With that, `CHESTNUT` is always false and `modeld` runs only the small model. Master after 1.0 (HEAD) lets the big model run again. I could not see what the release branches `release-mici`, `release-tizi` or `release-chestnut` contain; only the tag.

Release notes (READ `RELEASES.md`): 0.11.2 "Big model with 880M parameters; Support for big models running on an external GPU". The 1.0 notes do not mention chestnut.

---

## Q3. modeld in 1.0 versus what the repo assumes

All READ in `openpilot/selfdrive/modeld/` at HEAD, compared with the `v0.11.2` tag by `git diff` (RAN) and with `core/tests/oracle/upstream/` by `diff` (RAN).

### Inputs and how they are built (`modeld.py`)

- Rate: `ModelConstants.MODEL_RUN_FREQ = 20` Hz (`constants.py`). Unchanged. Run is paced by camera frames (`vipc_client_main.recv()`).
- Image: per camera, the camera NV12 buffer is copied unmodified into one packed host buffer and warped on the accelerator to a `[6,128,256]` uint8 tensor. The two cameras stack to `new_img [2,6,128,256]` (main = narrow road camera, extra = wide road camera; if only one camera exists the same buffer feeds both). Image history is inside the ONNX (`state_img_q [2,5,6,128,256]`); `modeld` just swaps the "next state" outputs back in as inputs.
- Desire: `desire` input is a one-hot pulse that fires only on the rising edge (`np.where(pulse - prev > .99, pulse, 0)`, element 0 forced to 0). A comment says "Model decides when action is completed". Unchanged versus v0.11.2.
- Traffic convention: `[1,0]` left-hand traffic, `[0,1]` right-hand, from `driverMonitoringState.isRHD` (`traffic_convention[int(is_rhd)] = 1`). Unchanged.
- `action_t = [lat_action_t, long_action_t]`, with `lat_action_t = lateralDelay + LAT_SMOOTH_SECONDS(0.0) + DT_MDL(0.05) + DT_MDL/2` and `long_action_t = longitudinalActuatorDelay + 0.3 + 0.05 + 0.025`. Unchanged.
- No new model inputs since v0.11.2 (same 7 inputs, same dtypes for the small model; only the queue lengths changed, see Q1).
- Speed (`v_ego`) is not a model input; it is used only in `get_action_from_model`.

### Warp (`compile_warp.py` in tinygrad, pinned `9ae5c0b`; `SConscript`; `modeld.py`)

- Pickles `driving_warp_<w>x<h>_tinygrad.pkl` (small) and `big_driving_warp_<w>x<h>_tinygrad.pkl` (big) are tinygrad JIT captures compiled per camera size: 1344x760 (the "os04c10" config, comma four) and 1928x1208 (AR0231/OX03C10, comma three/3X). `SConscript` builds the small ones; the big ones are LFS files. `ModelState` loads `{big_}driving_warp_{cam_w}x{cam_h}_tinygrad.pkl` using the live camera size.
- The warp is one call with `--frames 2 --layout yuv420 --warp-to 512x256`: nearest neighbour, `round()`, clamp to the frame, destination integer coordinates (no half-pixel shift), `M_inv` as the transform; UV matrix is `M_inv * [[1,1,.5],[1,1,.5],[2,2,1]]`; the Y plane is de-interleaved into 4 channels, then U and V (6 channels of 128x256). **This is the same algorithm as `core/opcore.c` `warp_plane` / `op_frame_to_model_input`** (compared line by line, READ). The tinygrad warp code is unchanged between the v0.11.2 pin and the 1.0 pin except one import line (RAN `git diff`). The warp pickles themselves are binaries compiled for AMD (and CPU helpers) or QCOM, so they do not carry over to an iPhone; the source algorithm is what matters (INFERRED).
- Warp matrix: `get_warp_matrix(device_from_calib_euler, intrinsics, bigmodel_frame)` in `common/transformations/model.py`; main camera uses `bigmodel_frame=False`, the extra (wide) one `True`. Both use the same `rpyCalib` and each camera's own intrinsics from `DEVICE_CAMERAS[(deviceType, sensor)]`. Unchanged; byte-identical to the oracle copy.

### Small versus big selection

`modeld.main()` as in Q2. Small model = `driving_tinygrad.pkl` (built at build time from `driving_supercombo.onnx`), big = `big_driving_tinygrad.pkl` (LFS). The selection is by hardware presence and by whether the big pickle is a real file; there is no setting for the user (READ). In 1.0 as tagged the big model is disabled in code (Q2).

### Output handling (`parse_model_outputs.py`, `fill_model_msg.py`, `get_action_from_model`)

- `parse_model_outputs.py`, `fill_model_msg.py`, `constants.py` model-output constants (`T_IDXS`, widths): unchanged versus v0.11.2 and versus our oracle copies (some unused constants were deleted from `constants.py`: `N_FRAMES`, `MODEL_CONTEXT_FREQ`, `FEATURE_LEN`, `TRAFFIC_CONVENTION_LEN`, `LAT_PLANNER_STATE_LEN`, `LATERAL_CONTROL_PARAMS_LEN`, `PREV_DESIRED_CURV_LEN`, `ACTION_WIDTH`, `LAT_PLANNER_SOLUTION_WIDTH`, `FCW_THRESHOLD_*`).
- `Parser.parse_outputs` parses `plan`, `desire_state`, lane lines, road edges, `meta`, `lead*`, `pose`, `wide_from_device_euler`, `road_transform`. The `action` slice is **not** parsed (no activation); `modeld` reads it raw.
- `get_action_from_model` has two branches. If the output dict has no `action` key: acceleration and curvature are computed from the plan (as in our `core/opcore.c`). If `action` exists: `desired_accel = action[0,1]` and `desired_curvature = action[0,0] / max(2.5, v_ego)**2`. Then `should_stop(v_ego, desired_accel)` (`v_ego < 0.3 and a < 0.1`), acceleration smoothed with a 0.3 s filter, curvature smoothed with 0.0 s (no smoothing) above 0.3 m/s, and held at the previous value below that. **Change since v0.11.2:** the divisor floor went from `max(1.0, v_ego)` to `max(2.5, v_ego)` (READ diff).
- Since the 1.0 small model has an `action` slice and 0.11.2's small model had none, **the small model now takes the `action` branch** (INFERRED from the two facts: the metadata slice list in Q1 and the code branch `if 'action' not in model_output`). Only `action[0]` and `action[1]` are read; `action[2]` and `action[3]` are not used in `modeld.py` (READ). I do not know what those two values mean; their values on the fixture are in `compare_models.log`.
- Recurrent state: master swaps the `next_*` outputs with the input buffers each step (`self.input_queues[name], self.outputs[next_name] = ...`), so the model does not write its next state over the state it is reading (commit `e335ebf`, 2026-12-08, #39534). Pure host-side buffer handling, no change to model semantics.

### Out of date in this repo (versus HEAD/1.0)

Only items that depend on the model file or on code that changed. "Unchanged" items are listed at the end.

| # | Repo place | What it assumes | 1.0 fact |
|---|---|---|---|
| 1 | `models/driving_supercombo.onnx` | model of 2026-09-14 (`64f9b47`, v0.11.2) | newer file, see Q1; weights and graph differ |
| 2 | `core/opcore.h:18` `OP_OUT_LEN 2576`; `ios/OpenpilotPhone/ModelRunner.swift:14` `outLen = 2576`; `core/tests/test_driver.c:4`; `core/tests/test_opcore.py:23,73,202,246` | 2576 outputs | 2580 |
| 3 | `core/opcore.c:158-175` hard-coded offsets: plan 1576, lane_lines 117, lane_lines_prob 645, road_edges 653, lead 917, lead_prob 1061 | old slice order | new offsets in the Q1 table (plan 917, lane_lines 0, lane_lines_prob 528, road_edges 536, lead 1907, lead_prob 2051) |
| 4 | `core/tests/oracle/oracle.py:15-18` `SLICES` | old slice order, no `action` | see Q1 |
| 5 | `core/opcore.c:175-203`, `core/tests/oracle/oracle.py:get_action` (plan branch only) | accel and curvature always from the plan | `modeld.py` uses the `action` slice when present; divisor `max(2.5, v_ego)**2` |
| 6 | `ios/OpenpilotPhone/ModelRunner.swift:208-209,224-225` | `state_desire_q` 100x1x8, `state_feat_q` 96x1x512 | 132x1x8 and 128x1x512 |
| 7 | `scripts/verify_coreml_mac.py:18-19`, `scripts/verify_lean.py:37`, `scripts/try_coreml.py:16-20`, `scripts/try_onnx2torch.py:22`, and the `np.zeros((100,1,8))` / `(96,1,512)` lines in `experiments/real_footage/{build_reference,sensitivity}.py`, `experiments/phone_errors/pe_common.py:119`, `experiments/weight_compression/quantize_study.py:42`, `experiments/aneforge/run_preflight.py:224`, `experiments/kernel_fusion/05_fused_block.py:63`, `experiments/ane_variants/verify_variants.py:45` | old state shapes | new state shapes |
| 8 | `scripts/make_lean.py:36-37` | graph node names `model/sub`, `model/div`, `model/_to_copy`; asserts `[1,12,128,256]` reshape | RAN: `make_lean.py` on the 1.0 file fails with `KeyError: 'model/sub'` (names are `sub`, `div`). The frame selection itself (frames 0 and 4 of 5) is unchanged (RAN `trace_inputs.py`). |
| 9 | `experiments/ane_variants/rewrites.py:117-129,262-267`, `verify_variants.py:72` (`outputs[:, 1064:1576]` as the feature row, `state_feat_q [96,1,512]`, rows 64..92) | old graph and layout | the feature row is `outputs[:, 2066:2578]`; queue is 128 rows; node names differ. I did not test whether these rewrites apply. |
| 10 | `fixtures/outputs_f32.bin`, `fixtures/real_outputs_f32.bin`, `reference/*.npz` | outputs of the old model, `[40,2576]` | not valid references for the 1.0 model. `fixtures/*_frames_u8.bin` (model inputs) are still valid inputs: the image path is unchanged (RAN, below). |
| 11 | `coreml/driving_supercombo.mlpackage` | converted from the old model | would have to be reconverted (nothing run) |
| 12 | `experiments/big_model/RESULTS.md` | big pkl 767,228,907 B (`b4dead3e...`), tinygrad `ec91b74...`, master `edde587a`, "small model has no `action` field", small `state_desire_q (100,1,8)`, `state_feat_q (96,1,512)` | big pkl is now 764,648,487 B (`165e00a3...`), tinygrad pin `9ae5c0b`, small model has `action`, small queues 132 / 128 rows. The same file also notes 0.11.2's big pickle was 799,950,476 B (`b3864072...`, from `git show v0.11.2:...`, READ pointer). |
| 13 | `README.md` "Fixed speed (15 m/s) and constant desire" | | `modeld` feeds desire only on a pulse; `action_t` as above. The README describes what the app does, not an upstream claim, so nothing is out of date there. |

### Unchanged (checked)

- Model input names, dtypes, `new_img`/`desire`/`traffic_convention`/`action_t`/`state_img_q` shapes, 20 Hz, image history = frames 0 and 4 of 5, normalisation `(x-127.5)/63.75`.
- Warp algorithm and `get_warp_matrix` (`core/opcore.c:21-66` and `warp_plane`), camera intrinsics constants (Q6), model-frame constants.
- `parse_model_outputs.py` logic (our `core/opcore.c` sigmoid/mdn handling and oracle parser are identical in source to HEAD).
- Plan-branch formulas in `drive_helpers.py` (`get_accel_from_plan`, `get_curvature_from_plan`, `should_stop`, `smooth_value`): byte-identical to our oracle copy.
- `DT_MDL`, `LONG_SMOOTH_SECONDS = 0.3`, `LAT_SMOOTH_SECONDS = 0.0`, `MIN_LAT_CONTROL_SPEED = 0.3`.

---

## Q4. Autospeed: what drives speed and acceleration

READ in `openpilot/selfdrive/controls/lib/longitudinal_planner.py`, `curve_speed.py`, `accel_boost.py`, `longitudinal_mpc_lib/long_mpc.py`, `openpilot/selfdrive/controls/controlsd.py`, `openpilot/selfdrive/selfdrived/selfdrived.py`, compared with `v0.11.2` by `git diff` (RAN).

**Chain at HEAD.**
1. `modeld.get_action_from_model` produces `modelV2.action = {desiredCurvature, desiredAcceleration, shouldStop}`. With the 1.0 small model: `desiredAcceleration = smooth(action[0,1])`, `desiredCurvature = action[0,0]/max(2.5,v_ego)**2`, `shouldStop = should_stop(v_ego, action[0,1])`. With a model without `action` it comes from the plan (Q3).
2. `LongitudinalPlanner.update` builds three candidates and takes the minimum acceleration (`min(candidates, key=a)`):
   - **MPC**: the long MPC fed by radar leads and, when `CP.openpilotLongitudinalControl`, by `modelV2.leadsV3[0]` and `[1]` (`long_mpc.process_lead`: model lead acceleration `.a` is used when the radar lead's `modelProb > 0.5`). The result goes through `get_accel_from_plan`.
   - **cruise**: `get_cruise_accel(v_cruise, ...)`; `v_cruise` is the set speed. Release notes: "the set speed is treated as a maximum speed".
   - **e2e**: `modelV2.action.desiredAcceleration + curve_offset`, then `AccelBoost.update(...)`.
3. `shouldStop = any(candidate should_stop)`; the model's `action.shouldStop` is one of them.
4. `curve_speed.py` (new): from `modelV2.position.t`, `velocity.x`, `orientationRate.z` (plan outputs), it sets `-0.5 m/s^2` offset when the predicted lateral acceleration `v*yaw_rate - g*roll` reaches 2.8 m/s^2 within 6 s; the offset changes by at most 0.5 m/s^3.
5. `accel_boost.py`: uses `modelV2.position.x[-1]/position.t[-1]` (plan distance over 10 s) minus current speed as a "plan ahead" gate, to add a personality-dependent boost to positive e2e acceleration. Uses `selfdriveState.personality`.
6. Lateral: `controlsd.py:126` `new_desired_curvature = model_v2.action.desiredCurvature if CC.latActive else self.curvature`; `selfdrived.py:443` uses `action.desiredCurvature` for the lateral-acceleration check; `selfdrived.py:452` uses `meta.hardBrakePredicted` for the model FCW.

**What is consumed now that was not at v0.11.2** (READ `git diff v0.11.2 HEAD`):
- e2e candidate is always in the min (`candidates` now has three fixed entries). At v0.11.2 it was appended only `if sm['selfdriveState'].experimentalMode`. `experimentalMode` no longer appears in `controls/` or `selfdrived/` at HEAD (RAN `grep`). The gate was removed in `0d57eadd` (2026-10-16, "Remove obsolete Chill mode code"; planner diff read).
- `modelV2.leadsV3[0..1]` into the MPC: `mpc.update(sm['modelV2'], ...)` when `openpilotLongitudinalControl`; at v0.11.2 `mpc.update(sm['radarState'], ...)` took only radar. Also `leadTwo` is used (`34a5c246`, 2026-11-30).
- `CurveSpeed` (commit `21f7747d`, 2026-11-16, "Gentle slowdown for upcoming curves (#39307)"): `modelV2.position`, `velocity`, `orientationRate` and `vehicleParameters.roll`.
- `AccelBoost` takes `modelV2.position` and `selfdriveState.personality` and a `curve_offset` (older signature took `output_a_target_mpc, a_cruise`).
- No longer consumed: `modelV2.meta.disengagePredictions.gasPressProbs` (the "allow throttle" logic and `allowThrottle` / `accelBoost` fields were removed from `longitudinalPlan`); `carControl.orientationNED` coast accel; steering angle for the cruise lateral limit.
- Not new: `modelV2.action` itself, `shouldStop` and `get_accel_from_plan` existed at v0.11.2 (`action` branch existed in `get_action_from_model` for big models).
- `desired_acceleration` and `should_stop` still exist under those names (`get_accel_from_plan`, `should_stop` in `drive_helpers.py`); I found no successor with another name.

Whether the plan still matters for a standalone port: the small model's `action` output drives the e2e acceleration and the curvature in `modeld`; the plan (position, velocity, orientationRate) still feeds `curve_speed`, `accel_boost` and the MPC/UI. This is what the source does; it is not advice.

---

## Q5. Big model

**Formats shipped.** In git: only a tinygrad pickle plus two warp pickles (READ `openpilot/selfdrive/modeld/models/`). Pointers at HEAD (all downloaded, sha256 verified, RAN):

| File | oid | bytes |
|---|---|---|
| `big_driving_tinygrad.pkl` | `165e00a350b6361bf8fb06c296fb8e5f1f5b65464b48836bb88080f32d2b1ed0` | 764,648,487 |
| `big_driving_warp_1344x760_tinygrad.pkl` | `03e239d1ab9775c3e329a181199b0f9e5b0e905c0e891c67e86722827308c879` | 463,324 |
| `big_driving_warp_1928x1208_tinygrad.pkl` | `1e8b4e7be07b2b3040a33c0abdd9798b55514ee9bae2069c9babdec506cdd360` | 463,325 |

The big pickle pointer is the same at tag `v1.0` and at HEAD. It changed 12 times between `v0.11.2` and HEAD (`git log`); last model change `83fa09b` 2026-12-08 "Springbock model (#39609)". The `v0.11.2` file was 799,950,476 B (oid `b3864072...`).

**Is an ONNX obtainable?** For the current model: not in git at HEAD, and I found no other source. The big ONNX `openpilot/selfdrive/modeld/models/big_driving_supercombo.onnx` was in git until `6080cc61` (2026-09-16, "Use a precompiled eGPU driving model (#38930)"; commit text: "Precompile the existing master driving model; use the unchanged master ONNX (SHA-256 6fee5937...)"). That last ONNX (oid `6fee5937923c74848df4a63f6239eb6331c6274dd4bdb7a5d6ec0388a8b543d5`, 766,018,462 B) is still downloadable from the same LFS bucket (RAN, sha256 verified). It is an older big model (checkpoint `b9facbcc-4d47-410e-b3ce-dfcbad12ba92/56320/1a421175-db71-4e3d-9d62-e2166421b02b/12864`) than the pickle at HEAD (checkpoint `f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/96459b27-133d-440c-9c50-3eb0f95bcb58/32768`). I did not search huggingface beyond the LFS bucket.

**Inputs and outputs of the current big pickle** (RAN `analyze_big_pkl.py`: allowlisted unpickler for 16 tinygrad classes only, weights replaced by placeholders, no device opened; `analyze_big_1_0.txt`; static globals in `inspect_big_1_0.txt` via `pickletools`, no `pickle.load`):

| name | shape | dtype |
|---|---|---|
| in `new_img` | (2,6,128,256) | uint8 |
| in `desire` | (8,) | float32 |
| in `traffic_convention` | (1,2) | float32 |
| in `action_t` | (1,2) | float32 |
| in `state_img_q` | (2,5,6,128,256) | uint8 |
| in `state_desire_q` | (132,1,8) | float32 |
| in `state_feat_q` | (128,1,16384) | float32 |
| out `outputs` | (1,18452) | float32 |
| out `next_state_img_q`, `next_state_desire_q`, `next_state_feat_q` | same as inputs | |

All specs are on device `AMD`. Output slices: same layout as the 1.0 small model for everything up to `action` (2062:2066), then `hidden_state` 2066:18450 (16384 values), `pad` 18450:18452. The old big ONNX (`6fee5937`) has the same input and output shapes and slices (RAN `inspect_old_big_onnx.txt`).

Other measurements of the current pickle (RAN): 584 out-of-band weight buffers, 763,844,556 bytes; opcode stream 795,675 B; HCQ (tinygrad's hardware command queue) capture with 469 kernel launches; sum of the compiler's `Estimates` per step: 9.62e10 ops, 6.97e9 B load/store, 1.21e9 B memory (static estimates, not runtime counters). The pickle contains no kernel source: it is a recorded AMD command stream (binary blobs) plus LLVM helper programs (device strings `AMD`, `CPU`, `LLVM`); it needs the AMD GPU on USB (READ the experiment `experiments/big_model/RESULTS.md` for the earlier version of the same finding; the format changed slightly: the class `CustomFunction` is gone and `NativeInfo` is new, `CallInfo.hcq` instead of `.aux`).

**Old big ONNX** (RAN `inspect_old_big_onnx.txt`): 837 nodes, ops include 132 MatMul, 85 LayerNormalization, 56 Gelu, 41 Conv; fp16 initializers 577 with 381,590,468 elements (about 0.38 billion); 8 bool initializers (663,552 elements). Opset 20 plus a custom domain `org.tinygrad` v1 (one `Contiguous` node). Release notes say the 0.11.2 big model has 880M parameters (READ `RELEASES.md`); I did not reconcile that with the 381.6M fp16 weight elements in this older ONNX or the 763.8 MB of buffers in the current pickle (about 381.9M fp16 elements if all are fp16; dtype not read). Not determined.

**Devices:** AMD GPU behind the chestnut (Q2). The pickle is compiled for `AMD` and does not run on `QCOM`, `METAL` or CPU (the earlier experiment tried CPU and got a JIT args mismatch; not repeated).

---

## Q6. calibrationd, camera constants, model-frame constants

All compared with `v0.11.2` (RAN `git diff`) and with our repo.

| Item | Change | Our copy |
|---|---|---|
| `common/transformations/camera.py` (`DEVICE_CAMERAS`, `_ar_ox_fisheye`, `_os_fisheye`, `_os_config`, `_ar_ox_config`) | none since v0.11.2; byte-identical to `core/tests/oracle/upstream/camera.py` | `experiments/real_footage/rf_common.py:camera_config` has the same numbers (focal 1522*3/4, 567/4*3, 2648, 567; 1344x760 and 1928x1208) |
| `common/transformations/model.py` (`MEDMODEL_INPUT_SIZE=(512,256)`, `medmodel_fl=910`, `MEDMODEL_CY=47.6`, `sbigmodel_fl=455`, cy `0.5*(256+47.6)`, `get_warp_matrix`) | none; identical to upstream copy | `core/opcore.c:21-60` uses 910, 47.6, 455, `0.5*(256+47.6)`, 256 |
| `orientation.py`, `transformations.py`, `coordinates.py` | none | identical copies |
| `locationd/calibrationd.py` | three small changes since v0.11.2: `ef03ef8` (2026-10-27) clears `CalibrationParams` when the car fingerprint changes (reads `CarParamsPrevRoute`); `371e4ef` (2026-10-28) "use first block to only seed warp" (`self.seeded`); `8ba9f4b` (2026-10-28) no reset on "mock" fingerprint. Also the spread-too-high reset no longer passes `valid_blocks=1`, and `calPerc` includes `seeded`. | `experiments/calibration/cal_common.py:75-155` (`Calibrator`) already contains the `seeded` logic, `reset(self.rpys[block_idx-1], smooth_from=self.rpy)` without `valid_blocks`, and the new `calPerc` formula (compared line by line, READ). Constants (`MIN_SPEED_FILTER`, `MAX_VEL_ANGLE_STD`, `MAX_YAW_RATE_FILTER`, `MAX_HEIGHT_STD`, block sizes, spread limits, `PITCH_LIMITS`, `YAW_LIMITS`) equal HEAD. The fingerprint-change reset is device/car logic with no counterpart in the port. |
| `locationd/helpers.py` | `get_valid_percent` rewritten (`min(*(...), 100)`); not used by calibrationd | n/a |

Nothing in `experiments/calibration/` is out of date apart from its dependence on the old model's output offsets for `pose`, `wide_from_device_euler`, `road_transform` (old slices 87:99, 99:105, 105:117 become 887:899, 899:905, 905:917 in the 1.0 model). calibrationd takes those from `cameraOdometry` (filled by `fill_pose_msg`, unchanged).

---

## Q7. Old versus new small model on the committed real-frame fixture

**RAN** `compare_models.py` (log `compare_models.log`, onnxruntime 1.32.0 CPU, numpy 2.5.5; both models fp16 as shipped). Inputs: `fixtures/real_frames_u8.bin` (40 steps, 2 cameras), desire zeros, traffic `[1,0]`, `action_t [0.2,0.5]`, state from zeros and carried (each model with its own state shapes). `v_ego` is not in the fixture; I used 15 m/s fixed, as the app does. Each model is parsed with its own `output_slices`. The repo's oracle parser and `get_action` are used for the plan branch; for the new model the `action` branch is replicated from `modeld.py`.

Compatibility: the image input and the other 4 inputs match. The two state inputs have different sizes (zero-filled, carried by the harness), the output length differs and the layout is different. The model can be run, but `core/opcore.c`, the Swift runner and the Core ML package cannot consume it without the changes in Q3's table (that is the blocker for the existing pipeline; the experiment above sidestepped it by parsing by name).

Sanity: old model fp16 in ORT versus the committed float32 reference outputs: worst element difference 0.2410, mean 0.00100 (the README gives mean about 0.001).

All 40 steps and steps 20..39 (the first steps run with a zero-filled history and cold recurrent state, so I show both). `|d|` is the absolute difference between old and new per step; mean and worst over steps.

Old (plan branch) versus new using the `action` branch, which is what `modeld` 1.0 does:

| Quantity | steps 0-39 mean / worst | steps 20-39 mean / worst | old mean | new mean (steps 20-39) |
|---|---|---|---|---|
| desired curvature (1/m) | 0.00026 / 0.00116 | 0.00022 / 0.00035 | 0.00054 | 0.00035 |
| desired acceleration (m/s^2) | 0.13786 / 0.36523 | 0.05213 / 0.09473 | -0.09642 | -0.14116 |
| plan x at 10 s (m) | 12.52 / 32.25 | 5.78 / 11.75 | 163.13 | 166.69 |
| plan y at 10 s (m) | 1.607 / 6.930 | 2.321 / 6.930 | 3.183 | 5.004 |
| plan speed at 10 s (m/s) | 1.311 / 2.914 | 0.861 / 1.648 | 15.78 | 16.50 |
| lane-line probability (mean of 4 lines) | 0.0614 / 0.3555 | 0.0605 / 0.3385 | 0.555 | 0.594 |
| lead probability | 0.0336 / 0.2724 | 0.0020 / 0.0077 | 0.997 | 0.999 |

The "old mean" column is for steps 20-39. Old versus new with both on the plan branch gives the same position, lane and lead rows, curvature 0.00027 / 0.00136 (all steps) and acceleration 0.1536 / 0.3723 (all steps), 0.1874 / 0.3723 (steps 20-39).

Within the new model, `action` branch versus its own plan branch: curvature mean 0.00015, worst 0.00034; acceleration mean 0.286, worst 0.471 (m/s^2, all steps).

Limits of this measurement: 40 steps (2 s) of one clip; state starts cold; fixed 15 m/s; one runtime and one precision (fp16 in ORT). Earlier notes in this repo found fp16 runs not reproducible across environments (`experiments/real_footage/RESULTS.md`); I did not repeat that check here. The two models are different networks, so differences are model differences, not numeric error; there is no ground truth in this experiment.

---

## Q8. tinygrad pin and panda

**tinygrad.** Pin `9ae5c0bd3d41b172e156ad3298b7be17d9321afe` (2026-11-27), both at tag `v1.0` and master (v0.11.2 pinned `02e698160eed...`). Search of the tree at the pin (RAN `grep`): no `ANE`, "neural engine", Core ML or MLCompute support code. The only hit is `test/external/external_model_benchmark.py:93`, which names onnxruntime's `"CoreML"` execution provider when benchmarking on macOS (not tinygrad backend code). Apple-related code at the pin: `tinygrad/runtime/ops_metal.py` (Metal backend, `METAL` device), and `extra/usbgpu/tbgpu/installer/` + `extra/setup_tinygpu_osx.sh` ("TinyGPU.app", a macOS DriverKit extension for external GPUs; the setup script imports `APLRemotePCIDevice`, which does not exist in the pinned `tinygrad/runtime/support/system.py`, so that script is out of step with the pin). `modeld/SConscript` on macOS uses `DEV=METAL HCQ_RUNTIME_DEV=CPU:CLANG JIT=2` (READ), i.e. Metal plus a CPU helper. Nothing for the Neural Engine.

**panda / safety.** Panda pin is the same at 1.0 and master (`2ac5253`), different from v0.11.2 (`a591951`); the diff is 101 files, mostly tests (`git diff --stat`, RAN). Host-visible protocol facts (READ): the host sends the heartbeat with vendor control request `0xf3` (`Panda::send_heartbeat(engaged)` in `selfdrive/pandad/panda.cc`, `Panda.send_heartbeat` in `python/__init__.py`), and sets the safety mode with `0xdc` (`set_safety_model(model, param)`); both request codes are unchanged. `pandad.cc` calls `send_heartbeat(engaged)` from `process_panda_state`. Firmware (`board/main.c`) counts heartbeat ticks in its 1 Hz tick: it goes to SILENT (and power save) after `HEARTBEAT_IGNITION_CNT_ON 5` ticks without a heartbeat when ignition is on, `HEARTBEAT_IGNITION_CNT_OFF 2` when off; unchanged constants. Changes between the two panda pins: heartbeat state moved into a `safety` struct (`safety_heartbeat()`, `safety_heartbeat_check()`, `safety.heartbeat_engaged`), a new health flag `HEALTH_FLAG_HEARTBEAT_DISABLED` (bit 9, Python `heartbeat_disabled`), a way to disable the heartbeat check for use outside openpilot (`set_heartbeat_disabled()`, request `0xf8`; sending a heartbeat re-enables checks), a firmware self-test driver (`board/drivers/self_test.h`), and `case 0xea`..`0xf5` labels appear in the `board/main_comms.h` diff (they may be re-indentation only; not checked). `pandad` itself dropped its reconnect-on-unhealthy logic (`check_connected`, `comms_healthy`; `git diff v0.11.2 HEAD`). Whether a host's heartbeat or safety set-up changed in practice: the request codes and the 5 s / 2 s timeouts did not.

---

## What was skipped or not established

- Release-branch contents (`release-mici`, `release-tizi`, `release-chestnut`) were not read; only tag `v1.0` and master.
- Big model: not executed; no runtime, no timing; parameter count not reconciled with the 880M in the release notes; dtype mix of the 584 buffers not read.
- No source for the "Scarab" name besides the commit message. Cause of the 2-byte file difference to Crumbly Cheddar not found.
- Core ML conversion and the iOS app were not run or rebuilt against the 1.0 model (no Mac here); the table in Q3 lists what depends on the old layout.
- Meaning of `action[2]`, `action[3]` unknown; no consumer found in `modeld.py`.
- The Q7 numbers cover 40 steps of one clip at a fixed 15 m/s.

## Files in this directory

| File | What |
|---|---|
| `inspect_onnx_struct.py` | inputs, outputs, op histogram, initializer dtypes, metadata of ONNX files |
| `decode_slices.py` | decodes `output_slices` with a restricted unpickler (only `builtins.slice`) |
| `trace_inputs.py` | where each graph input goes (image path, state queues) |
| `compare_models.py`, `compare_models.log`, `compare_models_summary.npz` | Q7 run and per-step quantities |
| `analyze_big_pkl.py`, `analyze_big_1_0.txt`, `inspect_big_1_0.txt` | static, allowlisted look at the big pickle |
| `inspect_ours_vs_1_0.txt`, `inspect_small_history.txt`, `inspect_old_big_onnx.txt` | outputs of `inspect_onnx_struct.py` |

Downloads (not in the repo): `/tmp/claude-0/s/536842093369/scratchpad/op1/dl/` (small ONNX files, big pickle, warp pickles, old big ONNX), openpilot clone `.../op1/oprepo`, tinygrad `.../op1/tg`, panda `.../op1/pnd`, venv `.../op1/venv`. Python reading downloaded files ran with `-I`. The venv has a `.pth` pointing at the pinned tinygrad checkout so `analyze_big_pkl.py` can import its classes.
