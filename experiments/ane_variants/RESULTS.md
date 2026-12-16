# ANE-oriented variants of the lean driving model

Eleven ONNX graphs derived from the lean float32 model (`models/driving_supercombo_lean_fp32.onnx`, the model the app ships as
`coreml/driving_supercombo.mlpackage`), each converted to a Core ML package with the project's existing route, so that someone
with an iPhone or a Mac can time them against each other. **Nothing here measures speed, and nothing ran on a Neural Engine or in
Core ML**: what was checked is (a) the ONNX graphs against both references with onnxruntime in float32, (b) the structure of the
resulting MIL programs, (c) ANEForge's static importer and preflight. No variant is claimed to be faster.

> **Note (2026-12-16).** Everything from here to the section "openpilot 1.0 model" at the end measured the openpilot v0.11.2 small model, with the
> scripts as they were at commit 5856dc7 (`git show 5856dc7:experiments/ane_variants/rewrites.py` etc.). The scripts in this directory now work on
> the openpilot 1.0 small model; their results are in the last section. The old numbers are kept unchanged.

Reproduce everything from `models/driving_supercombo_fp32.onnx` with one command (about 45 minutes on 4 cores):

    PY=<python with numpy onnx onnxruntime torch onnx2torch coremltools> REAL_REF=<real_reference_fp32.npz> ANEFORGE=<ANEForge clone> \
      sh experiments/ane_variants/run_all.sh

(`REAL_REF` and `ANEFORGE` are optional; without them the 600-step real check, the precision controls and the ANEForge step are skipped.)
Outputs go to `models/variants/` (git-ignored): `*.onnx`, `*.mlpackage` (plus `*_io16.mlpackage`), `verify.json`, `coreml.json`,
`aneforge.json`, `controls.json`, `fp16_exactness.json`, `summary.md`. Nothing outside `experiments/ane_variants/` and `models/variants/`
was touched; `coreml/driving_supercombo.mlpackage`, the app, CI, `fixtures/`, `core/` and `scripts/` are unchanged (the scripts
there are imported or re-run, not edited). Nothing was committed.

## Result table

All numbers below were produced by `run_all.sh` in this session (`models/variants/summary.md` is the generated version).

- "max diff" is the largest |outputs - reference outputs| over all steps and all 2576 outputs, onnxruntime float32 CPU, recurrent state carried
  (by the model, or by the script when the variant moves the queues to the app). Synthetic reference: 40 steps with a desire pulse.
  Real reference: 600 steps of road footage. Output values reach 260, so 1e-3 is about 4e-6 relative.
- "MIL ops" are the operations of the converted Core ML program, counted from the package's protobuf: total including `const`, and without `const`.
  The lean package as shipped and the same ONNX converted again here have identical counts (1029 / 326), so the counts are comparable.
- ANEForge columns: native / rejected for A13, A14, A15, A16 (the only families it offers; its docs fold every A17/A18 chip into A16 and it
  knows no A19). All variants that import report 0 rejected, 0 decomposed, 0 oversize for all four; the native count was identical for the four families.

| variant | what it is | max diff synthetic | max diff real | MIL ops total / without const | vs lean (without const) | ANEForge imports whole model | ANEForge native / rejected (A13=A14=A15=A16) | drop-in for the app |
|---|---|---|---|---|---|---|---|---|
| base | lean model as shipped | 0 | 0 | 1029 / 326 | 0 | no: GatherND, Where, Concat with a constant | - | yes |
| A | the three non-importable nodes replaced | 0 | 0 | 1027 / 326 | 0 | **yes** (all 3 outputs) | 554 / 0 | yes |
| B | input normalisation folded into the stem conv | 3.97e-04 | 1.16e-03 | 1029 / 325 | -1 | no (same 3 nodes) | - | yes |
| C | every Gemm and the transformer as 1x1 convs, channel-first | 1.37e-04 | 1.37e-04 | 1440 / 323 | -3 | no (GatherND, Concat) | - | yes |
| D | queues kept by the app | 0 | 0 | 985 / 311 | -15 | no (Where, Concat) | - | **no** (inputs and outputs change) |
| E | other exact simplifications (no weight folds) | 5.34e-05 | 7.63e-05 | 996 / 315 | -11 | no (Concat) | - | yes |
| E_fold | E plus two weight folds | 6.10e-05 | 1.83e-04 | 992 / 313 | -13 | no (Concat) | - | yes |
| ALL_DROPIN_noB | A + C + E | 1.60e-04 | 1.53e-04 | 1415 / 314 | -12 | **yes** | 547 / 0 | yes |
| ALL_DROPIN | A + B + C + E | 3.74e-04 | 1.16e-03 | 1415 / 313 | -13 | **yes** | 551 / 0 | yes |
| ALL_noB | A + C + D + E | 1.60e-04 | 1.53e-04 | 1378 / 300 | -26 | **yes** | 531 / 0 | **no** (as D) |
| ALL | A + B + C + D + E | 3.74e-04 | 1.16e-03 | 1378 / 299 | -27 | **yes** | 535 / 0 | **no** (as D) |

Float16 packages with float16 inputs (`*_io16.mlpackage`, made for base, ALL_DROPIN_noB and ALL_noB): the 5 (or 4) `cast` ops that the converter
puts at the float32 inputs disappear (326 -> 321 without const for base; 314 -> 309; 300 -> 296). That changes the interface: the app would have
to hand over Float16 multi-arrays. Core ML's outputs are float16 in every package, the shipped one included.

How to read the diffs: the lean model gives 0 against the reference (bit-identical). A, D and the pure data-movement parts give exactly 0.
Everything else sums in a different order or folds a constant, which changes float32 rounding. The yardstick for that is a control: the lean model with
every stem-conv weight multiplied by (1 + u * 2^-24), u uniform in [-1, 1] (a different but equally valid rounding), drifts from the reference by
2.98e-04 / 4.88e-04 (synthetic / real); the same on all weights: 5.15e-04 / 6.87e-04. The onnx2torch module that coremltools converts, run in
float32 on 3 steps, differs from the reference by 1.8e-04 for the unchanged lean model, and by 1.0e-04 to 2.4e-04 for the variants. So every diff
in the table is of the size that re-rounding alone produces; the B-containing variants are at the top of that range (1.16e-3 at the worst step of 600, on an output of value 124;
the control's worst was 6.9e-4, one random draw each). It is above the roughly 1e-5 expected in the brief, even at 40 steps, but the control (every stem weight re-rounded by one float32 ulp or less) already gives 3.0e-4 at 40 steps, so 1e-5 was too optimistic
for this network (60+ layers, outputs up to 260, recurrent state). I did not accept the numbers as noise without that control, and I did not find a bug behind them (the variants that only move data are exactly 0, and the stem fold was checked in isolation, below).

## The float16 caveat (important, found late)

The shipped model's weights are float16 numbers stored as float32, and the Core ML package stores float16 weights, so any rewrite that
keeps every weight bit-for-bit loses nothing in conversion. A rewrite that **folds a constant into weights** produces float32 numbers that are not float16
numbers; float16 storage rounds them. `fp16_exactness.py` counts this per variant (of 30.0 million weight elements):

| variant | weights not exactly float16 |
|---|---|
| base, A, C, D, E, ALL_DROPIN_noB, ALL_noB | 0 |
| B, ALL_DROPIN, ALL | 13,845 (the stem conv: w/63.75 and the new bias) |
| E_fold | 3,124,219 (10.4%: 12 layer-scale folds and 2 output-scale folds) |

`precision_controls.py` rounds each variant's weights to float16 (activations stay float32) and runs the 40 and 600 reference steps:

| variant (weights rounded to float16) | max diff synthetic | mean diff synthetic | max diff real | mean diff real |
|---|---|---|---|---|
| ALL_DROPIN_noB | 1.60e-04 | 1.1e-06 | 1.53e-04 | 7.0e-07 (unchanged from float32: nothing to round) |
| B | 0.511 | 3.2e-03 | 0.694 | 7.9e-04 |
| ALL_DROPIN (= ALL) | 0.511 | 3.2e-03 | 0.694 | 7.9e-04 |
| E_fold | 0.329 | 3.1e-03 | 0.208 | 6.1e-04 |

So folding the normalisation into the first conv (B) is exact in float32 but **not free in a float16 package**: it adds float16 rounding of 13.8k stem weights,
worth a worst-case 0.5 to 0.7 and a mean of 8e-4 to 3e-3 on outputs that reach 260. For scale (README and `experiments/gelu_sensitivity`): float16 alone
already gives worst 1.7 / mean 0.010 in onnxruntime and worst 2.4 / mean 0.017 in Core ML on macOS 15 (synthetic frames). So B adds less than the float16
noise that is there anyway, but it is a real change, which is why the `_noB` variants exist (they are the ones whose float16 package is, weight for weight,
the same network as the shipped one), and why the layer-scale and output-scale folds are in a separate `E_fold` instead of in E and ALL.
One more fold was tried and removed for the same reason: folding the attention score scale 0.125 into the query weights is exact in float32 (power of two)
but pushes 1091 weights into float16's subnormal range, so the scale stays a `Mul` on the scores.
This is an emulation of weight storage only. It does not model float16 activations, and Core ML's float16 behaviour on a device is not something I could run.

## What each variant does

Everything is an ONNX rewrite of the lean graph (`rewrites.py`, driven by `make_variants.py`; each rewrite asserts the structure it expects).

**A. Replacements for what ANEForge's importer cannot take.** The lean graph has 3 such nodes (of the 5 in the earlier analysis of the full model, the 2 stepped
Slices belonged to the image-queue bookkeeping that `make_lean.py` removed; the remaining stride-4 Slice on the 96-row feature queue imports fine because 96 is divisible by 4).
(1) `GatherND` with constant indices -9..-1 on 25 rows -> `Slice[16:25]`: pure data movement, bit-identical. (2) `Where(causal mask, -inf, scores)` -> `Add(scores, bias)`,
bias -60000 where masked, 0 elsewhere; exact because x + 0 = x and exp(-60000 - max) is exactly 0 in float32 and float16, as long as no row is fully masked (asserted; the
diagonal is never masked). -60000 instead of -inf so float16 hardware never sees an infinity. (3) `Concat` with a constant all-zero `[1,2]` operand -> the preceding `Gemm`
(the desire-state head) gets two extra output rows with weight 0 and bias 0, which output 0*x + 0 = 0. Verified 0.0 on both references, and ANEForge imports all three outputs.

**B. Normalisation folded into the stem conv.** `Cast -> Sub(127.5) -> Div(63.75) -> Conv(3x3, stride 2, pad 1)` becomes `Pad(127.5) -> Conv(pad 0)` on the raw
0..255 input with weights w/63.75 and bias b - sum(w * 127.5/63.75). A plain fold with zero padding is wrong at the image border (the original pads the *normalised* image with 0,
which is raw 127.5): measured on a real frame (`check_stem_fold.py`, against a float64 evaluation of the original) the naive fold is off by 57.8 at the border, the
original float32 sequence by 5.5e-5, the shipped fold by 1.3e-4 (max |output| 94). The input stays raw 0..255 float32, so it is drop-in. In the MIL program the
`sub` is gone and a `pad` is added: 325 vs 326 ops, not a reduction in any meaningful sense. The `cast` ops are not the model's: they are the converter's float32-input casts.

**C. Fully connected layers as 1x1 convolutions on channel-first tensors.** All 82 `Gemm` become `Conv` 1x1 on `[1,C,1,1]`; the vector path between them runs in 4D, so the
`Reshape` before the first Gemm and the `Unsqueeze`s disappear, and one `Reshape` returns `outputs` to `[1,2576]`. The temporal transformer (9 tokens x 512) is rebuilt from the same weights
as Apple's (B, C, 1, S) form: tokens `[1,512,1,9]`, every linear a 1x1 conv, LayerNorm written out over channels (mean, subtract, square, mean, add eps, rsqrt, multiply, then
x*gamma+beta; coremltools fuses the `rsqrt` form into a single `layer_norm` op, the `sqrt`+`div` form it does not, so `convert_variants.py` fuses `Sqrt`+`Reciprocal` into `torch.rsqrt` at trace time only),
the 8 heads a reshape of the channel axis, a masked softmax. MIL: 144 `conv` and 0 `linear`; `layer_norm` 2. Non-const ops 323, 3 fewer than lean; reshape 12, transpose 4, slice 6 (lean: 7, 6, 9 + 3 squeeze + 3 expand_dims). Drop-in.

**D. Queues kept by the app.** What the model does with them (read from the graph, and the variant is bit-identical on both references, which confirms it):
- `state_feat_q [96,1,512]`: it reads rows 0,4,8,...,92 (stride-4 slice, 24 rows), keeps the last 8 of those (rows 64,68,...,92), appends the new feature vector
  (the 512 values that are also `outputs[:, 1064:1576]`, the last piece of the vision-output concat) and uses these 9 tokens. It writes `concat(q[1:], new)` back. Rows 0..63 are never read.
- `state_desire_q [100,1,8]`: it writes `concat(q[1:], desire)`, views that as `[25,4,1,8]` and takes the max over each group of 4, giving 25 x 8 values.
So the model needs only 8 feature rows and the already-shifted desire queue as inputs, and returns only `outputs`.
D's interface (names/shapes, float32): `img_stack [1,24,128,256]` as before; `desire_q [1,25,4,8]` = the app's `[100,1,8]` ring *after* it appended this step's desire (same bytes, new shape);
`traffic_convention [1,2]`, `action_t [1,2]` as before (`action_t` is unused by the model in every variant); `feat_hist [1,8,512]` = rows 64,68,...,92 of the app's 96-row ring, oldest first.
Output: `outputs [1,2576]` only. After predicting, the app drops row 0 of the feature ring and appends `outputs[1064:1576]`. `desire` is no longer an input.
ALL and ALL_noB use channel-first layouts instead: `desire_q [1,200,4,1]` with element (g,c,k) at (g*8+c)*4+k = ring[4g+k][c] (one `ReduceMax` over H straight into the first 1x1 conv; the app writes a
transposed copy of 800 floats), and `feat_hist [1,512,1,8]` with element (c,j) at c*8+j = ring[64+4j][c] (the app writes a transposed copy of 4096 floats). `verify_variants.py` is the reference implementation of
this app side. A cheaper option not built: the history rows only enter through the per-token `feats_encode` MLP, so the app could cache the *encoded* rows and the model encode one row instead of nine.
It was left out because it changes what the carried state means.

**E. Other exact simplifications** (all bit-identical except where stated): remove the 6 float32->float32 `Cast`s and 3 `Identity`s; remove `Clip(min=0)` on a vector norm (a norm is >= 0); let the norm `Div`
broadcast instead of an `Expand`; `hidden` is exactly the last piece of the vision-output `Concat`, so the `Slice` goes, and the two nested `Concat`s that build `outputs` become one; the next-state feature row reuses `hidden`
(instead of slicing it out of `outputs` again); the 7-op detour that builds the 9 tokens from the queue (stride slice, transpose, cast, concat, transpose, GatherND, transpose) becomes `Slice(start 64, step 4)`, `Reshape`, `Concat`;
and the transformer keeps only what the final `Gather(index 8)` uses: only the last token's output is read and its causal-mask row has no masked entry, so queries, attention rows, `c_proj`, LayerNorm 2 and the MLP are computed for one token instead of nine
(keys and values still for all nine), the mask disappears, and q/k/v are three matmuls on split weights instead of one matmul + a 5D reshape/transpose/3 slices/3 squeezes. This last part changes float32 summation order (hence 5e-5 / 7.6e-5, not 0).
`E_fold` additionally folds the 12 layer-scale `Mul`s into their convs and the 2 output-scale `Mul`s into their Gemms (see the float16 caveat).
MIL result: 315 ops without const (-11); `E_fold` 313.

**ALL_DROPIN / ALL (+ `_noB`).** Composition of the above (order A, B, [D], E, token path, transformer, C; see `make_variants.py`), with E without its weight folds. MIL non-const ops 313 to 314 (drop-in) and 299 to 300 (with the queues in the app), compared with 326:
144 `conv`, 0 `linear`, 2 `layer_norm`, 3 or 4 `mul`. Layout-only operations (`reshape`, `transpose`, `squeeze`, `expand_dims`): lean 7 + 6 + 3 + 3 = 19; the drop-in
combined variants 13 reshape + 2 transpose = 15; the combined variants with the queues in the app 7 reshape and nothing else = 7.

## ANEForge (static only)

`aneforge_check.py` imports each variant once per graph output (a copy of the graph pruned to that output, because the importer reads only `graph.output[0]`), reports the importer's exception and the
per-node standalone failures, and runs `preflight` for the families it offers. ANEForge commit 34c18a7, Linux, no dylib, nothing compiled.

- base, B, C: `NotImplementedError: ONNX op 'GatherND' not supported` (B and base also have the `Where` and the constant `Concat`; the constant-`Concat` failure only shows when the other two are gone, e.g. in E:
  `AttributeError: 'numpy.ndarray' object has no attribute 'srcs'`). D: `TypeError: select expects three graph Tensors` (the `Where`). E, E_fold: the constant `Concat`.
- A, ALL_DROPIN(_noB), ALL(_noB): the whole model imports, for every output (`outputs` and, where present, `next_state_desire_q`, `next_state_feat_q`), with no workaround; preflight: A 554, ALL_DROPIN_noB 547, ALL_DROPIN 551,
  ALL_noB 531, ALL 535 native, 0 reject / decompose / oversize, the same for A13, A14, A15, A16. The counts differ because ANEForge decomposes the graph differently, so they say nothing about quality.
- ANEForge's docs say the ANE does not accept float32 or int32 program inputs and outputs (uint8, float16 accepted). The Core ML packages have float32 inputs, which Core ML converts (the cast ops above); the `_io16` packages show the
  program without them. I did not try uint8 inputs.
- "Native" means "not in ANEForge's floor table and within its dimension caps". It is not a compiler verdict, and importing says nothing about whether the imported graph computes the right numbers: that was checked on the ONNX graphs only.

## What Apple's guidance says, and how this model relates to it

Sources read (2026-11-16; the sentences below came back through a summarising fetch tool, so treat wording as close paraphrase and read the originals before quoting):

- "Deploying Transformers on the Apple Neural Engine": https://machinelearning.apple.com/research/neural-engine-transformers
- `apple/ml-ane-transformers`: https://github.com/apple/ml-ane-transformers, with `ane_transformers/reference/layer_norm.py` and `.../multihead_attention.py` (raw files on GitHub)
- coremltools guide: https://apple.github.io/coremltools/docs-guides/source/faqs.html and https://apple.github.io/coremltools/docs-guides/source/model-prediction.html

The article's four principles: (1) data format: 4D channels-first (B, C, 1, S) with the sequence on the last axis, `nn.Linear` swapped for `nn.Conv2d` (it does not say "1x1"; the reference code uses kernel size 1);
the last axis of an ANE buffer "is not packed; it must be contiguous and aligned to 64 bytes", so a singleton last axis is padded (32x at 16 bit, it says); (2) chunk large intermediates (attention split per head) for L2 residency;
(3) minimise memory copies: reshapes and transposes "are likely to trigger memory copies unless specifically handled" (their attention has one transpose, on the key, and uses `einsum('bchq,bkhc->bkhq')`);
(4) short sequences are bandwidth-bound: more batch, quantisation or pruning help. It gives no op-support table, no numeric tensor-size limits, no softmax-axis rule. The repo README adds that the optimised model has more operations (longer load/compile),
that 4 of 606 operations (embedding lookups) ran on the CPU, and a measured 2.84x for DistilBERT at sequence length 128, batch 1 on A14/M1 and later. `LayerNormANE` is mean, subtract, square, mean, add eps, `rsqrt`, multiply on BC1S, then
(x + bias) * weight; the model needs x * weight + bias, which is what the variants use. The coremltools pages say nothing about ANE-friendly graph forms; they say that with no restriction all compute units including the ANE may be used, that
flexible shapes can leave the ANE unless they are `EnumeratedShapes` (up to 128), and that the first load specialises for the device and caches it (a `FastPrediction` strategy trades a longer first load for faster predictions).
A secondary source (ExecuTorch's Core ML docs) says the ANE computes in float16 only and that `RangeDim` pushes a model to CPU/GPU; I did not find that in Apple's own text.

How the graph relates (from `mac_count.py` on the lean model: 847 million MACs, 29.9 million parameters):

| part | nodes | MMACs | share of MACs | M parameters |
|---|---|---|---|---|
| Conv 1x1 | 30 | 637.7 | 75.3% | 6.23 |
| Conv dense 3x3 (stem) | 1 | 113.2 | 13.4% | 0.01 |
| Conv depthwise / grouped | 29 | 43.2 | 5.1% | 0.22 |
| MatMul with weights (transformer linears, 9 tokens) | 6 | 33.0 | 3.9% | 3.67 |
| Gemm (one vector times a matrix) | 82 | 19.8 | 2.3% | 19.80 |

- The backbone (60 `Conv`, 94% of the MACs) is already in the recommended form: 4D NCHW tensors. Its last-axis widths run 256, 128, 64, 32, 16, 8 elements (512 B down to 16 B in float16), so the late stages
  ([1,512,4,8], [1,1024,4,8]) fall under the 64-byte padding rule (up to 4x on small tensors). No variant touches it; there is nothing to change without changing the network.
- The rest departs from the article: 82 vector-matrix `Gemm` (sequence length 1) and a 9-token transformer in token-major `[1,9,512]` with 5D reshapes. That part is 6% of the MACs but 78% of the parameters, so it is the
  bandwidth-bound case of principle 4 (weights streamed for one vector). The article's remedies (batching, smaller weights) do not apply here (batch 1; no quantisation by the rules of this task).
  C applies principle 1 to it; E and the ALL variants apply principle 3: layout-only operations in the converted program (`reshape`, `transpose`, `squeeze`, `expand_dims`) go from 19 (6 of them transposes) to 15 (2 transposes) in ALL_DROPIN_noB and to 7 (no transposes) in ALL_noB.
- With sequence length 1 the (B, C, 1, S) layout has a singleton last axis, the padded case the article warns about (a [1,1024,1,1] vector would occupy 1024 x 64 B). The article's layout is aimed at S > 1. Whether the ANE prefers a 1x1 conv to `linear`
  at S = 1 is not stated by any of these sources, and I have no measurement. That is the open question C answers on a device, not here.
- Not applied: per-head chunking (principle 2): the attention tensors are [1,8,9,9] or [1,8,1,9], a few hundred bytes.

## What failed, was dropped, or was not done

- Core ML prediction, the Neural Engine, speed: not available here. The torch module that coremltools converts was run in float32 for 3 steps per variant (a check on the onnx2torch step and on the Pad / rsqrt converters added in `shim_extra.py`);
  coremltools' own MIL program was not run, so whether it computes what the ONNX computes is unverified for every variant, the shipped one included.
- B was first built as a plain fold (zero padding): rejected as wrong at the border (above). B is exact in float32 but not in float16 weights (caveat above).
- Folding the 0.125 score scale into the query weights: removed (float16 subnormals). E5/E7 folds: kept only in `E_fold`.
- The 0.0 bit-identity of the lean model does not carry over to the transformer rewrite, the Gemm-to-Conv swap or B: they are at rounding level (diffs above, control above). Variants that only move or select data (A, D) are bit-identical.
- The reference's stored `final_state_feat_q` differs from the carried state by 1.9e-3 for the lean model too (it is stored at float16 precision), so that comparison is not reported as a variant property.
- Not built: caching encoded feature rows; Core ML stateful models (iOS 18 `MLState`) for the queues instead of D's inputs; uint8 image input (Core ML multi-arrays; not tried); per-head attention chunking; a layout that avoids the
  singleton last axis of the head vectors. `action_t` is an input that nothing reads, in every variant (kept for the interface).
- ANEForge has no A19 family; A16 is its ceiling and covers A17/A18 by its own claim. The iPhone 17 (A19) is therefore not a named target, and I did not verify that claim.
- ANEForge's own MIL lowering of the importable variants was computed (op counts in `aneforge.json`, 1.8k to 1.9k ops because it expands GELU and LayerNorm) and is not used for anything here; the Core ML packages come only from the onnx2torch + coremltools route.

## Files

`gb.py` (graph-edit helper), `rewrites.py` (all rewrites, with docstrings stating exactness), `make_variants.py`, `verify_variants.py` (onnxruntime float32, both references, app-side queue emulation), `convert_variants.py` (+ `shim_extra.py`: Pad and
rsqrt converters on top of `scripts/onnx2torch_shim.py`), `aneforge_check.py`, `precision_controls.py`, `fp16_exactness.py`, `check_stem_fold.py`, `mac_count.py`, `make_report.py`, `run_all.sh`.

## Core ML execution on a Mac (added after review)
The `ane-variants` CI workflow builds the drop-in variants on a GitHub macOS 15 runner (a virtual machine, CPU only, no
Neural Engine), runs each Core ML package with state carried, and compares with the float32 reference: the 40 synthetic
steps and the 40-step real-footage fixture. Run 43974065669:

| variant | synthetic: worst / mean | real fixture: worst / mean |
|---|---|---|
| base (lean) | 2.389 / 0.01739 | 1.790 / 0.01146 |
| A | 2.389 / 0.01739 | 1.790 / 0.01146 |
| C | 2.389 / 0.01768 | 1.783 / 0.01160 |
| E | 2.389 / 0.01739 | 1.790 / 0.01146 |
| ALL_DROPIN_noB | 2.389 / 0.01761 | 1.783 / 0.01155 |

So the converted packages compute the same thing as the shipped one to within Core ML's float16 noise; A and E are
identical to it to the printed digits. Results were the same for the CPU_ONLY and ALL compute-unit settings.
Per-run times on that shared virtual machine ranged from 12 to 27 ms with no consistent ordering between variants or
settings, so they are not reported as a comparison. Variants D, ALL_noB and the io16 packages (different interfaces)
were not run.


# openpilot 1.0 model

Date: 2026-12-16. The same study on the openpilot 1.0 small model (`models/driving_supercombo.onnx`, tag v1.0, 440 nodes, `outputs` length 2580,
state queues `state_desire_q` [132,1,8] and `state_feat_q` [128,1,512]). Measurements only. Nothing here was run in Core ML or on a Neural Engine, and no variant is claimed to be faster.
Every number below says which model it is from. "Old" = openpilot v0.11.2 small model (377 nodes, 2576 outputs), numbers copied from the sections above.
"New" = the 1.0 small model, produced by `sh experiments/ane_variants/run_all.sh` on 2026-12-16 (Linux, onnxruntime 1.32 CPU float32 with 2 threads,
coremltools 9.0, torch 2.15, onnx2torch 1.5.15; ANEForge 34c18a7 as before). `models/variants/summary.md` is the generated version of the tables.

How the new numbers were made:

- Lean model: `scripts/make_lean.py` on the 1.0 model, 430 ONNX nodes. Interface: `img_stack` [1,24,128,256], `desire` [8], `traffic_convention` [1,2], `action_t` [1,2],
  `state_desire_q` [132,1,8], `state_feat_q` [128,1,512] in; `outputs` [1,2580], `next_state_desire_q`, `next_state_feat_q` out. The shipped `coreml/driving_supercombo.mlpackage`
  and the same ONNX converted again here have identical MIL programs (1284 ops, 382 without `const`).
- Synthetic reference: `reference/driving_reference_fp32.npz`, 40 steps, desire pulse at step 20, float32 outputs of the 1.0 model. Real reference: the 40 real road frames
  `fixtures/real_frames_u8.bin` with the float32 outputs `fixtures/real_outputs_f32.bin` (no desire, traffic_convention [1,0], action_t [0.2,0.5]). The old study had 600 real steps;
  there is no 600-step reference for the 1.0 model, so the new "real" columns are 40 steps and are not comparable with the old "real" column.
- "max diff" = largest |outputs - reference| over all steps and all 2580 outputs; onnxruntime float32 CPU; the recurrent state is carried by the model (lean interface) or by the script
  (variants that move the queues to the app). The 1.0 outputs reach 274 in magnitude (old: 260). The comparison has teeth: with the desire pulse removed the lean model is 17.4 away from the
  reference, with traffic_convention [0,1] 6.5, with action_t [0.4,0.9] 1.8 (synthetic frames, 40 steps).
- "fp16 weights" = the same run with every float32 weight rounded to the nearest float16 (activations stay float32): the "float16 package-equivalent" of the old `precision_controls.py`.
  It does not model float16 activations. The 1.0 lean model's weights are float16 numbers stored as float32 (0 of 34,297,604 weight elements change), so for a variant that keeps every weight the two columns are equal.
- Queue lengths, the rows the model reads, the number of tokens, the desire window and the place of the feature row in `outputs` are read from the graph by `layout.py` (new file) and not typed into the scripts:
  qd 132, qf 128, stride 4, 9 tokens, hist rows 8 (rows 96, 100, ..., 124 of the feature queue), desire groups 33 of 4 rows, window 25 groups,
  feature row `outputs[:, 2066:2578]` (piece 13 of the 15 pieces of the final Concat). The old graph had `outputs[:, 1064:1576]`, rows 64..92 of 96, one desire window.

## 1. Inventory of the graph (lean model, float32, old versus new)

Produced by `inventory.py` (new) from the graphs only. Full models (with the uint8 frame queue) are in the last bullet.

| | old lean | new lean |
|---|---|---|
| nodes | 366 | 430 |
| ops | Gemm 82, Relu 64, Conv 60, Add 47, Gelu 20, Mul 19, Slice 8, MatMul 8, Reshape 7, Transpose 7, Concat 6, Cast 6, Sigmoid 4, Div 3, Identity 3, Unsqueeze 3, Squeeze 3, ReduceMean 2, ReduceL2 2, Clip 2, Expand 2, LayerNormalization 2, ReduceMax 1, Sub 1, GatherND 1, Where 1, Softmax 1, Gather 1 | Add 67, Conv 61, Gemm 42, MatMul 42, Gelu 37, LayerNormalization 33, Mul 29, Reshape 24, Transpose 20, Squeeze 15, Sigmoid 8, Cast 6, Unsqueeze 6, Split 6, Concat 5, Gather 5, Where 5, Softmax 5, Slice 4, ReduceMean 3, Expand 2, ReduceMax 1, Sub 1, Div 1, Relu 1, GatherND 1 |
| Conv | 60: 30 1x1, 1 dense 3x3 stride 2 (stem), 29 depthwise (13 3x3 s1, 1 3x3 s2, 12 7x7 s1, 3 7x7 s2) | 61: 31 1x1, 1 dense 3x3 stride 2 (stem), 29 depthwise (same 13 / 1 / 12 / 3), no grouped-but-not-depthwise conv in either |
| Gelu `approximate` | 20 x `tanh` | 19 x `none` (the exact erf form, in the backbone) and 18 x `tanh` (in the Gemm / MatMul blocks) |
| LayerNormalization | 2, axis -1, input [1,9,512] | 33, all axis -1 with scale and bias: 10 on [1,9,512], 10 on [1,8,9,64] (q and k of each attention block, normalised over 64), 9 on [1,512], 4 on [1,9,1,512] |
| MatMul | 8: 6 with weights ([1,9,512] @ [512,512] x3, @ [512,1536], @ [512,2048], [1,9,2048] @ [2048,512]), 2 activation x activation (attention) | 42: 32 with weights (rows 9: [1,9,512] @ [512,512] x7, @ [512,1536] x5, @ [512,1024] x5, [1,9,1024] @ [1024,512] x5, [1,9,200] @ [200,512] x2, and 4 + 4 on [1,9,1,512] / [1,9,1,1024] with [512,1024] and [1024,512]), 10 activation x activation ([1,8,9,64] @ [1,8,64,9] x5, [1,8,9,9] @ [1,8,9,64] x5) |
| Gemm | 82, all with constant weight and bias, input [1,K], K from 2 to 2048 | 42, all with constant weight, input [1,512] (or [1,1024], or [1,2]); 23 have no bias, 19 have one |
| Softmax | 1, axis -1, [1,8,9,9] | 5, axis -1, [1,8,9,9] |
| Where | 1 (constant bool mask [1,1,9,9], 36 of 81 true, constant -inf fill) | 5 (the same mask and fill) |
| Gather | 1 (constant scalar index 8 on [1,9,512]) | 5: scalar index -1 on [1,1,2] x2 and on [1,9,512] x2; 225 constant indices (0..24, 1..25, ..., 8..32: nine sliding windows) on [1,33,8] |
| GatherND | 1 (constant indices -9..-1 on [25,1,512]) | 1 (constant indices -9..-1 on [33,1,1,512]) |
| Slice with step | 1 (step 4 on the 96-row queue) | 1 (step 4 on the 128-row queue) |
| Split | 0 | 6: 5 x 3 equal parts of [3,1,8,9,64] on axis 0 (q, k, v), 1 x 2 parts of [1,4] on axis 1 |
| Expand | 2 ([1,1] to [1,512], feeding a Div) | 2 ([1,9,1,512] to [1,1,1,1]: a no-op) |
| Concat with a constant operand | 1 (zeros [1,2], after a Gemm) | 1 (zeros [1,2], after a Reshape of the pooled feature) |
| Cast | 6, all float32 to float32 | 6, all float32 to float32 |
| non-float tensor compute (lean) | none (constants: 26 int64, 1 bool) | none (constants: 21 int64, 1 bool: the mask) |
| tensors of rank above 4 | 5 (rank 5: [1,9,3,8,64], [3,1,8,9,64], 3 x [1,1,8,9,64]) | 25 (rank 5, five per attention block, same shapes) |
| tensors by rank (activations) | rank 2: 198, 3: 45, 4: 123, 5: 5 | rank 2: 101, 3: 114, 4: 206, 5: 25 |
| largest dimension | 2576 (`outputs`) | 2580 (`outputs`) |
| largest activation | [1,24,128,256] = 786,432 elements (the input), then [1,64,64,128] = 524,288 (stem output) | the same two |
| largest weight tensor | [2048,1024] = 2.10 M elements | [1536,512,1,1] and [512,1536] = 0.79 M elements |
| float weight elements | 30,003,201 | 34,297,606 |

- The full models (with `new_img` / `state_img_q` uint8 and the frame-queue bookkeeping): old 377 nodes, new 440. The uint8 tensors are only moved (Slice x3, Unsqueeze, Concat, Gather x2, Reshape x2) and cast to float16 (old 2 Casts uint8 to float16, new 1); no arithmetic on a non-float tensor in either. The stepped Slices (step 4 on a 5-long axis, 2 nodes) are in both full models and are removed by the lean model.
- The backbone changed in kind as well as in count: the old graph had 64 `Relu` and 20 tanh-`Gelu`, the new one has 1 `Relu`, 19 erf-`Gelu` in the 3x3 / 7x7 / 1x1 conv blocks (`Conv` 7x7 depthwise, `Conv` 1x1 up, `Gelu`, `Conv` 1x1 down, per-channel `Mul`, `Add`) and 18 tanh-`Gelu` in the MLP blocks.
- Structure of the new token part (read from the graph): 9 tokens of 512; two feature streams (LayerNorm, MatMul 512 to 1024, tanh-Gelu, MatMul 1024 to 512, residual, twice); a desire embedding from 9 sliding windows of 25 groups x 8; embeddings of `traffic_convention` and `action_t`; 4 attention blocks and then 1 more attention block for the action head. Each block: LayerNorm, QKV MatMul with bias, `Reshape` to rank 5, `Transpose`, `Split`, 3 `Squeeze`, LayerNorm of q and of k over 64, scores x 0.125, `Where` causal mask, `Softmax`, `MatMul`, `Transpose`, `Reshape`, projection, residual, LayerNorm, MLP. Only the last token of each stack is read afterwards (a `Gather` with index -1).

## 2. Where the multiply-accumulates are (lean model, `mac_count.py`)

MACs = Conv output elements x (input channels per group) x kernel area; Gemm / MatMul = rows x K x N. Nothing else is counted.

| class | old nodes | old MMACs | old share | new nodes | new MMACs | new share |
|---|---|---|---|---|---|---|
| Conv 1x1 | 30 | 637.7 | 75.3% | 31 | 654.4 | 68.0% |
| Conv dense 3x3 (stem) | 1 | 113.2 | 13.4% | 1 | 113.2 | 11.8% |
| Conv depthwise 7x7 | 15 | 36.1 | 4.3% | 15 | 36.1 | 3.8% |
| Conv depthwise 3x3 | 14 | 7.1 | 0.8% | 14 | 7.1 | 0.7% |
| MatMul with weights (token linears; 9 tokens) | 6 | 33.0 | 3.9% | 32 | 138.7 | 14.4% |
| Gemm (one vector x matrix) | 82 | 19.8 | 2.3% | 42 | 11.8 | 1.2% |
| MatMul activation x activation (attention) | 2 | 0.1 | 0.0% | 10 | 0.4 | 0.04% |
| total | | 847.0 | | | 961.8 | |
| parameters (M) | | 29.94 | | | 34.21 | |

All convolutions together: old 794.1 MMACs (93.8%), new 810.8 MMACs (84.3%). The token linears went from 3.9% to 14.4% of the MACs and from 3.67 M to 15.41 M parameters.
The compute of the backbone (the 61 `Conv` nodes up to the pooled feature) is unchanged in kind and almost in amount (+17 MMACs; 31 1x1 convs against 30).
The new `ALL_DROPIN_noB` variant has 936.5 MMACs (`mac_count.py` on that graph): the pruned last-token computation of the last block of each stack removes 25.3 MMACs.

## 3. Result table

All numbers in this table: new model, synthetic reference (40 steps) and real fixture (40 steps), float32 onnxruntime unless the column says fp16 weights. "MIL ops" are counted from the protobuf of the converted package (total incl. `const` / without `const`).
"ANEForge" = does `af.onnx_to_tensor` import all three outputs, and the preflight count for the four families it offers (A13, A14, A15, A16 gave the same native count and 0 rejected / decomposed / oversize in every case).
"Drop-in" = same inputs and outputs as the lean package.

| variant | what it is | ONNX nodes | max diff synthetic | max diff real | fp16 weights: max diff synthetic / real | MIL ops total / without const | vs base | ANEForge imports whole model | ANEForge native / rejected | drop-in |
|---|---|---|---|---|---|---|---|---|---|---|
| base | lean model as shipped | 430 | 0 | 0 | 0 / 0 | 1284 / 382 | 0 | no: GatherND, Where x5, Gather(-1) x4, Concat with a constant | - | yes |
| A | all importer fixes (GatherND, Where x5, Gather -1 x4, zero-pad Gemm) | 431 | 0 | 0 | 0 / 0 | 1289 / 383 | +1 | **yes** (3 outputs) | 935 / 0 | yes |
| A_old | A without the NEW negative-index fix | 431 | 0 | 0 | 0 / 0 | 1289 / 383 | +1 | no: Gather index -1 | - | yes |
| A_neg | NEW: only the negative-index Gather fix | 430 | 0 | 0 | 0 / 0 | 1284 / 382 | 0 | no: GatherND | - | yes |
| A_nopad | A without the zero-pad Gemm | 430 | 0 | 0 | 0 / 0 | 1287 / 382 | 0 | no: Concat with a constant (`AttributeError ... 'srcs'`) | - | yes |
| B | input normalisation folded into the stem conv | 428 | 1.53e-04 | 1.22e-04 | 0.372 / 0.0343 | 1284 / 381 | -1 | no (as base) | - | yes |
| C | every Gemm and MatMul-with-weights a 1x1 conv, channel-first, attention re-emitted | 686 | 1.83e-04 | 1.07e-04 | 1.83e-04 / 1.07e-04 | 1734 / 452 | +70 | no: GatherND | - | yes |
| C_W | C + NEW desire windows as a 1x25 conv | 684 | 1.83e-04 | 1.07e-04 | same | 1725 / 449 | +67 | no: GatherND | - | yes |
| C_qk | C + NEW q/k LayerNorm over the channel axis | 701 | 1.83e-04 | 1.07e-04 | same | 1714 / 427 | +45 | no: GatherND | - | yes |
| D | queues kept by the app | 415 | 0 | 0 | 0 / 0 | 1240 / 367 | -15 | no: Gather -1 | - | **no** |
| E | exact simplifications, attention re-emitted token-major, last token only after the last block | 424 | 6.10e-05 | 4.58e-05 | same | 1293 / 385 | +3 | no: Gather -1 | - | yes |
| E_new | NEW: only the identity chains of the 1.0 graph | 419 | 0 | 0 | 0 / 0 | 1259 / 373 | -9 | no: GatherND | - | yes |
| E_fold | E plus layer-scale and output-scale folds | 408 | 1.53e-04 | 1.07e-04 | 5.24e-02 / 6.89e-02 | 1285 / 381 | -1 | no: Gather -1 | - | yes |
| ALL_DROPIN_noB | A + E + E_new + C (pruned) | 674 | 1.37e-04 | 1.22e-04 | same | 1736 / 448 | +66 | **yes** | 1187 / 0 | yes |
| ALL_DROPIN | A + B + E + E_new + C | 673 | 1.60e-04 | 1.07e-04 | 0.372 / 0.0343 | 1736 / 447 | +65 | **yes** | 1191 / 0 | yes |
| ALL_DROPIN_noB_W | ALL_DROPIN_noB + NEW window conv | 672 | 1.37e-04 | 1.22e-04 | same | 1727 / 445 | +63 | no: conv kernel width 25 > 15 | - | yes |
| ALL_DROPIN_noB_qk | ALL_DROPIN_noB + NEW q/k LayerNorm over channels | 689 | 1.37e-04 | 1.22e-04 | same | 1716 / 423 | +41 | **yes** | 1202 / 0 | yes |
| ALL_noB | A + D + E + E_new + C (pruned), channel-first inputs | 663 | 1.37e-04 | 1.22e-04 | same | 1703 / 436 | +54 | **yes** | 1175 / 0 | **no** |
| ALL | ALL_noB + B | 662 | 1.60e-04 | 1.07e-04 | 0.372 / 0.0343 | 1703 / 435 | +53 | **yes** | 1179 / 0 | **no** |
| ALL_noB_W | ALL_noB + NEW window conv | 659 | 1.37e-04 | 1.22e-04 | same | 1692 / 432 | +50 | no: conv kernel width 25 > 15 | - | **no** |

Old study, same variants, for comparison (old model; synthetic 40 steps / real 600 steps; MIL non-const ops vs lean 326): A 0 / 0, 326 (0), imports; B 3.97e-04 / 1.16e-03, -1; C 1.37e-04 / 1.37e-04, -3; D 0 / 0, -15; E 5.34e-05 / 7.63e-05, -11; E_fold 6.10e-05 / 1.83e-04, -13;
ALL_DROPIN_noB 1.60e-04 / 1.53e-04, -12, imports; ALL_DROPIN 3.74e-04 / 1.16e-03, -13, imports; ALL_noB 1.60e-04 / 1.53e-04, -26, imports; ALL 3.74e-04 / 1.16e-03, -27, imports.

How to read the diffs. The variants that only move data or select (A, A_old, A_neg, A_nopad, D, E_new) are exactly 0 on both references, so the lean ONNX graph and the rewrite machinery agree bit for bit. Everything else changes the order of a sum or folds a constant. The yardsticks (`precision_controls.py`, one random draw each, 40 + 40 steps):
the lean model with every stem-conv weight multiplied by (1 + u 2^-24), u uniform in [-1,1], differs from the reference by 1.30e-04 (synthetic) / 7.63e-05 (real); the same noise on every weight: 1.60e-04 / 1.25e-04.
Every rounding-level variant above is in that range (6e-05 to 1.8e-04). In the old study the same controls gave 2.98e-04 / 4.88e-04 and 5.15e-04 / 6.87e-04 over 40 / 600 steps; the new graph's outputs are not more sensitive to re-rounding, within one draw.

fp16 weights (exactness, `fp16_exactness.py`, of 34.3 million weight elements): base, A*, C*, D, E, E_new and every `*_noB` combination: 0 elements not exactly float16. B, ALL_DROPIN, ALL: 13,845 (the stem conv's w / 63.75 and the new bias; the largest relative rounding error is 1.0, i.e. some folded weights become 0 in float16). E_fold: 3,443,133 (10.0%).
Rounding those weights to float16 (activations float32) costs: B and the combinations with B, worst 0.372 (synthetic) and 0.0343 (real fixture), mean 6.1e-04 (real); E_fold worst 0.0524 / 0.0689, mean 4.5e-04 (real). Old study, same measure: B 0.511 / 0.694 (600 real steps), E_fold 0.329 / 0.208.
Variant B's fold, isolated (`check_stem_fold.py`, one real-frame stack, max |stem output| 184.3, error against a float64 evaluation of the original): original float32 sequence 7.2e-05 (border 7.1e-05); shipped fold with `Pad(127.5)` 1.97e-04 (border 1.41e-04); naive fold with zero padding 79.3 (wrong at the border, not used). Old: 5.5e-05 / 1.3e-04 / 57.8.

## 4. Which rewrites carry over, and how

All of them apply. The graph differs in what they have to find, so each one is re-derived from the graph's structure (`rewrites.py`, docstrings say what is exact).

- **A (importer fixes).** The old study's three non-importable nodes are all still there: `GatherND` (1, now [33,1,1,512], indices -9..-1 -> `Slice[24:33]`), `Where` (now 5, one per attention block, same 9x9 mask -> `Add` of a {0, -60000} bias; no row is fully masked, asserted) and `Concat` with a constant [1,2] zero operand.
  Differences: the zeros are no longer next to a Gemm (the operand before them is the Reshape of the pooled feature), so the old trick "two more rows in the previous Gemm" does not apply; here a new zero-weight Gemm (2x512, bias 0) on the pooled feature makes the 2 zeros (ADAPTED, +1 node, 1024 zero weights). `A_nopad` (everything except that) still stops the importer on the constant Concat, so the importer limit is real in the new graph too.
  NEW: `Gather` with a constant negative scalar index (4 nodes: -1 on [1,1,2] twice and on [1,9,512] twice) fails in ANEForge's importer (`gather: index -1 out of range for axis 1`); the same index written as size - 1 imports (A_neg alone is not enough: GatherND is still there, and A_old shows the old three kinds without it are not enough either). All four parts are exact (0 on both references).
- **B (normalisation into the stem conv).** Applies unchanged in structure: `Cast -> Sub(127.5) -> Div(63.75) -> Conv 3x3 s2 p1`. The statistics are per-channel constants [1,24,1,1] in the new graph (scalars before); the rewrite asserts they are equal in all channels and uses one scalar `Pad` value. Error 1.5e-04 / 1.2e-04, float16-weight cost as above.
- **C (Gemm and transformer as 1x1 convs, channel-first (B,C,1,S)).** Applies, with a different amount of work: 42 Gemm and 32 MatMul-with-weights become 74 `Conv` 1x1 (the vector path stays [1,C,1,1], the 9-token path [1,C,1,9]); the 5 attention blocks are re-emitted (QKV as one conv and a `Split` on the channel axis; with last-token pruning q has its own conv and k, v one conv + `Split`; the 8 heads are a reshape of the channel axis; mask as a constant `Add`), and 33 LayerNormalization nodes are written out over channels (mean, subtract, square, mean, add eps, sqrt, reciprocal, multiply, scale, shift; `convert_variants.py` fuses sqrt + reciprocal into rsqrt for tracing as before). All rank-5 tensors disappear (largest rank 4).
  Result in the converted program: see section 5; the ONNX graph grows from 430 to 686 nodes because of the written-out LayerNorms.
  C (without D and E) keeps the original token path (GatherND chain) and the original `Gather(-1)`s, hence it still does not import. Layout no-ops that stay in the channel-first form are treated as aliases: Reshape / Unsqueeze of singleton axes, Expand to all ones, ReduceMean over a size-1 axis.
- **D (queues kept by the app).** Applies and is bit-identical (0 / 0). New layout of what the model reads: `feat_hist` = rows 96, 100, ..., 124 of the 128-row feature queue ([1,8,512], or [1,512,1,8] channel-first); the new feature row is `outputs[:, 2066:2578]` (it was `1064:1576`). The desire queue is now read as 33 groups of 4 rows with nine overlapping windows of 25 groups (the old model read one window), so `desire_q` is the app's shifted ring as [1,33,4,8] (or [1,8,4,33] channel-first): the desire queue still has to be passed in full (132 rows), only the shift and the `desire` / `next_state_*` plumbing leave the model. MIL ops -15 as in the old study.
  `verify_variants.py` emulates the app side and reads queue lengths, rows and the feature slice from the lean graph.
- **E (exact simplifications).** Applies in part. The old kinds that are in the new graph: 6 float32-to-float32 `Cast` (removed), the next-state feature row from the pooled feature (Slice and Unsqueeze removed), the token path (stride-4 slice, transpose, reshape, cast, concat, transpose, GatherND, transpose -> `Slice(96:128:4)`, `Reshape`, `Concat`), the attention blocks rebuilt without rank-5 tensors, `Squeeze` and `Where`, and the last token only after the last block of each stack (the attention of the last block of the first stack, and the whole block of the second stack; the first four blocks need all tokens for the next block's keys and values). Not in the new graph: `Identity`, `Clip`, the `Expand` before a `Div`. NEW (E_new, separately switchable and verified, 0 / 0): the Unsqueeze -> Expand(ones) -> Reshape chains (2), Unsqueeze -> Gather(-1) on the size-1 axis for `traffic_convention` and `action_t` (2), ReduceMean over a size-1 axis (1).
  Attention blocks: one fused QKV MatMul + `Split` on the last axis for the blocks that need every query; K and V fused and q separate for the pruned ones; QK LayerNorm kept as `LayerNormalization` on [1,T,8,64]. This is not fewer nodes in the ONNX graph than the original block (21 against 20 per block), and the error is 6.1e-05 / 4.6e-05. E's net effect on the converted program is +3 ops (reshape +12, transpose +7, squeeze -15 and so on; layout ops 63 against 60).
  E_fold: 12 layer-scale `Mul` and 4 output-scale `Mul` (the old model had 2) folded into the weights.
- **Combinations.** `ALL_DROPIN*` = A, [B], E, E_new, tokens, C with pruning (order as in `make_variants.py`); `ALL*` additionally D with channel-first inputs. The `ALL` variants use the desire windows through a `Gather` on the width axis plus three layout nodes; `*_W` use the NEW 1x25 window convolution instead.
  `ALL_DROPIN_noB` / `ALL_DROPIN` / `ALL_noB` / `ALL` import into ANEForge as a whole (outputs, and for the drop-in ones the two next-state outputs); the `_W` variants do not (kernel width 25 against ANEForge's cap of 15).
- **NEW rewrites, each separate and verified:** `A_neg`, the zero-pad Gemm (inside A, and `A_nopad` without it), `E_new`, `C_W` (window convolution; weight [200,512] re-ordered to [512,8,1,25], exact, 1.83e-04 = the same as C) and `C_qk` / `ALL_DROPIN_noB_qk` (the per-head LayerNorm done over the channel axis after moving the head dimension to axis 1: 3 extra transposes per block; diffs identical to C).

## 5. The converted Core ML program

All 20 variants converted on Linux with `convert_variants.py` (onnx2torch + `torch.jit.trace` + coremltools 9.0, `mlprogram`, iOS 18, float16 compute), about 4 to 6 s each. **No change to `scripts/onnx2torch_shim.py` or `shim_extra.py` was needed** (the `Split` with `num_outputs` is the shim's `Split18` that the migration added; `Pad` and the rsqrt fusion are the old `shim_extra.py`). The torch module that coremltools converts was run in float32 for 3 steps per variant against the reference (max diff 7.6e-05 to 1.2e-04 for every variant); coremltools' own MIL program cannot be run here.

MIL ops of the converted programs (new model; `convert_variants.py`):

| variant | conv | linear | layer_norm | batch_norm | reduce_mean | rsqrt | gelu | matmul | transpose | reshape | squeeze | gather | cast | total / without const |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 61 | 66 | 33 | 0 | 3 | 0 | 37 | 18 | 15 | 24 | 15 | 2 | 6 | 1284 / 382 |
| A | 61 | 67 | 33 | 0 | 3 | 0 | 37 | 18 | 15 | 24 | 15 | 1 | 6 | 1289 / 383 |
| C | 135 | 0 | 18 | 23 | 22 | 10 | 37 | 10 | 6 | 29 | 0 | 2 | 6 | 1734 / 452 |
| C_qk | 135 | 0 | 23 | 28 | 12 | 5 | 37 | 10 | 16 | 29 | 0 | 2 | 6 | 1714 / 427 |
| E | 61 | 68 | 33 | 0 | 3 | 0 | 37 | 18 | 22 | 36 | 0 | 1 | 6 | 1293 / 385 |
| ALL_DROPIN_noB | 138 | 0 | 18 | 23 | 22 | 10 | 37 | 10 | 4 | 30 | 0 | 1 | 6 | 1736 / 448 |
| ALL_DROPIN_noB_qk | 138 | 0 | 23 | 28 | 12 | 5 | 37 | 10 | 14 | 30 | 0 | 1 | 6 | 1716 / 423 |
| ALL_noB (queues in the app) | 138 | 0 | 18 | 23 | 22 | 10 | 37 | 10 | 2 | 26 | 0 | 1 | 5 | 1703 / 436 |

- Layout-only ops (`reshape`, `transpose`, `squeeze`, `expand_dims`): base 60 (24 + 15 + 15 + 6), C 37, ALL_DROPIN_noB 34, ALL_noB 28, E 63; the old study had 19 for the lean model and 15 / 7 for ALL_DROPIN_noB / ALL_noB.
- The channel-first form fuses a written-out LayerNorm over the channel axis of [1,C,1,S] into one `layer_norm` plus one `batch_norm` (scale and shift), which is what the old study saw. The q/k LayerNorms over axis 2 of [1,8,64,T] are not fused (a small test conversion of the written-out form gives `reduce_mean` x2, `sub`, `mul` x3, `add` x2, `rsqrt` for axis 2, and `layer_norm` + `batch_norm` for axis 1). That is why the channel-first variants have more ops than the base in the new model (+54 to +70) and fewer in the old one (-3 to -27): 10 of the 33 LayerNorms are of that kind. C_qk moves the head dimension to axis 1 for these: 5 more LayerNorms are fused, 5 stay written out (not investigated which), and 3 transposes per block are added.
- Accounting of the 33 LayerNorms in C (written out in the ONNX graph: 66 `reduce_mean` for them): the converted program has 18 `layer_norm`, each directly followed by a `batch_norm` (the scale and shift), 10 left written out (the `rsqrt` count; these are the q and k LayerNorms, as in the test conversion above), and 5 further `batch_norm` that sit between two `conv` with no `layer_norm` next to them. 18 + 10 + 5 = 33, but I did not check that those 5 are the remaining LayerNorms.
- `float16` input packages (`*_io16.mlpackage`, made for base, ALL_DROPIN_noB, ALL_noB): the converter's `cast` ops at the float32 inputs disappear (382 -> 376, 448 -> 442, 436 -> 431 without const). That changes the interface; Core ML outputs are float16 in every package, the shipped one included.
- `gather` in the converted programs: base 2, A 1, ALL_DROPIN_noB 1 (the desire windows), the `_W` variants 0.

## 6. ANEForge on the variants

`aneforge_check.py` as before (one import per graph output, per-node standalone failures, preflight for A13 / A14 / A15 / A16). ANEForge commit 34c18a7 (obtained again by `git clone` and `git checkout`; the clone was fresh, the earlier copy is gone). Importing and preflight only; nothing compiled.
The results are in `aneforge/RESULTS.md` (section "openpilot 1.0 model"). In short: base, B, C*, D, E* do not import (first error GatherND, or Gather -1); A, ALL_DROPIN, ALL_DROPIN_noB, ALL_DROPIN_noB_qk, ALL, ALL_noB import whole (935, 1191, 1187, 1202, 1179, 1175 native; 0 rejected, 0 decomposed, 0 oversize for all four families); the variants with the 1x25 window conv do not (kernel width 25 against the cap of 15).
ANEForge's own MIL lowering of the importable variants: A 2686 ops, ALL_DROPIN_noB 2977, ALL_noB 2951 (the 225-index `Gather` is lowered by ANEForge into 225 slices; not used for anything here).
The same four variants gave the same verdicts with ANEForge's current main (899513f, 2026-12-15).

## 7. Third-party claims, set against what this graph contains

`experiments/coyote/NOTES.md` records what an unrelated project says Apple's private compiler front end rejected on an M4. Not tested here; their claims, set next to the inventory above:

- "`gelu` rejected in every spelling": the new graph has 37 `Gelu` (19 exact, 18 tanh) in the base; the converted base program has 37 `gelu` ops. No variant here changes that count (`experiments/gelu_sensitivity` measured replacing it for the old model).
- "`gather` rejected": the base program has 2 `gather` ops; A and the `ALL` combinations have 1 (the nine desire windows); the `_W` variants have 0 (the windows become a 1x25 convolution).
- "non-float tensor compute rejected": the lean graph has none (Cast float to float only, a bool mask constant that A removes); the full model has uint8 data movement and a uint8 to float16 Cast in front of the lean graph's input.
- "`BLOBFILE` weights rejected, inline constants accepted": nothing in this study touches it; coremltools writes weights as BLOBFILE as before.

## 8. What was not done, what failed, what only a Mac can tell

- Core ML prediction, the Neural Engine, speed, compile / load time, ANE placement: not available here. The workflow `.github/workflows/ane-variants.yml` was updated for the 1.0 model and not run.
- The converted MIL program was not executed; whether it computes what the ONNX computes is unverified for every variant, the shipped one included. Whether coremltools' float16 compute keeps the channel-first variants within the float16 noise of the shipped package is open (the old CI run showed 2.39 / 0.0174 worst / mean for every variant against the float32 reference; no equivalent number exists for the 1.0 model).
- fp16 activations are not modelled; "fp16 weights" only rounds weights.
- The real reference is 40 steps (the old 600-step reference was for the old model and cannot be rebuilt without a model-matched run).
- D and the `ALL` variants change the interface and are not in the workflow; their app side is emulated in `verify_variants.py` only.
- The reason the 5 + 5 LayerNorms stay written out in the converted programs was not investigated.
- Not built: caching encoded feature rows; stateful Core ML models; uint8 inputs; per-head chunking; the desire windows as an app-side input.

## 9. Files

Changed or new in `experiments/ane_variants/`: `rewrites.py` (rewritten for the 1.0 graph), `layout.py` (new: queue and output layout read from the graph), `inventory.py` (new), `mac_count.py` (more classes, any model, JSON), `make_variants.py` (variant list and per-step node counts), `verify_variants.py` (shapes and feature row from the graph; `--real fixtures`; `--fp16w`), `convert_variants.py`, `precision_controls.py`, `check_stem_fold.py`, `aneforge_check.py` (also counts negative-index Gathers), `make_report.py`, `run_all.sh` (output directory `OUT`, no longer needs a real-reference file), `gb.py` (reads the layout). Unchanged: `fp16_exactness.py`, `shim_extra.py`. Workflow: `.github/workflows/ane-variants.yml`.

### Core ML execution on a Mac, openpilot 1.0 model (GitHub macos-15 runner, run 49906969667, 2026-12-16)

`.github/workflows/ane-variants.yml` built every drop-in variant from the committed model, converted it and ran it with
`scripts/verify_coreml_mac.py`. Numbers are max / mean abs difference to the float32 reference over 40 steps; "synthetic" is
`reference/driving_reference_fp32.npz`, "real" is the 40-frame road fixture. CPU_ONLY and ALL compute units gave identical differences
for every variant, so one column each is shown. The runner is a virtual machine with no Neural Engine.

| variant | synthetic max / mean | real max / mean |
|---|---|---|
| base (the shipped lean package) | 0.982 / 0.00859 | 0.788 / 0.01005 |
| A | 0.982 / 0.00859 | 0.788 / 0.01005 |
| B | 1.258 / 0.01068 | 0.825 / 0.00959 |
| C | 1.014 / 0.00925 | 0.850 / 0.01042 |
| C_W | 1.014 / 0.00925 | 0.850 / 0.01042 |
| C_qk | 1.230 / 0.00919 | 0.850 / 0.01049 |
| E | 0.982 / 0.00859 | 0.788 / 0.01005 |
| E_new | 0.982 / 0.00859 | 0.788 / 0.01005 |
| E_fold | 0.980 / 0.00859 | 0.787 / 0.01005 |
| ALL_DROPIN_noB | 1.014 / 0.00913 | 0.850 / 0.01043 |
| ALL_DROPIN | 1.264 / 0.01153 | 0.813 / 0.01017 |
| ALL_DROPIN_noB_W | 1.014 / 0.00913 | 0.850 / 0.01043 |
| ALL_DROPIN_noB_qk | 1.139 / 0.00916 | 0.870 / 0.01046 |

- Every package loads and runs in Core ML. A, E and E_new give exactly the base package's numbers. The convolution-form variants (C and the
  combinations) are within 0.0006 of the base package's mean difference on synthetic frames and 0.0004 on real frames; B and ALL_DROPIN (input
  normalisation folded into the stem) are the furthest, at 0.0107 and 0.0115 mean on synthetic frames.
- Median time per run ranged from 14 to 38 ms across variants and compute units, with the same package differing by up to a factor of two
  between its own runs. As for the old model, no speed conclusion can be drawn from this runner.
- Not answered here: anything on a Neural Engine (placement, whether the compiler accepts the erf-form GELUs or the 1x25 window convolution, speed).
