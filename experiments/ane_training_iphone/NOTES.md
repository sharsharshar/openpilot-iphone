# Notes on ANE-Training-iPhone

Date: 2026-12-27. Repository: `github.com/slavko-at-klincov-it/ANE-Training-iPhone` (MIT licence, 81 files, 24 commits from
2026-03-19 to 2026-03-25, head `2564a23`). I read the source and documents only. Nothing was built or run, and no number below was
reproduced. "CLAIMED" = stated in their documents or logs. "READ" = what I saw in their source.

## What it is
An iOS app that trains a 110M-parameter language model on the Neural Engine of an iPhone 15 Pro (A17 Pro, iOS 26.3.1) through Apple's
private `AppleNeuralEngine.framework`, without Core ML. Each transformer layer is split into small programs written as MIL text
(attention, feed-forward, their backward passes); the CPU does the residual adds, the weight gradients and the optimiser.

## The part that matters here: the direct route works on a real iPhone (CLAIMED)
- A developer-signed app, no jailbreak and no special entitlement, gets a non-virtual `_ANEClient` and can run
  MIL text -> `_ANEInMemoryModelDescriptor modelWithMILText:weights:optionsPlist:` -> `_ANEInMemoryModel` -> `compileWithQoS:` ->
  `loadWithQoS:` -> `evaluateWithQoS:` with IOSurface inputs and outputs.
- All 42 `_ANE*` classes are present on iOS and every selector matches macOS.
- One 256-channel 1x1 convolution: compile 592 ms cold, 21 ms cached; load 2.6 ms; evaluate about 0.3 ms.
- An output IOSurface under 16 KB compiles and loads, then fails silently at evaluate.
- At most 239 programs loaded at once; unloading frees the slots.
- Throughput drops 3 to 4 times when one convolution's weights reach about 32 MB.
- The A17 Pro reports architecture `h16`.

READ: `ANEDirectTest.m` uses the same call sequence as `experiments/ane_probe/ane_probe.m` in this repo (same selectors, the
`@model_path/weights/weight.bin` weights dictionary, the temporary directory named after `hexStringIdentifier`, the 16 KB minimum).
So this is a third-party report that the route behind this app's "Run ANE probe" button works on a phone. Their programs are single
operations or one transformer block; this repo's probe hands over the whole driving model's `model.mil` as Core ML compiled it.
Whether the private compiler accepts a program of that size on a phone is not something their work shows.

## Their operation list should not be read as a hardware limit (READ)
Their table says `gelu`, `log`, `rsqrt`, `matmul` and `concat` fail on the Neural Engine. In `ANERE.m`:
- `gelu(x=x)` is written without `mode`, and `log(x=x)` / `rsqrt(x=x)` without `epsilon`. Every single-input operation that fails is
  one whose extra argument the test leaves out; the ones that pass (`relu`, `tanh`, `sigmoid`, `silu`, `exp`, `sqrt`) have none.
- The `matmul` test declares an output shape that the operation does not produce.
- The row called `slice_by_size` is a `mul`.
- Their own training kernels (`ANEStoriesMIL.h`) use `matmul` and `concat`, and they run.

So the failures can come from the test programs. Whether `gelu` compiles on an iPhone's Neural Engine through this route is still
unmeasured. The coyote notes (`experiments/coyote/NOTES.md`) record a `gelu` rejection on an M4 Mac through another private entry
point; that one was not checked for the same cause.

## Speed and power (CLAIMED, one device, one run each)
Forward pass of the 110M model, 256 tokens: Neural Engine 96.9 ms, CPU (Accelerate) 73.3 ms, GPU (MPS) 270.9 ms. Of the 96.9 ms,
49 ms is converting float32 to float16 and copying in and out of IOSurfaces across 24 separate program calls, and 38 ms is the
Neural Engine itself. Power 2.5 W on the Neural Engine against 8.65 W on CPU or GPU; thermal state stayed nominal over 8 hours.
Their layout pays the copy on every one of 24 calls per pass. A model compiled as one program would pay it once per frame; that is
arithmetic, not something they measured.

## Not covered by their work
Any chip other than the A17 Pro; convolutional models; one large program instead of many small ones; camera input; real-time
scheduling. Their README says other iPhones are untested.
