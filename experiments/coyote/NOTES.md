# coyote, coyote-apple and mil_spec: what they are (source read, nothing run)

Read on 2026-12-16 from shallow clones. Nothing was built or executed: no Apple hardware here, and the
repositories were only read. Labels: **CLAIMED** = stated in their README/docs, **READ** = seen in their source.
These are notes on what exists, not a recommendation.

## The three repositories

| repo | what | licence | size | history |
|---|---|---|---|---|
| `savageAZfck/coyote` | a small language (`.cy`) whose `fn` bodies lower to MIL text and run on the Neural Engine; `host fn` bodies run in a bytecode VM | MIT | 22.7k lines of Rust, 52 files | 29 commits, 3 authors, 2026-10-19 to 2026-12-02 |
| `savageAZfck/coyote-apple` | a larger tool built on top of `coyote` (packaging, benchmarks, a Metal back end, many unrelated concept documents) | "source-available proprietary": reading, study and research allowed | 229 files, 83 MB | 138 commits, 1 author, 2026-10-23 to 2026-12-15 |
| `savageAZfck/mil_spec` | **the part that touches the Neural Engine.** `coyote` depends on its `mil_infer` crate for every compile, load and run (`coyote/Cargo.toml`, `coyote/src/lib.rs:380-394`) | MIT / Apache-2.0 | 40.5k lines of Rust, 186 `.hwx` asset files | 127 commits, 3 authors, 2026-10-02 to 2026-12-12 |

The user linked the first two. The third is a dependency of both and holds everything relevant to this project.

## How a program reaches the Neural Engine (READ)

`coyote` does: source -> typed program -> MIL text (`coyote/src/lower.rs`) -> `mil_infer::graph::compile_graph`
-> `GraphRuntime::load` (`coyote/src/lib.rs:380-394`). `mil_infer` then has **four separate routes**:

| route | file | what it does | Apple's compiler involved? |
|---|---|---|---|
| native HWX emitter | `mil_spec/crates/mil_infer/src/hwx.rs` (8959 lines) | writes the ANE's Mach-O variant (`0xBEEFFACE` magic, 15 load commands) itself, by patching **captured reference binaries** ("skeletons", 186 `.hwx` files in `assets/`) with shapes, opcodes, names and weights | no |
| precompiled-program loader | `espresso.rs` | loads an `.hwx` through `_ANEModel modelAtURL:` / `_ANEClient` over XPC to the `aned` daemon; I/O through `_ANEIOSurfaceObject` / `_ANERequest`; `evaluateRealTimeWithModel:` | no (but the system daemon loads it) |
| `e5rt` | `e5rt.rs` | `dlopen` + `dlsym` of Espresso's `e5rt_*` C API; `e5rt_e5_compiler_compile` sends MIL to `aned`, which compiles and signs it; then bind / `execute_sync` | yes, at run time |
| `ANECompiler.framework` | `anec.rs` | calls `ANECValidate` / `ANECCompile` directly with a private dictionary schema (`InputNetworks`, `NetworkMILPath`, `TargetArchitecture`) and an Objective-C block | yes |

So the README's "no Apple codegen anywhere" holds only for the first route, and only for the operation shapes
that have a skeleton.

### Which chips (READ)

- The native emitter targets one generation only: `-t h16` is hard-coded in the emitted signature block
  (`hwx.rs:358`), and `coyote/src/lib.rs:417-436` says other generations refuse the binaries with
  `Program load failure (0x170004)`. Their machine is an M4 (`h16g`).
- On `h13`/`h14`/`h15` the daemon rejects third-party HWX, so the code falls back to sending MIL to Apple's
  compiler (`apple_mil.rs:724-731`).
- `ANECompiler`'s accepted target strings, recovered from the binary: `h11 ... h16 h16g h16c h16s h17 h17a h17c
  h17d h17g h17s h18 h18g h19` (`anec.rs:84-85`). Which string an A19 (iPhone 17) reports is not stated anywhere
  in these repositories.

### iOS (READ)

There is **no iOS code, target, Xcode project or discussion in any of the three repositories.** Every route is
macOS: `mil_infer/src/lib.rs:20` says "macOS only". The docs say "no entitlement" is needed on macOS for the
loader and `e5rt` routes (`espresso.rs:18`, `e5rt.rs:3`); nothing says whether that holds inside an iOS app
sandbox. One private client initialiser (`initWithRestrictedAccessAllowed:`) is recorded as refused by the daemon
without an entitlement (`ANE_FRONTEND_SPEC.md:248`).

## Can it express our model? (READ, compared with our op counts)

Our small driving model has 60 convolutions: 30 are 1x1, 29 are depthwise/grouped, one is a dense 3x3 stem
(`experiments/ane_variants/RESULTS.md`, `experiments/aneforge/RESULTS.md`).

- **Native HWX emitter: no.** Its emit functions (`hwx.rs`, `pub fn emit_*`) cover two-input elementwise,
  LUT activations, **1x1 convolution only** (plain, with fused activation, with softmax / layer-norm / RMS-norm,
  chains), matmul variants, softmax, outer product, packed add, repacks, and attention pieces, at a fixed list of
  channel counts and widths. No spatial kernel, stride, pooling or resize. It is built for transformer language
  models (the examples are all Qwen).
- **The coyote language: no.** Built-ins are `relu sigmoid tanh silu softmax rmsnorm mse outer gelu concat`,
  `@` (matmul), slices and `grad` (`coyote/README.md`). There is no convolution in the language.
- **MIL through Apple's compiler (routes 3 and 4): possibly.** `conv(dilations, groups, pad, pad_type, strides,
  weight, x)` is in their accepted-op table for `ANECValidate` on `h16g` (`ANE_FRONTEND_SPEC.md`, "Op matrix").
  Nobody there tried a spatial kernel in what I read.
- **`mil_onnx` (ONNX -> `.mlpackage` in Rust, no Python): names all 28 op types our model uses** (checked by
  listing the op types of `models/driving_supercombo.onnx` against the strings in `crates/mil_onnx/src/map.rs`:
  `Conv` 60, `Gemm` 82, `Relu` 64, `Add` 47, `Gelu` 20, `Mul` 19, `Slice` 11, `Reshape` 9, `Concat` 8, `MatMul` 8,
  `Transpose` 7, `Cast` 7, plus `Gather`, `GatherND`, `Where`, `LayerNormalization`, `ReduceL2` and others).
  A name match only: whether it converts our graph correctly, with our attribute combinations, is untested. This route ends in an ordinary Core ML package, the same kind our `coreml/` scripts already produce.

## Findings in their docs that we did not have (CLAIMED by them, measured on an M4; not reproduced here)

From `mil_spec/ANE_FRONTEND_SPEC.md` and `crates/mil_infer/src/fuzz.rs`:

- The call signatures and dictionary schema of `ANECValidate` / `ANECCompile`, and the result dictionary
  (`ModelMaxDramUsage`, per-tensor strides and interleave).
- The MIL dialect the ANE compiler accepts directly is the post-split subset: float tensors only; `gather`
  rejected in every spelling; int/bool compute rejected; slice bounds must be constants; `matmul` needs exactly
  one transpose flag; `rsqrt` needs `epsilon`.
- **`gelu` was rejected in all spellings** by their fuzzer on that build, although their own table lists it OK.
  Our model uses GELU, and `experiments/gelu_sensitivity/` measured what replacing it costs.
- Weight constants given as `BLOBFILE` were rejected by that front-end build; inline fp16 constants were accepted.
- A size limit in Core ML's ANE plan builder: a single program fails to load with error -14 somewhere between
  3164 and 3284 ops (`mil_spec/README.md`). Our small model has 377 nodes; the relevance is to the big model.
- State (`read_state` / `write_state`) is kept on-chip and works from `ios18` dialect; rules for it are listed.
- Timing they report: a self-emitted one-op program round-trips in 44.8 us minimum / 71.5 us mean through the
  daemon; an 8-layer stateful transformer shard runs at about 1.1 ms per step through `e5rt`.
- The performance-counter interface exists (`_ANEPerformanceStats`, counters such as `NEComputeCycles`) but
  they could not enable it: the stats buffer is a compile-time property they have not found the switch for.

## Overlap with what is already in this repo

- `experiments/ane_probe/` and the "Run ANE probe" code in `ios/` use `_ANEClient`, `_ANEInMemoryModel`,
  `_ANEInMemoryModelDescriptor`, `_ANERequest`, `_ANEIOSurfaceObject`, `_ANEDeviceInfo`. `mil_infer` uses the
  same client/request/surface classes but through `_ANEModel modelAtURL:` on a directory of precompiled files,
  plus two routes we have not touched (`e5rt_*`, `ANECCompile`).
- `experiments/aneforge/` checked our graph against a lookup table of per-chip limits. `mil_lint` is the same
  kind of thing (a rule-based placement predictor, not a compiler run).
- New relative to ours: the HWX container layout, the `ANECCompile` schema, the `e5rt` call sequence, the
  front-end dialect rules above, and the session/telemetry calls.

## Things to keep in proportion

- `coyote-apple` contains many documents unrelated to running a network on the ANE (`REVERSIBLE.md`, `BRAIN.md`,
  `BACKWARD_UNIVERSE.md`, `DIFFERENTIAL_PRIVACY.md`, encrypted/reversible computing, "organism" vocabulary). They
  were not assessed.
- Their latest hand-off (`coyote-apple/docs/HANDOFF-14B.md`, 2026-12-15) says some `mil_spec` work is local and
  unpushed, and that the core language has moved to a private repository. The public `coyote` may fall behind.
- All on-chip numbers are theirs, from one M4 Mac. There are recorded logs and certificates in `coyote-apple/demo/`
  but nothing here could check them.
- Not determined: whether any of this works on an A-series chip or inside an iOS app; whether `mil_onnx` handles
  our graph; whether the build is clean (not attempted).
