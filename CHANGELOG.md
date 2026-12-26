# Change Log

## Unreleased

### 0.0.3 (In Progress — EMF-First & Multi-Backend Uplift)

- Bump workspace SemVer from `0.0.2` to `0.0.3` for cross-workspace `etalon-core` / `prism` unification.

- `etalon-render` supplies the PGA motor operations used by rigid-body simulation and supports resident 2D clip blends with caller-prepared bind geometry, control deltas, skinning and tangent reconstruction.

- `etalon-hal/gles`, `etalon-core`, `etalon-types`, and `prism` (`back::glsl`) add `DownlevelFlags::READ_ONLY_STORAGE_EMULATION` to emulate read-only storage buffers (`var<storage, read>`) via `RGBA32UI` data textures on GLES/WebGL2 targets without native SSBOs.

- `etalon-render` adds an opt-in shader variant that skips absent material maps while retaining the original default sampling path, and applies instance inverse-transpose normals in the ambient-occlusion prepass.

- Compute-pass benchmark shaders use one invocation per dispatch to avoid overlapping writes, fully populate their bindless descriptor arrays, and distinguish corrected results with v2 labels.

- GL fence waits preserve indefinite waits and finite deadlines across signed timeout chunks, and propagate driver wait failures instead of reporting them as timeouts.

- `etalon-render` applies diagnostic display gain to magnitude-only EMF slices, preserving source values and validity; the CPU oracle matches the GPU shader.

- `etalon-render` unifies EMF shader exports with the 64-byte field ABI and adds an explicit nearest-cell magnitude display mode with transparent missing samples.

- `etalon-model` resolves exact weight-name components, preserving Q/K normalization and expert scale tensors instead of aliasing them as projections.

- `cargo xtask test` stages Windows WARP beside binaries in `CARGO_TARGET_DIR`, including isolated test builds.

- `etalon-model` decodes Q5_0/Q5_1 upper-half high bits from the correct lanes, correcting quantized expert and embedding values.

- `etalon-render` corrects cascaded-shadow PCF receiver depths per texel, avoiding self-shadow rings and streaks while retaining bounded grazing fallback and contact shadows.

- `etalon-model-io` checks opened-file locality directly, allowing local NTFS volumes with newer device flags while retaining remote-file rejection and immutable lease exclusion.

- `etalon-reconstruct` keys seamless studio-grey backdrops by flooding low-chroma paper from the image border, so a luma-18 threshold no longer treats the whole frame as foreground and the visual hull can carve.

## 0.0.2.1 release (QualiaDB 0.0.41 synchronization — `v0.0.2.1-release`)

- Add `crates/etalon-reconstruct`: local image-to-mesh (multi-view visual hull, single-view relief, naive surface nets after MIT `fast-surface-nets-rs`) emitting OBJ plus OCC1 / Q42SDF16 volumetric sidecars. QualiaDB `.10d` (mesh, cardiac SKL1, VOX0, FEMC, MRP1, FIEL, MID2 electromagnetic field kind), sibling `.m64`, and `.emf` (`Q42EMF64`) are sealed by the QualiaDB `qualia-seal-10d` compiler so reconstruct does not fork those containers. This is the on-device alternative to the hosted `grok-imagine-3d` deferred `/v1/3d` job, which Zero Data Retention teams cannot call.

- Enforce canonical 5-field XOR parity (`subject ^ predicate ^ object ^ context ^ metadata`) in `etalon-nquin::NQuinWire` (`Q42-00`), aligning GPU/CPU wire validation with the Q42 v4 48-byte Super-Quin specification.
- Complete Wave 1 & 2 domain-neutral library migration into `etalon-render`, `etalon-sim`, `etalon-signal`, `etalon-tensor`, and `etalon-wgsl-forge` (skeletal animation, 10D spatial math/scene graph, B-rep/CSG/parametric geometry, DSP/vision/radar/acoustic kernels, and Prism SPIR-V/Forge executor optimizations).
- Harmonize explicit `authors` metadata across all workspace and standalone `Cargo.toml` manifests and align terminology with international human-rights instruments.
- Add `crates/etalon-vibe` implementing 8 zero-heap `VibeNamespaceProvider` domain suites (`gpu`, `mech`, `forge`, `render`, `signal`, `sense`, `p64`, `nquin` — 30 exported VibeScript functions with 5-field `NQuin48` ontological contracts) built on `vibescript-abi` (`0.0.41`).

- Reject known foreign device/queue leases and validate retained GPU owners before execution, mapping and completed readback. Tensor arenas now refuse reads through a different or lost device; Forge readback unmaps on errors as well as success.

- Add caller-buffered mixed Qwen35 CPU execution with gated full attention, explicit partial text rotary positions, checked model-wide state planning, and a reusable generic routed/shared MoE projection executor. Independent scalar fixtures cover intermediate states, caches and logits; failed tokens invalidate the sequence and withhold outputs. Native source-owner integration and additional expert encodings remain separate work.

- Preserve explicit generic MoE expert counts and selection widths through GGUF/FTW import, native P64 metadata and CPU dispatch. Admit up to 512 experts and 16 selections without silent truncation; retain legacy absent-setting behavior and byte-identical version-1 metadata. A checked version-2 metadata envelope carries routing settings.
- Add explicit Qwen35 CPU linear-layer roles, source-byte projections and transactional recurrence with caller-selected projection packing and ordinary normalization representation. Validate external recurrent-state budgets and propagate failed hybrid layers. Full-model Qwen execution and GPU qualification remain separate integration work.

- Add caller-buffered Qwen decay-before-prediction recurrence, explicit grouped/global projection unpacking, head normalization and gates. Preserve the existing recurrence API; independent two-token scalar fixtures and allocation measurements qualify the new CPU helpers. Full-model dispatch, quantized projection and local fused-packing provenance remain separate integration work.

- Use the exact finite f32 minimum in the inference top-k shader so browser WebGPU accepts the initialization constant.

- Migrate reusable inference execution, native backends, attention/projection resources, model preparation and optimization tooling into Etalon. P64 is the native model format; GGUF remains an import and compatibility boundary. Generic MoE routing, expert placement/residency, streamed execution and clustered operators are independent of Qwen architecture adapters. Qualia retains application authority and Webizen acceptance policy.
- Add an explicit standalone developer P64 CPU lab with bounded caller workspaces and owned artifacts, real execution receipts, and benchmark/search/campaign/ablation entrypoints. Unsupported model/backend profiles and unavailable quality or telemetry remain explicit.
- Share portable compute, rendering/readback, signal/science and isolated diagnostic worker implementations with host adapters. Add browser worker lifecycle and bidirectional shared-memory/transferable transports; copy bounded shared-memory messages into an ordinary buffer before browser `TextDecoder` use.

- Add caller-buffered Qwen PLE n-gram row selection and token history with borrowed configuration metadata. Preserve signed arithmetic, refusal order, partial output and EOS history behavior; table I/O and complete Qwen/MoE execution remain separate migration work.

- Add safe, no_std GPT-2/SmolLM tokenization over borrowed GGUF metadata, with caller-owned tables/workspaces, capacity/work limits and raw-byte decoding. Expose semantics version 1 for host binding: consistent legacy scalar whitespace handling and explicit refusal of unresolved byte symbols. Existing tokenizer/SIMD APIs, chat formatting and heuristic stop policies remain unchanged.

- Add explicitly requested, full-digest-verified local model snapshots with byte/read/write budgets, retained immutable leases and retryable cleanup ownership. Caller-provided readers do not imply remote coherence or authority; existing model loaders remain unchanged.

- Add Qwen vector, group-normalization and Hyper-Connection arithmetic to `etalon-inference-kernel`, preserving caller buffers, refusal order and distinct floating-point associations. Model preparation and complete streamed execution remain separate from these helpers.

- Add existing MoE routing, NVFP4 row/GEMV and convolution/GatedDeltaNet primitives to `etalon-inference-kernel`, preserving numerical order, caller-buffer contracts and documented compatibility limits. Full Qwen/MoE model execution and Qualia consumer adoption remain separate qualification gates.

- Add `etalon-model-io` for retained local-NTFS Windows model byte leases and ordered full-content bundle identities, with explicit byte limits and unsupported-platform errors. Keep portable model parsing unsafe-forbidden; consumer admission, remote backing, device-state binding and loader adoption remain separate.

- Add a separate allocation-free artifact event contract with explicit developer and host-verified governed modes, byte/event budgets and one-use accepted records. Preserve token APIs; actual authority, immutable byte backing, lineage and delivery remain host responsibilities.

- Add backend ownership checks for native device/queue pairs and a checked shared pair for compute/render integration. Unknown and WebGPU ownership remain explicitly unverifiable; existing lane construction is preserved.

- Add optional borrowed GGUF CPU bindings and an explicitly selected standalone developer runner with bounded pretokenized input, caller-owned workspace, numerical transactions and reproducible state digests. Preserve native scalar arithmetic; normal Webizen token acceptance remains a separate host integration requirement.

- Add a caller-buffered tentative dense CPU step with checked full-workspace undo, exclusive pending ownership and bit-exact restoration on abort/error/drop/unwind. Actual Sentinel approval and host sampler/grammar/publication state remain required integration responsibilities; numerical commit is not permission.

- Add optional portable GGML row codecs and Q4 conversion to `etalon-model`, preserving the original dtype/layout/arithmetic and low-level input preconditions. The default model crate remains dependency-free/no_std; the codec feature uses std and optional half/bytemuck dependencies.

- Add dense CPU transformer execution to `etalon-inference-kernel`, with caller-owned KV/workspace, checked byte budgets and primitive tensor-kernel adapters. Preserve forward-operation and partial-failure order; tokenizer, model policy, governance and state rollback remain host responsibilities.

- Add `etalon-inference` budget and KV-page ownership mechanics, with the existing reference-count, copy-on-write metadata, prefix registry and radix behavior. Semantic prefix identity derivation, device copies, scheduling and governance remain host responsibilities.

- Add dependency-free `etalon-inference-kernel` with the existing dense/Q4_K scalar operators, caller workspace contracts, paged attention reference and CUDA source templates. Preserve numerical behavior and existing API limitations; this additive library does not yet replace consumers or qualify device execution.

- Add detailed P64 planning errors identifying the failing field, tensor and checked operation. Existing planning APIs preserve their error categories, validation order, output bytes and refusal behavior.
- Add allocation-free GGUF metadata traversal with explicit byte/work/depth limits, nonrecursive arrays, version/alignment policies, borrowed raw tensor fields and full 64-bit name hashes. Complete parsing and a sticky-error successful-prefix cursor remain separate from caller tokenizer and model interpretation.
- Add sized P64 layout planning and bounded two-pass payload streaming, including the legacy FFN layout. Enforce frozen workspace requirements, exact byte counts and CRC replay consistency; typed failures explicitly report incomplete output. Numerical conversion and atomic file publication remain caller responsibilities.
- Add fixed-capacity residency accounting with deterministic LRU eviction. Failed resize preserves existing state, aggregate overflow triggers admission checks, and maximum-valued ticks remain eligible for eviction. Existing pin and explicit-release behavior is preserved; physical resource retirement remains the caller's responsibility.
- Add caller-buffered P64 planning and writing for prepared borrowed tensor payloads, with explicit output/scratch budgets and the existing GGUF, raw-tensor and vision layout profiles. Structural refusal preserves caller buffers; format interpretation and streaming transforms remain separate.
- Add `etalon-model` with P64 v4 layouts and an allocation-free borrowed reader, explicit integrity modes, bounded views and contextual errors. Preserve raw unknown metadata and padding; environment policy, semantic interpretation, compilation and consumer adapters remain outside this initial reader.
- Add dependency-free `etalon-resources` classified byte reservations with caller-supplied budget snapshots, checked concurrent admission and lifetime-bound release. The accounting library does not select devices or set application policy.
- Add dependency-free migration evidence validation and numerical comparison in `etalon-qualification`. Validation checks declarations against frozen expectations; it does not authenticate hardware execution or approve runtime cutover.
- Add `etalon-inference-contract` with explicit developer, fixture and host-verified governed session metadata, candidate binding and fail-closed control transitions. Model execution, real Webizen integration, publication and numerical restoration remain embedding responsibilities.

- Reuse hidden activations within CUDA fused-FFN blocks, preserving FP32 accumulation order and checked tensor shapes; add a CPU-checked profiling example and hidden-tile boundary qualification.
- Extend the RTX A2000 Vulkan sparse-multiview clear workaround to the reproduced driver 616.92 issue during CUDA Toolkit 13.4.3 qualification.
- Explain the ecosystem-wide interim licensing approach shared with QualiaDB and other constituent projects, linking to the developing licensing and rights fabric without changing current licence terms.
- Record the exact wgpu 30.0.0 source snapshot forked under MIT to begin Etalon development, distinguishing inherited foundations, subsequent improvements, and new Etalon libraries.
- Add shared Forge routing between portable shader output and CUDA-C, with explicit CUDA preference, device matching, fallback reasons, and native CUDA-C-to-PTX compilation.
- Add owned native CUDA execution with checked FP32 affine, tensor matrix-vector, and IQ-power operations, plus explicitly unsafe supplied-PTX execution. Preserve unsupported errors for the legacy raw-pointer CUDA lane instead of reporting fabricated completion.
- Add resident CUDA GEMV, GEMM and fused-FFN execution, plus reusable supplied-kernel dispatch with declared argument types and buffer sizes.
- Add reusable CUDA signed-i16 IQ processing with endian/scale validation and bounded provider admission. Native prepared Vulkan IQ uses the same Forge kernel specification.
- Allow Vulkan allocations to use compatible heaps within budget when the preferred CPU-visible device-memory heap is exhausted.
- Avoid excessive WGSL parser stack use for nested expressions and templates while preserving the existing recursion limit.
- Correct SPIR-V bounds checking for runtime arrays inside buffer binding arrays, including guarded descriptor access when reading buffer lengths.
- Preserve inactive Vulkan multiview layers on the reproduced NVIDIA and Intel device/driver combinations.
- Validate planar texture rendering against parent-image support before native resource creation; reject unsupported dimensions, mip counts, multisampling, and transient planar attachments.
- Stop advertising nonuniform storage-texture arrays on Intel HD 530 with DX12 driver 31.0.101.2111, where dynamic loads return incorrect results. Uniform storage arrays remain supported.
- Add the shared IQ-power kernel to WGSL, CUDA-C, HLSL, and MSL emission. PTX output requires an explicit compute capability through `emit_shader_ptx`.
- Honor `ETALON_ADAPTER_NAME` and print adapter/driver identity in standalone prepared-compute qualification tests.
- Select the available DX12 compiler automatically in the GPU test harness instead of requiring a compiled-in static DXC.

## 0.0.2 documentation maintenance

- Describe Etalon as foundations for EMF synthesis, sensing and compute designed specifically for QualiaDB; retain source-backed capability and qualification boundaries. No package version or library code changes.

## 0.0.2 release publication

- Publish the final 0.0.2 snapshot as `v0.0.2-release`, preserving the historical prerelease tag. Stable/latest and the 0.0.2 maintenance line identify qualified releases; further development remains on dev.
- Expand Pages with whole-library capabilities and test evidence; publish release documentation from stable. Add independent Git-consumer qualification.

<!--
Please add your PR to the changelog! Choose from a top level and bottom
level category, then write your changes like follows:

- Describe your change in a user friendly format. By @yourslug in [#99999](https://github.com/mediaprophet/etalon/pull/99999)

You can add additional user facing information if it's a major breaking change. You can use the following to help:

```diff
- Old code
+ New code
```

Top level categories:

- Major changes
- Added/New Features
- Changes
- Bug Fixes (that don't change API)
- Performance
- Documentation
- Dependency Updates
- Examples
- Testing/Internal

Bottom level categories:

- General
- prism
- Validation
- DX12
- Vulkan
- Metal
- GLES / OpenGL
- WebGPU
- Emscripten
- Hal
-->

This changelog covers Etalon development: improvements to inherited functions and new Etalon libraries and systems. The starting source was an MIT-licensed fork of [wgpu revision `e084b66aab767940ff1236604d194c9e1c2844b0`](https://github.com/gfx-rs/wgpu/tree/e084b66aab767940ff1236604d194c9e1c2844b0), whose workspace declared version `30.0.0`, before Etalon work began on 20 October 2026. For earlier history, see the [wgpu changelog at that snapshot](https://github.com/gfx-rs/wgpu/blob/e084b66aab767940ff1236604d194c9e1c2844b0/CHANGELOG.md).

## 0.0.2 — continuing development; mobile qualification failed

### Version correction

The agent changed the development version to 0.0.3 without the user's instruction while the requested mobile GPU outcome remained unsuccessful. This created a misleading progress signal and avoidable review/retest work. Development is restored to 0.0.2; prior commits remain in the audit history. No 0.0.3 tag or release was created. CI success does not establish successful mobile qualification. See the [continuing-development notes](docs/releases/0.0.2-development.md).

### Follow-up portability and diagnostics

- Keep browser app controls disabled until their handlers load; expose bounded startup failures, timeouts and build identity in downloadable receipts. Capture module transport failures in browser qualification.
- Add explicit Rust/WASM BLE GATT access, bounded notification receipts, browser network metadata and permission-mediated camera capture with bounded frame processing. Unsupported radio scans and unknown infrared capability remain explicit.
- Add an installable Rust/WASM test app with hash-verified offline assets, explicit app-mode diagnostics and a bounded OPFS receipt vault. Storage persistence is requested only by the user; saved reports remain local and can be exported or deleted.

- Add a Rust/WASM WebGL2 rendering fallback when WebGPU adapter acquisition is unavailable. Verify offscreen WGSL rendering through pixel readback and report it separately; WebGPU compute qualification remains failed when no WebGPU adapter is acquired.

- Preserve the selected browser feature level in canvas association checks and expose the optional `CORE_FEATURES_AND_LIMITS` feature without enabling it implicitly.
- Add four-storage-buffer attention with caller-buffered weight/mask packing; retain the existing attention API. Pack radix key/index records to reduce storage bindings, with explicit stage passes and validated readback.
- Capture bounded CDP rendering warnings before Android qualification starts, retain diagnostics on failure, and add an independent forced-fallback adapter probe. A separate Rust/WASM errors-only diagnostic identifies failing acquisition tests and API steps with source/version metadata.
- Replace native per-token readback threads with cancellation-scoped, nonblocking executor polling. Physical Pixel adapter acquisition remains unresolved.

- Add bounded WebGL renderer evidence and read-only Android setting/firmware/GPU metadata, retaining unknown states without inferring a WebGPU refusal gate.
- Enable inherited WebGPU consumers, target-gate native provider dependencies and CUDA/OS interop while preserving portable sensor contracts, and expose asynchronous GPU IQ-power processing on WASM.

### Mobile browser portability and resource ownership

- Browser reports include bounded local debug logs with exact source/library versions and browser/device metadata. Optional metadata retains availability status; acquisition controls do not count as GPU passes.

- Preserve optional browser limits and adapter diagnostics, move float-canvas probing to explicit asynchronous capability discovery, and add recorded Core/Compatibility/Auto qualification profiles without silently weakening caller requirements.
- Add portable GPU radix/sieve and token readback, bounded tensor-arena allocation, corrected 96-byte fused-attention uniforms, and top-k edge-case handling. Android NPU discovery remains distinct from runtime or execution verification.
- **Breaking:** construct submission leases through `HalComputeLane::lease_submission`; unrestricted construction/public resource fields are removed and reclamation is gated by issuing-queue completion. See the [mobile resolution disposition](docs/mobile-resolution-2026-11-01.md) for migration and native async polling requirements.
- Expand browser qualification to 20 cases, including 18 GPU cases, with optional ADB device selection. Qualification requires every declared case to execute successfully; physical-device results remain separate from hosted checks. No mobile performance or CTS result is claimed.

### Browser error reporting

- Restore upstream's default Core adapter-request shape while retaining explicit Compatibility requests; show failed GPU qualification prominently when the browser suite cannot execute GPU work.

- Preserve browser adapter-request rejection details instead of misreporting them as an unavailable adapter.

## 0.0.2 — historical prerelease snapshot

### Release preparation

- Prepare the 0.0.2 Git source release; [release notes](docs/releases/0.0.2.md) describe capabilities, usage, qualification boundaries and unchanged licensing.

### Added/New Features

- Added a revision-matched Rust/WASM browser test page with 13 portable/GPU cases, render readback and local reports, alongside a broader Etalon capability guide. Core/compatibility adapter selection and workload-sized required limits exercise actual device capabilities.

- Add private prepared Vulkan execution and a sensing IQ-power live provider
  that reuses upload, command, submission and readback resources. Caller sample
  buffers are bounded; target allocation and driver qualification remain explicit.

- Add an opt-in RTL-SDR receive adapter with explicit local runtime/dependency
  admission, device policy gates and caller-owned I/Q buffers. Native read
  deadlines and hardware qualification remain external requirements.

- Add an isolated sensing vendor workspace with portable DSP routing, a native
  Hexagon IQ-power service, synchronous FastRPC host transport and bounded local
  artifact admission. Hardware execution and deployment qualification are deferred.

## v0.0.1 (in development)

First Etalon version, forked from wgpu 30. The `v0.0.1` tag was created on 2026-10-21 before the version was complete; work on v0.0.1 continues on the `v0.0.1.x` branch.

### Major changes

- `etalon-tensor` residency-key sets now use `hashbrown::HashSet`: callers assigning `CudaMegaPassExecutor::resident_weights` or calling `collect_and_validate_layer_keys` must use that collection type. `register_resident_weight` is unchanged.
- `Queue::submit` now returns `Option<SubmissionIndex>`. A failed native submission has no waitable index; the browser backend always returns `None`, and synchronous browser waits return `PollError::CantWait`.
- Renamed the `wgpu` crates, modules and documentation to `etalon` (`etalon`, `etalon-core`, `etalon-hal`, `etalon-types`, `etalon-core-remote`, `etalon-core-remote-types`, `etalon-sync`, `etalon-prism-bridge`, `etalon-info`). `prism` and `prism-types` keep their names. (5e1908e38 and earlier)
- Set every workspace package to version `0.0.1` with `publish = false`. Etalon is consumed through git, not crates.io. (f20f5abaf, ed0b671d8)
- Licensing: Etalon modifications and additions are CC BY-NC-ND 4.0 (`LICENSE`, `LICENSE-QUALIA`). Upstream wgpu license texts are kept in `upstream-licenses/`. (bcfb954fb, 29df9cf5e)
- Environment variables use the upper-case `ETALON_` prefix (for example `ETALON_BACKEND`, `ETALON_ADAPTER_NAME`, `ETALON_POWER_PREF`, `ETALON_VALIDATION`). The initial rename had produced lower-case `etalon_*` names; those are no longer read, and neither are upstream's `WGPU_*` names.
- WGSL extensions specific to this implementation use the `etalon_` prefix (for example `enable etalon_ray_query;`, `enable etalon_cooperative_matrix;`). Upstream's `wgpu_*` spellings are not accepted.
- Branch model: `dev` (development), `latest` (experimental users, default branch), `v0.0.1.x` (the v0.0.1 version line and its fixes), and `stable` (general use, to be created when v0.0.1 is complete).

### Added/New Features

- Browser `Instance::request_webgpu_adapter` supports explicit compatibility-level adapter requests while retaining browser validation.
- Prism's HLSL `Options::force_vertex_view_index` forwards fragment view indices through a flat vertex output for drivers that mishandle pixel `SV_ViewID`.
- Extension crates under `crates/`: `etalon-agent`, `etalon-nquin`, `etalon-render`, `etalon-tensor`, `etalon-wasm` and `etalon-wgsl-forge`. (e1193443a)
- Implementation work across the foundation/types/sync, prism IR/frontends/validation, prism backends, `etalon-core`, `etalon-hal`, and surface/deno/examples layers. (9ebe40ef3, 2aa8295a5, baf80e4c5, 38c7237d2, e6ac82c3d, 38723252e)

### Bug Fixes

- Forge manifests only label matching, source-bound Prism reports as validated. Numerical comparisons reject invalid tolerances and nonfinite reference values.

#### General

- Sparse multiview clears, resolves and discards track only selected layers, preserving inactive user data and initializing unwritten layers before reads.
- Buffer-mapping failures invalidate the device immediately and deliver device-loss callbacks after resource locks are released, allowing callbacks to reenter the API safely.
- Experimental buffer device addresses and host-memory imports now require explicit unsafe experimental-feature opt-in.
- Identifiers broken by the rename are back to Rust naming conventions: `Etalon*` types and enum variants (for example `ImplementedEnableExtension::EtalonRayQuery`, `EtalonContext`) and upper-case constants and statics (`INSIDE_ETALON_PASSES`, `ETALON_CTS_XTASK`).
- `etalon-wgsl-forge`: generated shaders now use `enable etalon_cooperative_matrix;` and `enable etalon_ray_query;`, which Etalon's WGSL front end accepts. They previously used upstream's `wgpu_*` spellings, which it rejects.
- `etalon-core`: a range-tracking test called a non-existent `RangedStates::append` and stopped the crate's tests from compiling. It now uses `isolate` and `coalesce`.
- `etalon-render`: EMF pipeline entry points now match the shader's `vertex_main` and `fragment_main`. (4e77ca3f7)

#### WebGPU

- `Device::pop_error_scope` no longer panics on `wasm32` when the error scope caught no error and the browser resolves it to `null` or `undefined`. Unexpected JavaScript errors now surface as `Error::Internal` instead of a panic. (bcfb954fb)
- `request_device` omits `requiredLimits` keys that the adapter does not expose. This avoids `OperationError` when browsers remove limits such as `maxInterStageShaderComponents`. (bcfb954fb)

#### Vulkan

- Lavapipe multiview passes avoid driver defects in discarded color attachments and sparse resolves without disabling memory poisoning.
- Prism folds subgroup gathers from the current invocation into their evaluated input, preserving argument side effects and avoiding unnecessary self-shuffle instructions.
- `BFLOAT16_KHR` is matched by its raw discriminant (`1000141000`). (dfbaad4c3)

#### DX12

- Pipeline state streams now enforce native descriptor alignment and copy C-structure padding without reading uninitialized bytes.
- Intel device `0x5917` with driver `31.0.101.2141` no longer advertises non-uniform storage texture array indexing after reproduced incorrect reads. Uniform arrays remain supported; see `docs/dx12-intel-storage-array-limitation.md`.

#### Hal

- The `static-dxc` feature links the pinned `mach-dxcompiler-rs` 0.1.7 compiler and derives supported shader models from the compiler version. Native dependency provenance is documented separately.
- GLES buffer storage and mapping use separate access masks, fixing invalid readback mappings for buffers that also receive copies or query results.

### Documentation

- README: upstream attribution to [gfx-rs/wgpu](https://github.com/gfx-rs/wgpu), a git-dependency quickstart matching the current API, the homepage, the branch model, and an environment-variable section.
- `upstream-licenses/`: restored the upstream MIT copyright notice (`The gfx-rs developers`) and clarified which material each license covers.
- Workspace `homepage` is <https://mediaprophet.github.io/etalon/>.
- This changelog records Etalon changes only. Upstream history is linked above rather than copied.
- Removed dead links and links to crates.io/docs.rs for Etalon crates; Etalon is not published to crates.io.

### Dependency Updates

- Workspace dependencies harmonized with consuming projects. (0c9e6c466)

### Testing/Internal

- Reviewed all 62 upstream commits after the 18 October fork point and ported applicable resource-validation, pipeline-override, MSL, Metal, browser-cache, staging and texture-blit fixes with regression coverage. See `docs/upstream-review-2026-10-30.md`.
- Added bounded NPU discovery and separate discovery/runtime/workload/execution states in `etalon-agent`; submitted commands and scalar CUDA fallback work no longer claim verified hardware execution.
- Retired the embedded Deno WebGPU CTS tooling and its dependencies. QualiaDB now provides a VibeScript integration harness; the resulting conformance coverage loss is documented in `docs/conformance-coverage.md`. Existing Rust tests are retained.
- Removed wgpu's community, governance and contribution setup (contributing, governance, code of conduct and security policies; issue and PR templates; maintainer approval and changelog PR gates; merge-queue, review and release checklists).
- Removed legacy CI services and automation (Renovate, Codecov, daily scheduled runs, the `Lazy` workflow). Docs and examples deploy to this repository's `gh-pages` branch.
