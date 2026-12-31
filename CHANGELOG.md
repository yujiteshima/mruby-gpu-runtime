# Changelog

All notable changes to `mruby-gpu-runtime` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
While the version is `0.x`, the C API (`include/gpu_runtime.h` and
`src/core/gpu_core.h`) may change between releases.

## [Unreleased]

### Added

- mruby's own GC counts what the buffers hold, where mruby has
  `mrb_gc_adjust_memory_usage()` (mruby/mruby#8132: mruby's `master`, after
  4.1.1; not in released 3.4.0, 4.0.0 or 4.1.x). `mrbgem.rake` finds it at
  build time, and it covers the buffers of every gem on this one.
  `GPU.gc_threshold` and the retry after a failed allocation stay as the
  backstop. With mruby 3.4.0, 4.0.0 and 4.1.x nothing changes, and neither do
  `gpu_core.h`, the C API or the keys of `GPU.memory` (#57).
- CI on mruby's `master`: `MRUBY_MASTER` and `MRUBY_MASTER_CHECK` in the CI
  template (#57).
- `test/core/memory_adjust_test.c`: what the core reports to a GC that counts
  the buffers, tested without mruby (#57).

### Changed

- CI builds Spinel at `77102de8`, which has matz/spinel#18888, #18889 and
  #18890: a package's C finds the headers of its dependencies (#57).
- The documentation says that this gem is on mgem-list
  (mruby/mgem-list#583), so that its name is enough to depend on it (#57).

### Fixed

- `test/spinel/test/errors_test.rb` accepts the message "Out of memory", which
  mruby `master` (after 4.1.1) keeps for its own `NoMemoryError`
  (mruby/mruby#8121) (#57).

## [0.2.0] - 2026-12-24

Release of the Ruby Association Grant 2026 runtime architecture: plain-C core,
Spinel packaging, GC-aware buffer pool, full roofline/HTML/diff profiler in both
mruby and Spinel, bilingual NumPy/CuPy & gem authoring guides, and standalone
core restart safety tests.

### Added

- Shader build helper and CI checks verifying that committed SPIR-V headers
  match their GLSL sources with glslang 16.6.0, plus using `__FILE_NAME__` in
  `gpu_rt_require` so full source paths are not embedded in binaries (#23).
- Initial profiler `GPU.profile { ... }`: per-dispatch GPU time via timestamp
  queries (with CPU-side fallback), wait reasons, host transfers, `#table`,
  `#trace`, and `#write_trace` for Perfetto / `chrome://tracing` (#22).
- GC-aware device memory management: automatic early full GC when buffer bytes
  grow past a threshold, GC-and-retry on allocation failure, `GPU.gc_threshold=`,
  `GPU.memory_limit=`, the `:memory` wait reason, and `GPU.memory` counters (#25).
- Bounded buffer pool reusing freed device buffers of matching size and usage,
  `GPU.pool_limit=`, and pool counters (`:pool_bytes`, `:pool_buffers`,
  `:pool_limit`, `:pool_hits`, `:pool_misses`) in `GPU.memory` (#29).
- Design document [`docs/spinel.md`](docs/spinel.md) for the Spinel form: a
  plain C core, two bindings (mruby and Spinel), and shared Ruby (#30).
- Spinel package (`spin.toml`, `gpu_runtime.rb`) over the C core, with
  `test/spinel/` run via `spin test` in CI and a second pass under
  `GPU_CORE_GC_STRESS=1` (#32).
- Exported `gpu_mrb_raise_last` and `gpu_mrb_collect_for` in
  `include/gpu_runtime.h` for other gems' mruby bindings built over a C core
  (#34).
- `maxStorageBufferRange` enforcement when creating storage buffers (in the
  core, covering both bindings) and `GPU.info[:max_storage_buffer_size]` (#37).
- Full profiler features: Ruby `file:line` source locations on dispatches,
  consecutive element-wise `#fusion_suggestions`, `GPU.benchmark`,
  `GPU.measure_bandwidth` / `GPU.measured_bandwidth`, per-dispatch `:bytes`,
  `:bandwidth_gb_s`, and `:bandwidth_ratio`, and `GPU.counters` for inspecting
  `VK_KHR_performance_query` availability (#42).
- Bilingual full NumPy/CuPy mapping guides (`docs/numpy-mapping.md` and
  `docs/numpy-mapping.ja.md`) covering all five mruby GPU gems, kept synchronized
  through `v0.2.0` (#43, #52, #53, #54).
- Bilingual GPU gem authoring guide (`docs/writing-a-gpu-gem.md` and `.ja.md`)
  and CI-tested minimal sample gem (`examples/mruby-gpu-minimal`) (#45), plus
  release & `mruby/mgem-list` documentation (#44).
- Spinel profiler support (`GPU.profile`, `GPU::Profile`, `GPU.benchmark`,
  `GPU.measure_bandwidth`, `GPU.counters`) sharing the plain-C core profiler
  engine with mruby (#49).
- Self-contained single-file HTML profiler report (`prof.html`,
  `prof.write_html`), measured-bandwidth roofline bottleneck classification
  (`prof.roofline`: `:memory_bound`, `:launch_bound`, `:compute_bound`), and
  memory/GC/pool/allocation-site diagnostics (`prof.memory`) (#50).
- Versioned JSON profile snapshots (`prof.to_json`, `prof.write_json`,
  `GPU::Profile.from_json`, `GPU::Profile.load_json`, schema
  `mruby-gpu-profile/1`) and before/after or cross-device comparison via
  `GPU::Profile.diff(before, after)` (#51).
- Tests of the C core on its own (`test/core/`), which CI runs on lavapipe under
  AddressSanitizer, UndefinedBehaviorSanitizer and the Vulkan validation layer
  (`CORE_TESTS` in the CI template) (#55).

### Changed

- Split the Vulkan runtime into a plain C core (`src/core/`,
  `src/core/gpu_core.h`) with no mruby headers and errors returned as values,
  under the mruby binding in `src/`; CI builds the core alone with gcc and clang
  under `-Wall -Werror` (#31).
- Trace test writes its temporary trace file next to the test instead of `/tmp`
  for portability (#39).

### Fixed

- Profiler test now counts a batch without GPU time as a failure, and
  `README.md` notes KosmicKrisp's timestamp behavior where the end timestamp
  lands nearly `2^64` ticks after the start (#38).
- Range-check `ticks_ns` before converting `double` to `uint64_t` in the
  profiler (#41).
- Stabilized the `:compute_bound` roofline test on slow arm64 lavapipe runners
  (#52).
- A buffer that outlives its device no longer reaches the next one. Releasing it
  after `gpu_core_shutdown()` and a new start put it in the new device's pool or
  destroyed it there, which crashed on lavapipe, and made the counts of
  `GPU.memory` wrap around. The core now records which device a buffer or a
  pipeline is of: releasing one of an earlier device frees its host memory only,
  and using one raises `GPU::Error`. `gpu_core_shutdown()` also gives the memory
  of buffers that were not released back to the device, which it used to leak
  (#55).
- With `GPU_CORE_GC_STRESS=1`, using a buffer after it was freed raises
  `GPU::Error` where it crashed in some Vulkan drivers (#55).

## [0.1.0] - 2026-12-02

Tagged as `v0.1.0` on commit `6cb106b` (committed 2026-11-23, tagged
2026-12-02). Verified on Raspberry Pi 5 (V3D, Mesa V3DV) and Mesa lavapipe in
CI.

### Added

- Vulkan compute core extracted from `mruby-gpu-narray` (#14).
- GitHub Actions CI on Mesa lavapipe, structured as a reusable template in
  [`docs/ci-template.md`](docs/ci-template.md) (#15).
- Public C API (`include/gpu_runtime.h`, API version 0.1) with opaque handles
  (`gpu_rt_context`, `gpu_rt_buffer`, `gpu_rt_pipeline`), `gpu_rt_*` functions,
  and `gpu_rt_require`, tested by `test/capi` (#16).
- Buffer dtype (`float32`, `uint8`, `uint16`, `int32`) and shape metadata up
  to `GPU_RT_MAX_DIMS` (4) (#18).
- Device selection (`GPU.devices`, `GPU.device=`, `MRUBY_GPU_DEVICE`) and
  feature reporting in `GPU.info[:features]` (`:storage_8bit`,
  `:timestamp_query`, `:subgroups`, `:memory_budget`) (#19).
- Unified `GPU::Error` exception hierarchy (`GPU::DeviceError`,
  `GPU::OutOfMemoryError`, `GPU::UnsupportedError`, `GPU::CompileError`) and
  `GPU::ShapeError` under `ArgumentError` (#20).
- Pipeline creation from SPIR-V and layout descriptions (storage buffers,
  uniform buffers, push constants), pipeline caching, and batch push-constant
  limits for Mesa V3DV (#21).

### Removed

- Removed `gpu_runtime_legacy.h`, moving internal declarations into
  `src/gpu_internal.h` (#17).

[Unreleased]: https://github.com/yujiteshima/mruby-gpu-runtime/compare/v0.2.0...main
[0.2.0]: https://github.com/yujiteshima/mruby-gpu-runtime/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/yujiteshima/mruby-gpu-runtime/releases/tag/v0.1.0
