[English](writing-gpu-gems.md) | [日本語](writing-gpu-gems.ja.md)

# Writing a GPU gem for mruby

This guide takes you from an empty directory to a tested, CI-verified, published
mruby GPU gem built on [mruby-gpu-runtime](../README.md). If you know mruby and
Vulkan compute basics, you can follow it directly to a working gem.

Every step matches the working sample gem in
[`examples/minimal_gem/`](../examples/minimal_gem/) (`mruby-gpu-scale`), which
implements `out[i] = in[i] * scale` using only the public C API in
[`include/gpu_runtime.h`](../include/gpu_runtime.h).

## Contents

1. [Choosing your path: C API or pure Ruby](#1-choosing-your-path-c-api-or-pure-ruby)
2. [Gem layout and `mrbgem.rake`](#2-gem-layout-and-mrbgemrake)
3. [Writing a GLSL compute shader and embedding SPIR-V](#3-writing-a-glsl-compute-shader-and-embedding-spir-v)
4. [Calling the shader from C (`gpu_runtime.h`)](#4-calling-the-shader-from-c-gpu_runtimeh)
5. [Calling shaders without C (`mruby-gpu-kernel`)](#5-calling-shaders-without-c-mruby-gpu-kernel)
6. [Tests with fixtures](#6-tests-with-fixtures)
7. [CI on Mesa lavapipe](#7-ci-on-mesa-lavapipe)
8. [Checking on real devices](#8-checking-on-real-devices)
9. [Publishing and registering in `mruby/mgem-list`](#9-publishing-and-registering-in-mrubymgem-list)
10. [Sample gem walkthrough (`examples/minimal_gem/`)](#10-sample-gem-walkthrough-examplesminimal_gem)

---

## 1. Choosing your path: C API or pure Ruby

You do not always need C or your own mrbgem. Pick the lightest option that fits
your algorithm:

| Approach | Runtime `glslangValidator` needed? | Best for |
|---|---|---|
| [`mruby-gpu-kernel`](https://github.com/yujiteshima/mruby-gpu-kernel): `GPU.fuse`, `GPU.kernel`, `map` / `sum` | No if precompiled (AOT table); yes otherwise | Element-wise expressions, broadcasting, `where`, fixed-count `iterate`, float32 reductions |
| `mruby-gpu-kernel`: `GPU::RawKernel` / `GPU.raw_kernel` | No if exact GLSL is in AOT table; yes otherwise | Prototypes needing hand-written GLSL (neighbor stencils, shared memory, in-place updates, multiple outputs). **Trusted GLSL only** — see [section 5](#5-calling-shaders-without-c-mruby-gpu-kernel) |
| Custom gem on `include/gpu_runtime.h` (this guide, sections 2–4) | **No** (SPIR-V committed as C headers) | Reusable libraries, zero runtime shader-compiler dependency, custom Ruby classes/methods, uniform buffers, or Spinel support via a plain-C core |

Both approaches share the same Vulkan device, buffers, cached pipelines, buffer
pool, GC policy, profiler (`GPU.profile`), and deferred dispatch batch managed by
`mruby-gpu-runtime`.

---

## 2. Gem layout and `mrbgem.rake`

A minimal gem using the C API looks like [`examples/minimal_gem/`](../examples/minimal_gem/):

```
mruby-gpu-scale/
  README.md
  mrbgem.rake              # depends on mruby-gpu-runtime (and optionally mruby-gpu-narray)
  mrblib/
    gpu_scale.rb           # idiomatic Ruby helpers layered on top of the C methods
  shader/
    Makefile               # compiles *.comp -> src/shader/*_spv.h (glslang 16.6.0)
    scale.comp             # GLSL compute shader source
  src/
    gpu_scale.c            # mruby C binding using <gpu_runtime.h>
    shader/
      scale_spv.h          # committed SPIR-V C header (no glslang needed at build time)
  test/
    fixtures/
      scale_ref.txt        # golden reference outputs (committed)
    scale_test.rb          # test script printing "ALL TESTS PASSED"
```

### `mrbgem.rake` template

```ruby
MRuby::Gem::Specification.new('mruby-gpu-scale') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Your Name'
  spec.version = '0.1.0'
  spec.summary = 'Minimal sample GPU gem: scales a float32 buffer on Vulkan via mruby-gpu-runtime'

  # mruby-gpu-runtime is not on mgem-list yet, so name the repository and branch.
  # Without `branch: 'main'`, mruby clones `master`, which does not exist.
  # The include path (gpu_runtime.h) and the Vulkan loader come with it.
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'

  # Optional: add mruby-gpu-narray if your methods accept/return GPU::SFloat,
  # GPU::UInt8, GPU::UInt16, GPU::Int32, or GPU::SComplex.
  # spec.add_dependency 'mruby-gpu-narray', github: 'yujiteshima/mruby-gpu-narray', branch: 'main'
end
```

Notes:

- **No linker flag or include path is needed.** `mruby-gpu-runtime` adds
  `-lvulkan` and exports `include/` via `spec.export_include_paths`, so even
  transitive dependents reach `<gpu_runtime.h>` on mruby 4.0.
- **No build step for shaders.** mruby compiles `src/*.c` automatically, and
  `#include "shader/scale_spv.h"` resolves relative to `src/gpu_scale.c`.
- **Always specify `branch: 'main'`** on GitHub dependencies that have no
  `master` branch.
- **Verify the dependency line.** When `build_config.rb` lists
  `mruby-gpu-runtime` by local path, mruby never reads your `add_dependency`
  source options. Build once with a `build_config.rb` that lists *only* your
  gem so mruby actually fetches `mruby-gpu-runtime` from GitHub.
- **Do not call Vulkan directly.** Keep `libvulkan` isolated inside
  `mruby-gpu-runtime` so all GPU gems share one device, queue, buffer pool, and
  deferred batch.

### Optional: splitting `src/core/` for Spinel

If you want your gem to run under both mruby and [Spinel](spinel.md) (compiled
ahead of time to a standalone binary with no VM), split the C code in two:

- **`src/core/*.c` + `src/core/*.h`** — plain C with **no `mruby.h` and no
  `gpu_runtime.h`**. Calls `<gpu_core.h>` instead, uses `malloc`/`free`, returns
  `NULL` or `-1` on error, and records failures with `gpu_core_fail(kind, fmt, ...)`.
- **`src/*.c`** — thin mruby binding. Calls `gpu_mrb_collect_for(mrb)` before any
  core call that may create a buffer, and calls `gpu_mrb_raise_last(mrb)` when
  the core reports failure so kinds map to the exact same `GPU::Error` /
  `ArgumentError` classes as the `gpu_rt_` API.

In `mrbgem.rake`, add `src/core` to `spec.cc.include_paths`, append
`src/core/*.c` to `spec.objs`, and export `src/core` via
`spec.export_include_paths`. Add a `spin.toml` next to `mrbgem.rake`:

```toml
[package]
name = "gpu_mygem"
version = "0.1.0"
sources = ["src/core/*.c"]
exclude = ["src/*.c"]
```

Because Spinel does not put dependency headers on a package's C include path
yet, dual-form gems (`mruby-gpu-narray`, `mruby-gpu-kernel`, `mruby-gpu-image`,
`mruby-gpu-camera`) carry a checked copy of `gpu_core.h` in `src/core/` and
verify it matches `mruby-gpu-runtime` in CI (see [`docs/spinel.md`](spinel.md)
and [`docs/ci-template.md`](ci-template.md)). If you target mruby only, skip
`src/core/` and stay on `<gpu_runtime.h>`.

---

## 3. Writing a GLSL compute shader and embedding SPIR-V

Commit each compiled shader as a C header (`src/shader/<name>_spv.h`). Users
never need `glslangValidator` to build your gem, and the compiled binary reads
no shader files at runtime.

### GLSL source (`shader/scale.comp`)

```glsl
#version 450

layout(local_size_x = 256) in;

layout(set = 0, binding = 0) readonly buffer InBuf  { float src[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };

layout(push_constant) uniform PushConstants {
    uint n;
    float scale;
} pc;

// dst[i] = src[i] * scale: two storage buffers and 8 bytes of push constants.
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < pc.n) {
        dst[idx] = src[idx] * pc.scale;
    }
}
```

Key Vulkan compute details for portability across Raspberry Pi 5 (V3DV), Apple
silicon (MoltenVK), and lavapipe:

- **Descriptor set 0 ordering.** `mruby-gpu-runtime` places storage buffers at
  `binding = 0 .. storage_buffers - 1`, followed by uniform buffers at
  `binding = storage_buffers .. storage_buffers + uniform_buffers - 1`. Keep
  `gpu_rt_layout` accurate — the runtime does not inspect the SPIR-V.
- **Push constants.** Must be a multiple of 4 bytes and within
  `max_push_constant_size` (Vulkan guarantees at least 128 bytes). Match the C
  struct layout and field types exactly.
- **Tail guard.** Dispatching `(n + 255u) / 256u` workgroups runs extra threads
  when `n` is not a multiple of `256`; always guard `if (idx < pc.n)`.
- **Integer overflow.** If you write signed integer arithmetic in GLSL, do
  wrapping arithmetic on `uint` (for example `int(uint(x) + uint(y))`). Metal
  (via MoltenVK) treats signed `int` overflow as undefined behavior and can
  optimize away comparisons such as `x + 1 > x`.
- **8-bit and 16-bit buffers.** Not every device enables 8-bit/16-bit storage
  buffer access. Runtime buffers are always padded to whole 32-bit words, so a
  portable shader can declare `uint data[]` and unpack bytes/halfwords with
  shifts and masks (or check `gpu_rt_context_has_feature(mrb, ctx, GPU_RT_FEATURE_STORAGE_8BIT)` first).
- **Avoid assuming `float64`.** Embedded GPUs such as the Raspberry Pi 5's V3D
  do not provide shader `double`.

### Embedding helper (`shader/Makefile`)

```make
# After editing a shader: make -C shader, with glslang 16.6.0, the
# GLSLANG_VERSION of .github/workflows/ci.yml. Commit the headers.
GLSLANG ?= glslangValidator

all: $(patsubst %.comp,../src/shader/%_spv.h,$(wildcard *.comp))

../src/shader/%_spv.h: %.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --vn gpu_scale_$*_spv $< -o $@

.PHONY: all
```

Rules to follow:

1. **Prefix array names with your gem name** (`--vn gpu_scale_$*_spv`). The
   generated `const uint32_t` array has external linkage; two gems with a shader
   called `scale` would fail to link together if both used `scale_spv`.
2. **Include each generated header in exactly one `.c` file**, because it
   defines the array.
3. **Pin glslang `16.6.0`** (`glslangValidator --version` prints
   `Glslang Version: 11:16.6.0`). glslang writes its version comment on line 1
   (`// 1116.6.0`), and different versions can emit different SPIR-V. Ubuntu
   24.04's `glslang-tools` package is 15.1.0, which does not match; download the
   [Khronos glslang 16.6.0 release](https://github.com/KhronosGroup/glslang/releases/tag/16.6.0)
   or use Homebrew on macOS.
4. **Commit `.comp` and `*_spv.h` together** after running `make -C shader`.
5. **Validate with `spirv-val`:**

   ```sh
   ruby -e 'STDOUT.binmode; STDOUT.write(ARGF.read.scan(/0x\h{8}/).map(&:hex).pack("V*"))' \
     src/shader/scale_spv.h > scale.spv
   spirv-val --target-env vulkan1.1 scale.spv
   ```

   `mruby-gpu-runtime` creates its Vulkan instance for Vulkan 1.1, so validate
   against `vulkan1.1`. (Keep only one SPIR-V module and no unrelated 8-digit
   hex literals in each `*_spv.h`.)

---

## 4. Calling the shader from C (`gpu_runtime.h`)

`<gpu_runtime.h>` is the only runtime header a gem needs. Every function takes
`mrb_state *mrb` first, accepts descriptor structs filled with designated
initializers, and raises a Ruby exception on failure (except
`gpu_rt_pipeline_create` when you pass a non-NULL `error_out`).

### 4.1 API version check in `gem_init` and cleanup in `gem_final`

Call `gpu_rt_require` **first** in your gem's init function with literal version
numbers (not the `GPU_RT_API_VERSION_*` macros), and release cached pipeline
handles in `gem_final` (which runs before `mruby-gpu-runtime` shuts down the
Vulkan device):

```c
static gpu_rt_pipeline *g_scale_pipe;

void mrb_mruby_gpu_scale_gem_init(mrb_state *mrb) {
  gpu_rt_require(mrb, 0, 1);

  struct RClass *gpu   = mrb_module_get(mrb, "GPU");
  struct RClass *scale = mrb_define_module_under(mrb, gpu, "Scale");
  struct RClass *buf   = mrb_define_class_under(mrb, scale, "Buffer", mrb->object_class);
  MRB_SET_INSTANCE_TT(buf, MRB_TT_CDATA);
  mrb_undef_class_method(mrb, buf, "new");
  /* define class/instance methods ... */
}

void mrb_mruby_gpu_scale_gem_final(mrb_state *mrb) {
  gpu_rt_pipeline_release(mrb, g_scale_pipe);
  g_scale_pipe = NULL;
}
```

On clang 9+ and GCC 12+, `gpu_rt_require` uses `__FILE_NAME__` so the source
directory path is not baked into the binary; older compilers fall back to
`__FILE__`. `gpu_rt_require` does not start Vulkan.

### 4.2 Context, features, and limits

```c
gpu_rt_context *ctx = gpu_rt_context_get(mrb);   /* starts Vulkan on first call */
```

A gem never picks the device; the user does via `GPU.device=` or
`MRUBY_GPU_DEVICE`. Inspect device capabilities before relying on optional
features or large layouts:

- `gpu_rt_context_info(mrb, ctx, &info)` — device name, Vulkan API version,
  `max_workgroups`, index, and `gpu_rt_device_type`.
- `gpu_rt_context_has_feature(mrb, ctx, feat)` — `GPU_RT_FEATURE_STORAGE_8BIT`,
  `GPU_RT_FEATURE_TIMESTAMP_QUERY`, `GPU_RT_FEATURE_SUBGROUPS`, or
  `GPU_RT_FEATURE_MEMORY_BUDGET`.
- `gpu_rt_context_limits(mrb, ctx, &limits)` — `max_storage_buffers`,
  `max_uniform_buffers`, `max_push_constant_size`, `max_uniform_buffer_size`.
- Largest single storage buffer: `GPU.info[:max_storage_buffer_size]` (from
  `maxStorageBufferRange`; Vulkan guarantees 128 MiB). `gpu_rt_buffer_create`
  rejects oversized storage buffers immediately with `ArgumentError` (counting
  memory rounded up to whole 32-bit words).

### 4.3 Pipelines (cached automatically)

```c
#include "shader/scale_spv.h"   /* const uint32_t gpu_scale_scale_spv[] */

typedef struct scale_push_constants {
  uint32_t n;
  float    scale;
} scale_push_constants;

static gpu_rt_pipeline *ensure_scale_pipeline(mrb_state *mrb, gpu_rt_context *ctx) {
  if (!g_scale_pipe) {
    gpu_rt_layout layout = {
      .storage_buffers    = 2,
      .push_constant_size = (uint32_t)sizeof(scale_push_constants),
      /* .uniform_buffers = 0 (default) */
    };
    g_scale_pipe = gpu_rt_pipeline_create(
        mrb, ctx, gpu_scale_scale_spv, sizeof(gpu_scale_scale_spv),
        &layout, "scale", NULL);
  }
  return g_scale_pipe;
}
```

- Passing `error_out = NULL` raises `GPU::CompileError` (or a more specific
  `GPU::Error` subclass for OOM/device/feature failures). Pass a
  `gpu_rt_error *` instead if you want to inspect `operation`, `reason`,
  `vk_result`, and `kind` without raising.
- Pipelines are cached by `(layout, SPIR-V bytes)`. Calling
  `gpu_rt_pipeline_create` again with identical SPIR-V and layout returns a new
  handle sharing the compiled device pipeline; release each handle once with
  `gpu_rt_pipeline_release`.

### 4.4 Buffers, mapping, and GC safety

Prefer describing buffers with `dtype`, `ndim`, and `shape` (leaving `size = 0`):

```c
gpu_rt_buffer_desc desc = {
  .usage = GPU_RT_BUFFER_STORAGE,
  .dtype = GPU_RT_DTYPE_FLOAT32,
  .ndim  = 1,
  .shape = { n },
};
gpu_rt_buffer *out = gpu_rt_buffer_create(mrb, ctx, &desc);
/* Wrap immediately: from here the GC owns `out` even if a later call raises. */
mrb_value result = gpu_rt_buffer_wrap(mrb, buffer_class(mrb), out);
```

Four rules keep buffer handling bug-free:

1. **Wrap or release before anything that can raise.** If you create a buffer
   and never wrap it, call `gpu_rt_buffer_release(mrb, buf)`.
2. **Expect GC during `gpu_rt_buffer_create`.** When device memory grows by
   `GPU.memory[:gc_threshold]`, when allocation fails, or on every call under
   `GPU_CORE_GC_STRESS=1`, the runtime triggers a full GC (and may flush the
   pending batch). Every Ruby object whose `gpu_rt_buffer *` you still use must
   stay reachable (`self` and method arguments on the VM stack are safe; protect
   detached objects with `mrb_gc_protect` or avoid dropping them before the last
   use of the buffer). On mruby after 4.0, mruby's own GC can run there as well,
   because the runtime reports each buffer to it. Do not call
   `mrb_gc_adjust_memory_usage()` for your GPU buffers: they would count twice.
3. **Never assume zeroed contents.** A new buffer may come from the buffer pool
   carrying bytes from its previous owner. Always write before reading.
4. **Map cleanly.** Validate Ruby inputs *before* calling `gpu_rt_buffer_map`
   (or copy out into a temporary C buffer and call `gpu_rt_buffer_unmap` right
   away), because raising between map and unmap leaves the buffer mapped until
   finalization and skews `GPU.profile` transfer timing. Never map the same
   buffer twice, unmap before dispatching, and never dereference the pointer of
   a zero-byte buffer. When pushing many elements into a Ruby `Array`, wrap the
   loop body with `mrb_gc_arena_save` / `mrb_gc_arena_restore`.

If your gem depends on `mruby-gpu-narray`, you do not need your own buffer
class: read incoming arrays with `gpu_rt_buffer_get(mrb, obj)` (raises
`TypeError` for non-buffers) or `gpu_rt_buffer_check(mrb, obj)` (returns `NULL`),
inspect dtype/shape with `gpu_rt_buffer_dtype`, `gpu_rt_buffer_ndim`,
`gpu_rt_buffer_shape`, and `gpu_rt_buffer_count`, and wrap outputs with
`gpu_rt_buffer_wrap(mrb, mrb_obj_class(mrb, self), out)`.

### 4.5 Dispatching and synchronizing

```c
scale_push_constants pc = { .n = n, .scale = (float)factor };
gpu_rt_buffer *bufs[2] = { in, out };   /* set 0, bindings 0 and 1 */
gpu_rt_dispatch_desc d = {
  .pipeline           = pipe,
  .buffers            = bufs,
  .buffer_count       = 2,
  .push_constants     = &pc,
  .push_constant_size = (uint32_t)sizeof(pc),
  .groups             = { (n + 255u) / 256u },
  .label              = "scale",
};
gpu_rt_dispatch(mrb, &d);               /* recorded into the shared deferred batch */
```

- `groups[1]` or `groups[2]` set to `0` means `1`. `groups[0] == 0` records a
  no-op dispatch.
- `label` appears in error messages and `GPU.profile`. Call `gpu_rt_dispatch`
  from the C function implementing the Ruby method so `GPU.profile` records the
  caller's Ruby `file:line`.
- Nothing executes until needed: `gpu_rt_buffer_map` and `gpu_rt_buffer_sync`
  wait only for the batch touching that buffer, `gpu_rt_sync` waits for all
  pending dispatches, and `GPU.sync_mode = :eager` executes immediately.
- `gpu_rt_pending(mrb, ctx)` returns the number of queued dispatches.

### 4.6 Error handling

`mruby-gpu-runtime` defines the shared exception hierarchy:

```
StandardError
├── GPU::Error
│   ├── GPU::DeviceError       # no device, init failure, device lost
│   ├── GPU::OutOfMemoryError  # host/device memory or pool exhausted
│   ├── GPU::UnsupportedError  # missing extension, feature, or format
│   └── GPU::CompileError      # shader/pipeline compilation failed
└── ArgumentError
    └── GPU::ShapeError        # incompatible sizes or shapes
```

Raise matching classes from your C code with `gpu_rt_error_class(mrb, kind)`:

```c
mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
           "shape mismatch: %d vs %d", (int)n, (int)m);
```

Keep API usage mistakes (wrong Ruby type, bad argument) as `TypeError` or
`ArgumentError`, not `GPU::Error`.

### 4.7 Layering Ruby in `mrblib/`

Keep argument ergonomics and convenience wrappers in `mrblib/`. In
`examples/minimal_gem/mrblib/gpu_scale.rb`:

```ruby
module GPU
  module Scale
    def self.scale(values, factor)
      Buffer.from_array(values).scale(factor).to_a
    end
  end
end
```

---

## 5. Calling shaders without C (`mruby-gpu-kernel`)

When you do not need a custom C binding or a zero-compiler gem, depend on
`mruby-gpu-kernel` (which builds on `mruby-gpu-narray` and `mruby-gpu-runtime`)
and write GPU code in pure Ruby:

```ruby
spec.add_dependency 'mruby-gpu-narray', github: 'yujiteshima/mruby-gpu-narray', branch: 'main'
spec.add_dependency 'mruby-gpu-kernel', github: 'yujiteshima/mruby-gpu-kernel', branch: 'main'
spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'
```

### 5.1 Traced blocks: `GPU.fuse`, `GPU.kernel`, `map`, and `sum`

`mruby-gpu-kernel` traces a Ruby block once with proxy objects, generates GLSL,
compiles it to SPIR-V (or looks it up in an ahead-of-time kernel table), and
dispatches it on the shared batch:

```ruby
# Element-wise scale without writing C or GLSL:
scale_by = GPU.fuse { |x, s| x * s }
out = scale_by.call(a, 2.5)            # whole arrays and scalars, broadcast shapes

# Reusable kernel and reductions:
k = GPU.kernel { |x, y| where(x > y, x - y, 0) }
d = k.call(a, b)
total = a.sum { |x| x * x }            # single-dispatch float32 reduction

# Inspect generated GLSL without compiling:
puts GPU.kernel_source { |x| x * 2 + sin(x) }
```

Highlights:

- Control flow uses `where(cond, a, b)` (with `&`, `|`, `!` and parenthesized
  comparisons) and fixed-count `iterate(init, count) { |acc, i| ... }`.
- Position helpers `index`, `index(d)`, `row`, and `col` are available inside
  the block.
- Precompiling with `mruby-gpu-kernel`'s AOT table lets programs run without
  `glslangValidator` at runtime (set `GPU_KERNEL_AOT=strict` to forbid runtime
  compilation).
- Limitation: traced blocks produce one output and cannot index arbitrary
  neighbors or use shared memory.

### 5.2 Hand-written GLSL from Ruby: `GPU::RawKernel`

> **Warning — trusted code only.** `GPU::RawKernel` passes your GLSL string
> straight to `glslangValidator` and hands the compiled SPIR-V to the GPU
> driver, which executes arbitrary shader code with direct access to the bound
> storage buffers. Untrusted GLSL can hang or reset the GPU, read or overwrite
> unintended GPU memory through out-of-bounds indexing, or hit bugs in shader
> compilers. **Never pass untrusted or user-supplied GLSL to `GPU::RawKernel`
> or `GPU.raw_kernel`.**

For algorithms traced blocks cannot express — neighbor stencils, shared-memory
tiles, in-place updates, or multiple output buffers — `mruby-gpu-kernel` provides
`GPU::RawKernel` (added in `mruby-gpu-kernel#31`):

```ruby
scale_raw = GPU::RawKernel.new(<<~GLSL, buffers: 2, push_constants: 8)
  #version 450
  layout(local_size_x = 256) in;
  layout(set = 0, binding = 0) readonly buffer InBuf  { float src[]; };
  layout(set = 0, binding = 1) writeonly buffer OutBuf { float dst[]; };
  layout(push_constant) uniform PC { uint n; float scale; } pc;
  void main() {
      uint idx = gl_GlobalInvocationID.x;
      if (idx < pc.n) { dst[idx] = src[idx] * pc.scale; }
  }
GLSL

dst = GPU::SFloat.new(a.size)
scale_raw.call(a, dst, groups: (a.size + 255) / 256, push: [a.size, 2.5].pack("Ve"))
```

Key contract details:

- Entry point is `"main"`. Declare `local_size_x/y/z` in GLSL.
- `buffers:` (required) binds storage buffers at `set = 0, binding = 0 .. buffers - 1`.
  Any `GPU::NArray` (including `GPU::SComplex`) is accepted; in-place and shared
  bindings are allowed.
- `push_constants:` (default `0`, multiple of `4`) sets the exact push-constant
  byte size. Pass packed bytes via `push:` (for example `[n, scale].pack("Ve")`),
  or omit `push:` when `push_constants:` is `0`.
- `groups:` (required) is an `Integer` (`gx`) or `[gx, gy, gz]`; a `0` in any
  dimension validates arguments and returns `nil` without dispatching.
- `#call` returns `nil` and records the dispatch (labeled `"raw"`) into the
  shared deferred batch.
- Pipelines are cached in `mruby-gpu-runtime` by `(layout, SPIR-V)`; the handle
  is released when the `GPU::RawKernel` object is garbage-collected.
- If the exact GLSL string is in the AOT table, it is loaded without invoking
  `glslangValidator`; otherwise `glslangValidator` compiles it at runtime
  (unless `GPU_KERNEL_AOT=strict`, which raises `GPU::CompileError`).

---

## 6. Tests with fixtures

Follow the same conventions as `mruby-gpu-runtime`, `mruby-gpu-narray`, and
`mruby-gpu-image`:

### 6.1 Output format for CI

The CI template inspects stdout, not only the exit status:

- Print `PASS <label>` / `FAIL <label>: <detail>` for each assertion.
- Print a summary line starting with `<number> tests, ` (for example
  `29 tests, 29 passed, 0 failed`) so GitHub Actions shows counts in the job
  summary.
- Print the exact line `ALL TESTS PASSED` if and only if `$fail == 0`.
- If a test intentionally skips something, print a line starting with `SKIP`
  (and configure `FAIL_ON_SKIP: 'false'` in CI only when intentional).

### 6.2 Golden reference fixtures

Commit expected outputs under `test/fixtures/` so CI needs no Python, NumPy,
or SciPy:

```
test/
  fixtures/
    scale_ref.txt        # generated offline and committed
  scale_test.rb          # compares GPU output against scale_ref.txt
```

For larger libraries, keep a generator script under `tools/` (as
`mruby-gpu-narray` does with `tools/fft_reference.py` and `tools/npy_fixtures.py`,
and `mruby-gpu-image` does with `tools/ndimage_fixtures.py`), record the library
version in the fixture header comment, and provide a `--check` mode for
round-tripping generated files back into the reference tool.

### 6.3 Floating-point tolerances

GPUs and drivers differ slightly in float32 rounding and fused multiply-add:

- Use a combined absolute + relative tolerance, such as:

  ```ruby
  tol = eps * (1.0 + expected[i].abs)
  (expected[i] - actual[i]).abs <= tol
  ```

  In `scale_test.rb`, `eps = 1e-5` covers float32 rounding for scaling while
  still catching real bugs. For multi-step reductions or filters, derive
  per-case tolerances from the reference generator.
- Check `NaN`, `+Inf`, `-Inf`, and `-0.0` explicitly when relevant.
- Remember that some GPUs flush subnormal (denormal) float32 values to zero.

### 6.4 What to test

- **Fixture cases** including zero, negative, fractional, and empty inputs.
- **Workgroup boundaries**: `0`, `1`, `local_size_x - 1`, `local_size_x`,
  `local_size_x + 1`, and a non-multiple above `2 * local_size_x` (for
  `local_size_x = 256`: `0, 1, 255, 256, 257, 513`).
- **Immutability and chaining**: confirm outputs do not overwrite inputs.
- **Deferred batch and eager mode**: verify `GPU.pending >= 1` after a deferred
  dispatch, `GPU.pending == 0` after reading, and restore `GPU.sync_mode` in an
  `ensure` block.
- **Profiler label**: run one operation inside `GPU.profile { ... }` and check
  that `prof.dispatches.map { |d| d[:label] }` includes your dispatch label.
- **Error paths**: `TypeError` / `ArgumentError` / `GPU::ShapeError` (and
  `GPU::CompileError` if your gem compiles shaders at runtime). Also check
  `mrb_undef_class_method` if direct `.new` is disallowed.
- **Repeated allocations**: allocate many temporary buffers in a loop while
  keeping one input buffer alive.

### 6.5 Running with `GPU_CORE_GC_STRESS=1`

Always run your test suite twice:

```sh
./build/host/bin/mruby test/scale_test.rb
GPU_CORE_GC_STRESS=1 ./build/host/bin/mruby test/scale_test.rb
```

With `GPU_CORE_GC_STRESS=1`, the runtime collects before every buffer creation,
returns freed stress-GC buffers directly to the device (bypassing the pool), and
keeps freed host buffer records filled with a sentinel pattern until shutdown.
Any C or Spinel binding that holds a stale `gpu_rt_buffer *` / `gpu_core_buffer *`
fails immediately instead of silently reading a recycled buffer.

If a test asserts exact `GPU.memory[:gc_runs]` or pool hit counts, guard that
assertion when `GPU_CORE_GC_STRESS` is active (see `test/runtime_test.rb` and
[`docs/ci-template.md`](ci-template.md#gc_stress)).

### 6.6 Avoid `/tmp` assumptions (Android and embedded targets)

Do not hard-code `/tmp/...` in test scripts or fixtures. Android apps and some
embedded environments cannot write to `/tmp` or do not have it at all.

- Resolve fixture paths relative to the script:
  `File.join(File.dirname(__FILE__), "fixtures", "scale_ref.txt")`.
- If a test must write temporary files (like `mruby-gpu-narray`'s `.npy` tests),
  write them inside the test directory (or an explicit CLI/env directory) and
  delete them in an `ensure` block.

### 6.7 Dual-form twin tests (`test/spinel/`)

If your gem provides a Spinel binding (`spin.toml`), put shared programs and
`.expected` files in `test/spinel/test/` and list them in `TWIN_TESTS` so CI
verifies that mruby and Spinel print identical bytes.

---

## 7. CI on Mesa lavapipe

GitHub-hosted runners have no GPU, so CI runs Vulkan on Mesa **lavapipe** (CPU).
Copy [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) into your gem
repository and edit only the `Inputs` section — see
[`docs/ci-template.md`](ci-template.md) for full details.

Typical inputs for a standalone gem with committed SPIR-V headers (matching
`examples/minimal_gem/`):

```yaml
env:
  GEM_NAME: mruby-gpu-scale
  TEST_FILE: test/scale_test.rb
  FAIL_ON_SKIP: 'true'
  TEST_GEMS: ''
  MRUBY_MASTER: 'false'      # 'true' also runs your suite on mruby's master branch
  MRUBY_MASTER_CHECK: ''
  SPIRV_FILES: src/shader/*_spv.h
  SPIRV_TARGET_ENV: vulkan1.1
  SHADER_BUILD: make -C shader
  GLSLANG_VERSION: '16.6.0'
  GLSLANG_SHA256: 2c34071f56ecf39d16233294d3739cf43f981fd39080f2fd9dccb782101191ce
  CORE_SOURCES: ''           # set to 'src/core/*.c' once you split out a Spinel core
  CORE_LIBRARIES: ''
  SPIN_TEST_DIR: ''          # set to 'test/spinel' once you add a Spinel binding
  SPINEL_COMMIT: 77102de819c48bc24cfb2b5620b24b61f9fd3a3a
  TWIN_TESTS: ''
  GC_STRESS: 'true'
  DOWNSTREAM: ''
```

What the workflow verifies automatically:

1. **`Check the SPIR-V`** — deletes `SPIRV_FILES`, regenerates them with pinned
   glslang `16.6.0`, fails on any git diff/untracked/deleted file, and runs
   `spirv-val --target-env vulkan1.1` on every embedded module.
2. **`Build the core alone`** (when `CORE_SOURCES` is set) — compiles each core
   file with both `gcc` and `clang` using `-Wall -Werror` and no mruby headers.
3. **`spin test`** (when `SPIN_TEST_DIR` is set) — runs Spinel tests on
   `ubuntu-24.04` and `ubuntu-24.04-arm`, including a `GPU_CORE_GC_STRESS=1` pass.
4. **`test` matrix** — builds mruby `3.4.0` and `4.0.0` on both `ubuntu-24.04`
   (x86-64) and `ubuntu-24.04-arm`, sets `VK_ICD_FILENAMES` to the lavapipe ICD
   (`lvp_icd.x86_64.json` or `lvp_icd.json`), verifies mruby did *not* clone a
   duplicate copy of `GEM_NAME`, runs `TEST_FILE`, and runs it again with
   `GPU_CORE_GC_STRESS=1`. With `MRUBY_MASTER: 'true'`, one more job does the
   same on mruby's `master`.

For a minimal standalone example workflow without the downstream/Spinel jobs,
see [`.github/workflows/minimal-gem.yml`](../.github/workflows/minimal-gem.yml).

Note: in the CI template, `mruby-gpu-runtime` is fetched automatically via your
`mrbgem.rake`'s `add_dependency` line, so every green CI run also proves that
dependency line works for downstream users.

---

## 8. Checking on real devices

lavapipe proves correctness, not speed, real memory limits, shader-compiler
behavior, or hardware quirks. Run your tests and record results on real devices
before cutting a release:

- **Raspberry Pi 5** (VideoCore VII / Mesa V3DV)
- **Apple M6** (MoltenVK)
- **Jetson AGX Orin** (record `GPU.info` and `vulkaninfo --summary` on the
  device itself)

Known `max_storage_buffer_size` (`maxStorageBufferRange`) measurements across
tested devices (from [`README.md`](../README.md#the-largest-storage-buffer)):

| Device | Driver | `max_storage_buffer_size` |
|---|---|---|
| Raspberry Pi 5: V3D 7.1.10.2 | V3DV (Mesa 25.2.8) | 1073741824 (1 GiB) |
| Apple M6 | MoltenVK 1.4.2 | 4294967295 (4 GiB − 1 byte) |
| Apple M6, Android Emulator 37.3.10 (`-gpu host`) | KosmicKrisp (Mesa 26.3.0-devel) | 4294967295 |
| CI `ubuntu-24.04` / `ubuntu-24.04-arm` runners | lavapipe (Mesa 25.2.8) | 134217728 (128 MiB) |

Vulkan guarantees at least **4 storage buffers**, **12 uniform buffers**,
**128 bytes of push constants**, **16 KiB per uniform buffer**, and **128 MiB
per storage buffer**.

### Device verification checklist

1. **Record device info and limits:**
   - `GPU.info` (device name, `api_version`, `max_workgroups`,
     `max_storage_buffer_size`, `device_type`, `features`)
   - `GPU.memory[:heap_bytes]`
   - `gpu_rt_context_limits` (if your layout exceeds the guaranteed minimums)
   - `vulkaninfo --summary`, OS version, board/hardware, and mruby version
2. **Run the full suite** normally and with `GPU_CORE_GC_STRESS=1`.
3. **Compare drivers on the same machine** when available, for example
   `MRUBY_GPU_DEVICE=llvmpipe mruby test/scale_test.rb` on Raspberry Pi 5.
4. **Profile and benchmark** with `GPU.profile` and `GPU.benchmark` — run with
   both `timestamps: true` and `timestamps: false`.
   - Note on **KosmicKrisp** (Mesa 26.3.0-devel in Android Emulator `-gpu host`):
     timestamp queries can report constant or zero ticks
     ([mesa#16668](https://gitlab.freedesktop.org/mesa/mesa/-/issues/16668)).
     Use `timestamps: false` there if GPU times look unusable.
   - Note on **Raspberry Pi 5 (V3DV)**: inspect compiled shader stats with
     `MESA_SHADER_CACHE_DISABLE=true V3D_DEBUG=shaderdb`.
5. **Document what you verified** in your README and pull request description
   (naming each device, driver, OS, and mruby version).

---

## 9. Publishing and registering in `mruby/mgem-list`

### Pre-publish checklist

- License file (for example `LICENSE` with MIT) matching `spec.license`.
- `README.md` with requirements (`libvulkan-dev` / Homebrew Vulkan, no runtime
  glslang if shaders are embedded), `build_config.rb` snippet, API examples,
  test command, and which devices were verified.
- Clean repository on the `main` branch with CI passing on both mruby 3.4.0 and
  4.0.0 across x86-64 and arm64.
- `mrbgem.rake` `add_dependency` lines verified with a `build_config.rb` that
  omits `mruby-gpu-runtime` (and other GPU gems) so mruby resolves them from
  GitHub.
- Tag a version (for example `v0.1.0`) matching `spec.version`.
- Naming guidelines from [`mruby/mgem-list`](https://github.com/mruby/mgem-list):
  - Prefix with `mruby-` (e.g. `mruby-gpu-scale`).
  - Use lowercase words separated by dashes (`-`), not underscores or CamelCase.

### `mgem-list` YAML format

Create `<gem-name>.gem` at the root of a pull request to `mruby/mgem-list`.
Compare with the existing entries `mruby-gpu-narray.gem` and
`mruby-gpu-kernel.gem`:

```yaml
# mruby-gpu-narray.gem
name: mruby-gpu-narray
description: Numo-like N-dimensional array computed on the GPU via Vulkan Compute
author: Yuji Teshima
website: https://github.com/yujiteshima/mruby-gpu-narray
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-narray.git
branch: main
license: MIT
```

```yaml
# mruby-gpu-kernel.gem
name: mruby-gpu-kernel
description: Trace a Ruby block into a Vulkan compute shader for mruby-gpu-narray
author: Yuji Teshima
website: https://github.com/yujiteshima/mruby-gpu-kernel
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-kernel.git
branch: main
dependencies:
  - mruby-gpu-narray
license: MIT
```

For a gem like `mruby-gpu-scale`:

```yaml
name: mruby-gpu-scale
description: Scales a float32 buffer on Vulkan via mruby-gpu-runtime
author: Your Name
website: https://github.com/you/mruby-gpu-scale
protocol: git
repository: https://github.com/you/mruby-gpu-scale.git
branch: main
license: MIT
```

Set `branch: main` because `mgem-list` defaults to `master`. Only add a gem name
under `dependencies:` once that dependency already has its own `.gem` entry in
`mruby/mgem-list` (for example, `mruby-gpu-runtime` is not registered there
yet, so `mruby-gpu-scale` keeps `github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'`
in `mrbgem.rake` until it is).

---

## 10. Sample gem walkthrough (`examples/minimal_gem/`)

Every file referenced in this guide exists as a runnable gem under
[`examples/minimal_gem/`](../examples/minimal_gem/):

- [`mrbgem.rake`](../examples/minimal_gem/mrbgem.rake) — single dependency on `mruby-gpu-runtime`
- [`shader/scale.comp`](../examples/minimal_gem/shader/scale.comp) and [`shader/Makefile`](../examples/minimal_gem/shader/Makefile) — GLSL compute shader and build helper
- [`src/shader/scale_spv.h`](../examples/minimal_gem/src/shader/scale_spv.h) — committed SPIR-V header built with glslang `16.6.0`
- [`src/gpu_scale.c`](../examples/minimal_gem/src/gpu_scale.c) — C binding using `gpu_rt_require`, `gpu_rt_context_get`, `gpu_rt_pipeline_create`, `gpu_rt_buffer_create`, `gpu_rt_buffer_wrap`, `gpu_rt_buffer_map`/`unmap`, `gpu_rt_dispatch`, and `gpu_rt_pipeline_release`
- [`mrblib/gpu_scale.rb`](../examples/minimal_gem/mrblib/gpu_scale.rb) — `GPU::Scale.scale(values, factor)` helper
- [`test/fixtures/scale_ref.txt`](../examples/minimal_gem/test/fixtures/scale_ref.txt) and [`test/scale_test.rb`](../examples/minimal_gem/test/scale_test.rb) — fixture, boundary, deferred/eager batch, profiler label, error, and GC stress tests
- [`.github/workflows/minimal-gem.yml`](../.github/workflows/minimal-gem.yml) — SPIR-V regeneration + `spirv-val` + lavapipe matrix CI

Build and run it locally:

```sh
# Optional: regenerate SPIR-V (requires glslang 16.6.0)
make -C examples/minimal_gem/shader

# Add to build_config.rb:
#   conf.gem '/path/to/mruby-gpu-runtime'
#   conf.gem '/path/to/mruby-gpu-runtime/examples/minimal_gem'
# (On macOS with Homebrew Vulkan, also add /opt/homebrew/include and /opt/homebrew/lib.)
cd /path/to/mruby
MRUBY_CONFIG=build_config.rb rake
./build/host/bin/mruby /path/to/mruby-gpu-runtime/examples/minimal_gem/test/scale_test.rb
GPU_CORE_GC_STRESS=1 ./build/host/bin/mruby /path/to/mruby-gpu-runtime/examples/minimal_gem/test/scale_test.rb
```
