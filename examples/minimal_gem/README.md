# mruby-gpu-scale (minimal sample gem)

This is the minimal sample GPU gem built by following
[`docs/writing-gpu-gems.md`](../../docs/writing-gpu-gems.md)
([日本語](../../docs/writing-gpu-gems.ja.md)).

It implements a single compute shader (`dst[i] = src[i] * scale`, with a `float`
push constant) using only the public C API of
[`mruby-gpu-runtime`](../../include/gpu_runtime.h) and an embedded SPIR-V header
committed under `src/shader/`.

## Layout

```
examples/minimal_gem/
  mrbgem.rake              # depends only on mruby-gpu-runtime
  mrblib/gpu_scale.rb      # GPU::Scale.scale(values, factor) helper
  shader/
    Makefile               # compiles *.comp -> src/shader/*_spv.h (glslang 16.6.0)
    scale.comp             # GLSL compute shader
  src/
    gpu_scale.c            # C binding over include/gpu_runtime.h
    shader/scale_spv.h     # committed SPIR-V header (no glslang needed to build)
  test/
    fixtures/scale_ref.txt # golden reference cases
    scale_test.rb          # fixture, boundary, batch, profile, error, and GC tests
```

## Build and test

Add both `mruby-gpu-runtime` and this gem to your `build_config.rb`:

```ruby
MRuby::Build.new do |conf|
  conf.toolchain :gcc          # use :clang on macOS
  conf.gembox 'default'
  conf.gem '/path/to/mruby-gpu-runtime'
  conf.gem '/path/to/mruby-gpu-runtime/examples/minimal_gem'
  # On macOS with Homebrew Vulkan:
  # conf.cc.include_paths     << '/opt/homebrew/include'
  # conf.linker.library_paths << '/opt/homebrew/lib'
end
```

```sh
cd /path/to/mruby
MRUBY_CONFIG=build_config.rb rake
./build/host/bin/mruby /path/to/mruby-gpu-runtime/examples/minimal_gem/test/scale_test.rb
GPU_CORE_GC_STRESS=1 ./build/host/bin/mruby /path/to/mruby-gpu-runtime/examples/minimal_gem/test/scale_test.rb
```

## Regenerating the shader

Only needed after editing `shader/scale.comp`. Requires glslang `16.6.0`
(`glslangValidator --version` prints `Glslang Version: 11:16.6.0`):

```sh
make -C examples/minimal_gem/shader
```

Commit `shader/scale.comp` and `src/shader/scale_spv.h` together.
`.github/workflows/minimal-gem.yml` regenerates the header, validates it with
`spirv-val --target-env vulkan1.1`, and runs `test/scale_test.rb` on Mesa
lavapipe (x86-64 and arm64, mruby 3.4.0 and 4.0.0), both normally and with
`GPU_CORE_GC_STRESS=1`.
