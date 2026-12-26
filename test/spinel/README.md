# test/spinel: the binding for Spinel

Programs that run the binding for Spinel (`gpu_runtime.rb` at the root of the
repository) over the core, with `spin test`. Each `test/*.rb` is one program.
Its output must equal its `test/*.rb.expected`, byte for byte.

| Program | What it runs |
|---|---|
| `gpu_test.rb` | The `GPU` module through what both forms have: error classes, the batch, the memory settings and their errors, `GPU.info`, `GPU.devices`, `GPU.device=` |
| `errors_test.rb` | Every kind of the core's last-error record, raised as each binding raises the core's failures: class, ancestors, message |
| `buffers_test.rb` | Buffers through `GPU::Native`: shape, dtype, tag, bytes in and out, the errors of the core, the pool |
| `collect_test.rb` | The collect hook: 4,000 buffers that nothing holds, with a collection every 16, and `GPU.memory_limit` |
| `dangling_test.rb` | A handle used after its buffer was freed: with the stress switch it must not read the buffer created next |
| `restart_test.rb` | Buffers that outlive their device: after the core has shut down and started again, it refuses to use them, and releasing them leaves nothing on the new device |
| `storage_limit_test.rb` | The largest storage buffer: with the limit lowered, a storage buffer one word larger is refused when it is created, and `GPU.info` reports the limit |
| `profile_test.rb` | The profiler through what both forms have: `GPU.profile`, `GPU::Profile`, `GPU.benchmark`, `GPU.measure_bandwidth`, `GPU.counters` |
| `profile_transfers_test.rb` | The profiler with the transfers of a buffer, and the trace it writes to a file |

This directory is a spin application, because `spin test` runs the programs
in `test/` of the directory it runs in. Its `spin.toml` names the repository
root as the package `gpu_runtime`, so the programs run the core and the
binding of this checkout. `gpu_runtime_test.rb` is what the programs share:
`TestBuffer`, a buffer object as a gem's binding makes one, and
`GPURuntimeTest`, what `test/capi` defines in C for mruby (see "Both forms").

## Running them

Build Spinel at the commit that CI uses (`SPINEL_COMMIT` in
`.github/workflows/ci.yml`). Building it needs a Ruby with Prism (3.4 or later):

```sh
git clone https://github.com/matz/spinel.git
cd spinel && git checkout <SPINEL_COMMIT> && make deps && make && make install PREFIX=$HOME/spinel
```

Then, from this directory:

```sh
export PATH=$HOME/spinel/bin:$PATH
export XDG_CACHE_HOME=$PWD/.cache    # spin's caches, kept apart from other checkouts
spin test
```

On macOS with Homebrew's Vulkan loader, add
`CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib`. On Linux, the
Vulkan loader's development files (`libvulkan-dev`).

A program that changes what it prints needs its `.expected` written again.
`spin test --regen` cannot do it, because it runs the programs under CRuby,
which has no binding. Run the built program instead, and read the difference
before you commit it:

```sh
spin test gpu_test.rb; ./build/test/gpu_test > test/gpu_test.rb.expected 2>&1
```

## With the stress switch

CI runs the programs once more with `GPU_CORE_GC_STRESS=1`. The core then
also collects before every creation of a buffer, so a binding that leaves an
array in use unreachable fails at once (README.md, "Memory and the GC"):

```sh
GPU_CORE_GC_STRESS=1 spin test    # 8/8 passed, 1 skipped
```

The programs print the same with it, except `collect_test.rb`, which counts
the collections of the core's policy. It asks the core whether the switch is
on (`GPU_CORE_MEMORY_GC_STRESS`), and if so skips itself with exit status 77,
which `spin test` reports as a skip. Without the switch no program may skip,
and with it a program may skip only with a reason that names
`GPU_CORE_GC_STRESS`: CI fails otherwise.

`dangling_test.rb` checks what the switch does besides collecting. The
collection before a creation frees a buffer whose object nothing holds, and
the core then gives its device buffer back to the device, not to the pool,
and keeps its record, overwritten with a fixed pattern. So a handle used
after the buffer was freed reads neither the record nor the memory of the
buffer being created. Before the core did this, all three of its lines were
false with the switch.

## Both forms

`gpu_test.rb`, `errors_test.rb`, `storage_limit_test.rb` and `profile_test.rb`
use only what both forms have, so mruby runs them too. Use an mruby built with
this gem and `test/capi` only, as CI builds it: with mruby-gpu-camera, kind 13
of `errors_test.rb` is `GPU::Camera::Error`.

```sh
for t in gpu_test errors_test storage_limit_test profile_test; do
  <mruby build>/bin/mruby test/spinel/test/$t.rb | diff test/spinel/test/$t.rb.expected -
done
```

CI does this in this gem's own suite (`TWIN_TESTS`), with mruby 3.4.0, 4.0.0
and `master`, and fails if mruby ends a program with a status other than 0.
`errors_test.rb` and `storage_limit_test.rb` call `GPURuntimeTest`, which
each form defines with the same names and results: `test/capi/src/core_test.c`
in C for mruby, where it raises with `gpu_mrb_raise_last`, and
`gpu_runtime_test.rb` in Ruby for Spinel, where it raises with
`GPU.raise_last`. The other programs use `GPU::Native`, the core's
functions, which only the Spinel form has.

## Without spin, on a machine without Spinel

`spin pack` writes a directory that builds a program from C alone, with a C
compiler and `make`. Run the `spin` of Spinel's build tree, `bin/spin` in the
clone: the tree that `make install` writes has no C sources of Spinel's
runtime, and `spin pack` stops there with "no runtime sources". It packs
`bin/*.rb`, not tests, so copy the program first:

```sh
mkdir -p bin && cp test/collect_test.rb bin/
<the clone of spinel>/bin/spin pack collect_test
cd build/pack/collect_test && make && ./collect_test
```

This is how the programs run on the Raspberry Pi 5, whose Ruby cannot build
Spinel. Git ignores `bin/`, `build/` and `.cache/` here.

## Rules for the programs

- Print nothing that depends on the machine: device names, heap sizes, and
  memory that the device rounds up. `collect_test.rb` counts in buffers for
  that reason.
- Print no Float: `Float#to_s` differs between Spinel and mruby.
- `GPU::Native` is spelled out. Spinel does not follow a constant that names a
  module (`N = GPU::Native`) to its functions or its constants.
- A program prints the same with `GPU_CORE_GC_STRESS=1`, or skips itself then,
  as `collect_test.rb` does. Counts of the core's collections and of the pool's
  hits change with it.
