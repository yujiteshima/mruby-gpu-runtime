# The Spinel form of mruby-gpu: one source, two forms

This is the design for [#28](https://github.com/yujiteshima/mruby-gpu-runtime/issues/28) (MRBGPU-85), written on 2026-12-13. The implementation issues follow it. It covers the five gems: mruby-gpu-runtime, -narray, -kernel, -image and -camera.

**The goal.** mruby-gpu has two forms, made from one source:

- **the mruby form**: the gems as they are today, run as scripts on the mruby VM;
- **the Spinel form**: the same Ruby program compiled by [Spinel](https://github.com/matz/spinel) into one native binary with no VM.

Both forms stay, and they must give the same results. The target is Example 1 in both forms by 2027-03-23, with a test that runs it in both forms on recorded frames and compares the results bit for bit (the *twin test*).

**Why.** Not speed: of a 31.9 ms frame of Example 1 on the Raspberry Pi 5, Ruby code is 0.02 ms. The reason is the form of the program. A user writes a prototype in mruby, and ships the same code as a native binary, which is the form a rewrite in C++ with Vulkan would have.

Things this document states as checked were run on 2026-12-13 on an Apple M6 with MoltenVK, with Spinel `4aba5e87` (2026.11.29+5712), mruby 4.0.0 and 3.4.0, and the gems at runtime `22a0055`, narray `f23a588`, kernel `fc93893`, image `6539cbe` and camera `96c0e49`. [Experiments](#15-experiments) has the details. Everything else is design and has not been built.

Notes marked "Since then" were added later. On 2026-12-26 CI moved to Spinel `77102de8`, which has three changes to spin that came out of this work ([Packages](#packages), [open question 6](#16-open-questions)).

## Contents

1. [The design in short](#1-the-design-in-short)
2. [Layers and layout](#2-layers-and-layout)
3. [Rules for a core](#3-rules-for-a-core)
4. [Errors](#4-errors)
5. [Ownership, the collectors and device memory](#5-ownership-the-collectors-and-device-memory)
6. [The cores, gem by gem](#6-the-cores-gem-by-gem)
7. [The binding for mruby](#7-the-binding-for-mruby)
8. [The binding for Spinel](#8-the-binding-for-spinel)
9. [The shared Ruby code](#9-the-shared-ruby-code)
10. [Ahead-of-time kernels](#10-ahead-of-time-kernels)
11. [The twin test](#11-the-twin-test)
12. [Example 1 in plain C](#12-example-1-in-plain-c)
13. [CI](#13-ci)
14. [Estimates, order and risks](#14-estimates-order-and-risks)
15. [Experiments](#15-experiments)
16. [Open questions](#16-open-questions)

## 1. The design in short

| Point | Decision |
|---|---|
| Split | Each gem has three parts: a **core** in plain C, a **binding** for each form, and the **shared Ruby** in `mrblib/`. |
| The core | Includes no mruby header and no Spinel header. Takes and returns plain types and handles. Returns errors as values, with the reason in one last-error record. |
| The binding for mruby | C, as today, but thin: classes, argument parsing, raising, `RData` and `dfree`, the GC hook. |
| The binding for Spinel | Ruby: `ffi_func` declarations over the core, and the classes around them. One file at the root of each gem's repository. |
| Packages | One spin package for each gem, in the gem's own repository, next to `mrbgem.rake`. A package carries copies of the core headers of the packages it depends on, because spin gave package C no path to them. Since then it does ([matz/spinel#18890](https://github.com/matz/spinel/pull/18890), merged 2026-12-25), and the copies stay so that a core builds with no other gem checked out. See [Packages](#packages) and [open question 1](#16-open-questions). |
| The `mruby.h` clash | It goes away: a core never includes `mruby.h`, and the binding for mruby is not part of the package. |
| Errors | The core records a kind and a message. Each form has one function that turns the record into an exception. The same kind is the same class in both forms. |
| Buffers | A handle is owned by one Ruby object. mruby frees it in `dfree`, Spinel in a finalizer. Both call the same release function. |
| Device memory | The policy of #24 and #25 moves into the core. The core calls a hook when it wants a collection: `mrb_full_gc` in mruby, `GC.start` in Spinel. |
| Shared Ruby | Compiles under Spinel as it is, with two changes in kernel: `iterate` uses `yield`, and float literals are printed by the core. |
| Ahead-of-time kernels | One generated C file with the SPIR-V table. Both forms link it over a weak default in the kernel core. |
| The twin test | In mruby-gpu-examples. One program, both forms, the same checkouts of the gems, the same recorded frames. Every output file is compared with `cmp`. |
| CI | Spinel is pinned to one commit and built with a Ruby that has Prism. The Raspberry Pi gets the C that `spin pack` writes. |

## 2. Layers and layout

```
                  the program (one source)
                           |
        +------------------+------------------+
        |                                     |
   mruby VM                             Spinel compiler
        |                                     |
  shared Ruby (mrblib/)  <- the same files -> shared Ruby (mrblib/)
        |                                     |
  binding for mruby (C)              binding for Spinel (Ruby, ffi_func)
        |                                     |
        +------------------+------------------+
                           |
                   core (plain C)
                           |
                        Vulkan
```

A gem's repository is an mrbgem and a spin package at once:

```
mruby-gpu-narray/
  mrbgem.rake            the mrbgem: compiles src/*.c and src/core/*.c
  spin.toml              the spin package: compiles src/core/*.c only
  gpu_narray.rb          the binding for Spinel (the package's entry; `require "gpu_narray"`)
  mrblib/                the shared Ruby, read by both forms
  src/core/              the core: plain C, and the core's headers
  src/*.c                the binding for mruby
  include/               headers for other gems' bindings for mruby (gpu_runtime.h today)
  test/                  the mruby tests, and test/spinel/ for `spin test`
```

This layout was built and run in both forms ([experiment 1](#15-experiments)). The two manifests are small:

```ruby
# mrbgem.rake: mruby compiles src/*.c by itself; the core is added.
spec.cc.include_paths << File.join(dir, 'src/core')
spec.objs += Dir.glob(File.join(dir, 'src/core/*.c')).map { |f|
  objfile(f.relative_path_from(dir).pathmap("#{build_dir}/%X"))
}
spec.export_include_paths << File.join(dir, 'src/core')
```

```toml
# spin.toml
[package]
name = "gpu_narray"
version = "0.2.0"
sources = ["src/core/*.c"]
exclude = ["src/*.c"]        # the binding for mruby: without this line spin warns about each file

[dependencies]
gpu_runtime = { git = "https://github.com/yujiteshima/mruby-gpu-runtime" }
```

The package names are `gpu_runtime`, `gpu_narray`, `gpu_kernel`, `gpu_image` and `gpu_camera`. A package's name is its `require` string, so it need not be the repository's name.

## 3. Rules for a core

1. **No mruby, no Spinel.** A core includes the C library, Vulkan (runtime only), V4L2 (camera only), and other cores' headers. Nothing else.
2. **No `mrb_state`.** There is one context for the process. The runtime's context is already one global (`g_ctx`).
3. **Plain types.** Arguments and results are integers, doubles, C strings, pointers to plain arrays, and opaque handles (`gpu_core_buffer *`, `gpu_core_pipeline *`, `gpu_kernel *`, `gpu_camera *`).
4. **Errors are values.** A function that can fail returns a handle (NULL means failure) or a status (0 means success). The reason is in the last-error record ([Errors](#4-errors)). A core never calls `longjmp` or `abort`.
5. **Callable through `ffi_func`.** A function that a binding calls takes scalars, strings, pointers, `const double *` and `const int64_t *` only. Those are what Spinel's FFI passes. A function with a descriptor struct (`gpu_core_dispatch`) is for other cores, and is not called from Ruby.
6. **No callbacks into Ruby, except the host hooks.** Where today's C calls a Ruby method (`mrb_funcall` of `variant` and `specialize` in kernel), the core function is split in two, and the binding makes the call between them.
7. **The core owns every message** that reports a device, a shape or a value. The text is then the same in both forms. A message about the Ruby class of an argument is the binding's ([open question 3](#16-open-questions)).
8. **Host floating-point code is compiled the same way in both forms.** A core source that computes floats on the host (FFT frequencies, twiddle tables, the colormap's limits) starts with a line that switches contraction off (`#pragma STDC FP_CONTRACT OFF` for clang, the `optimize` pragma for GCC). mruby compiles the core with its own flags (`-O3`), and spin compiles it with `cc -O2`, with no way to add a flag. Not checked with GCC; see [risks](#risks).
9. **One thread**, as today.
10. **Memory.** A core uses `malloc` and `free`. Running out of host memory is an error value: `GPU_CORE_NO_MEMORY` for a buffer or a pipeline handle, which the binding for mruby raises as `NoMemoryError`, as `mrb_malloc` did there before the core (mruby's own, which carries no message of the core's; the binding for Spinel raises one without a message: README.md, "The Spinel form"), and `GPU_CORE_OUT_OF_MEMORY` (`GPU::OutOfMemoryError`) elsewhere, as before.

Names: `gpu_core_` for the runtime, `gpu_na_` for narray, `gpu_kn_` for kernel, `gpu_img_` for image, `gpu_cam_` for camera.

## 4. Errors

The runtime's core holds one record: a kind, a message of up to 1 KiB, and the `VkResult` when there is one.

```c
typedef enum gpu_core_error_kind {
  GPU_CORE_OK = 0,
  GPU_CORE_ERROR,            /* GPU::Error */
  GPU_CORE_DEVICE,           /* GPU::DeviceError */
  GPU_CORE_OUT_OF_MEMORY,    /* GPU::OutOfMemoryError */
  GPU_CORE_UNSUPPORTED,      /* GPU::UnsupportedError */
  GPU_CORE_COMPILE,          /* GPU::CompileError */
  GPU_CORE_SHAPE,            /* GPU::ShapeError (an ArgumentError) */
  GPU_CORE_ARGUMENT,         /* ArgumentError */
  GPU_CORE_TYPE,             /* TypeError */
  GPU_CORE_RANGE,            /* RangeError */
  GPU_CORE_INDEX,            /* IndexError */
  GPU_CORE_RUNTIME,          /* RuntimeError */
  GPU_CORE_IO,               /* SystemCallError where the form has it, else RuntimeError */
  GPU_CORE_CAMERA,           /* GPU::Camera::Error */
  GPU_CORE_NO_MEMORY,        /* NoMemoryError: no host memory for a buffer or a pipeline handle */
  GPU_CORE_KIND_COUNT
} gpu_core_error_kind;

long        gpu_core_last_error_kind(void);
const char *gpu_core_last_error_message(void);
long        gpu_core_last_error_vk_result(void);
long        gpu_core_fail(long kind, const char *format, ...);   /* records, and returns -1 */
```

`gpu_core_fail` is what every core calls, the other gems' cores included. The record is valid from a failed call until the next failed call. A binding reads it only after a call has reported failure.

Each form has one function that raises from the record:

| | mruby | Spinel |
|---|---|---|
| Where | `gpu_mrb_raise_last(mrb)`, in the runtime's binding (`src/gpu_api.c`), declared in `include/gpu_runtime.h` for the other gems' bindings | `GPU.raise_last`, in `gpu_runtime.rb` |
| How it is used | `if (!buf) gpu_mrb_raise_last(mrb);` | `GPU.raise_last if handle == nil` |
| The table from kind to class | a `switch` | a chain of `raise X, message if kind == N` |

The two tables are the only places where a kind becomes a class. A test that both forms run walks every kind and prints the class and its ancestors.

In [experiment 1](#15-experiments) three error paths gave the same class and the same message in mruby 4.0.0, mruby 3.4.0 and Spinel: a shape error raised by one gem's core, a shape error raised by another gem's core on a buffer of the first, and an argument error.

Two details:

- **`rescue` works the same.** `GPU::ShapeError` is an `ArgumentError` in both forms, and `rescue ArgumentError` caught it in both.
- **Spinel refuses a call to a method that does not exist** when it compiles, so a program cannot test for a feature with `rescue NoMethodError`. The shared Ruby does not do that today.

## 5. Ownership, the collectors and device memory

### Who frees a buffer

A buffer handle has one owner at a time.

| Step | mruby | Spinel |
|---|---|---|
| A core function returns a new buffer | The binding wraps it at once: `gpu_mrb_wrap(mrb, klass, buf)` makes an `RData` | The binding wraps it at once: `NArray.wrap(handle)` stores the pointer in an instance variable |
| The object becomes unreachable | The GC calls `dfree`, which calls `gpu_core_buffer_release` | The collector runs the finalizer set with `ObjectSpace.define_finalizer`, which calls `gpu_core_buffer_release` |
| A recorded dispatch still uses the buffer | `gpu_core_buffer_release` parks it until the batch has run, as today | the same |

A buffer that a core makes for itself (the partial sums of `sum`) is released by the core on every path. Today such a buffer is wrapped in a Ruby object so that a raise cannot strand it. With error values that is not needed.

The same holds for the other handles: a kernel (`gpu_kn_release`) and a camera (`gpu_cam_close`).

**Shutdown.** In mruby the gems' final functions run in order, and the runtime's is last. Spinel has no such order between finalizers and the end of the program. So `gpu_core_shutdown` may be called once, from `at_exit`, and a release after it frees the host's record only and does not touch the device. It is the same when the core has started again by then, on a new device: the core knows which device a buffer or a pipeline is of, refuses one of an earlier device wherever it needs the device, and frees only the host's record when it is released. `test/core/restart_test.c` checks both in the core, and `test/spinel/test/restart_test.rb` in Spinel. The order at the end of a Spinel program is not checked.

### Device memory

Neither collector knows how much device memory a buffer holds. #24 and #25 solved this for mruby inside `gpu_buffer.c`: when the buffers have grown by a step, and when an allocation fails, the runtime calls `mrb_full_gc` and tries again. That code reads `mrb->gc.disabled` and calls mruby's API, so it cannot stay in a core as it is.

**The design: the policy stays in the core, and the collection is a hook.**

```c
typedef int (*gpu_core_collect_fn)(void);            /* 1: a collection ran; 0: none could run */
void gpu_core_set_collect(gpu_core_collect_fn fn);   /* NULL: the core never asks */
```

The core decides when (the step, the retry after a failure, the graveyard). The binding says how, and whether a collection ran. It returns 0 when none can run now (in mruby, under `GC.disable` or inside `ObjectSpace.each_object`), and the core then counts none:

```c
/* mruby */
static int collect(void) {
  if (!g_mrb || g_mrb->gc.disabled || g_mrb->gc.iterating) return 0;
  mrb_full_gc(g_mrb);
  return 1;
}
```

`g_mrb` is the state that last asked for a buffer. `gpu_rt_buffer_create` names it, and so does the binding of a gem whose core creates buffers, with `gpu_mrb_collect_for(mrb)` from `include/gpu_runtime.h` before such a call.

```ruby
# Spinel
module GPU
  module Native
    ffi_callback :collect_fn, [], :int
    ffi_func :gpu_core_set_collect, [:collect_fn], :void
  end
  def self.collect
    GC.start
    1
  end
  Native.gpu_core_set_collect(method(:collect))
end
```

This was built and measured ([experiment 2](#15-experiments)). A loop makes two arrays of 4 KiB a round for 2000 rounds, with a step of 64 KiB:

| | Most memory held | Buffers alive at that time | Collections the core started |
|---|---|---|---|
| mruby 4.0.0, with the hook | 72 KiB | 18 | 250 |
| Spinel, with the hook | 72 KiB | 18 | 250 |
| mruby 4.0.0, without | 10,592 KiB | 2,648 | 0 |
| Spinel, without | 4,348 KiB | 1,087 | 0 |

With the hook both forms behave the same, to the buffer, because one piece of code decides. mruby 3.4.0 gives the same three numbers. `GC.start` inside the callback runs the finalizers before it returns, so the memory is back when the core tries again. A limit on memory (`GPU.memory_limit=`) raised `GPU::OutOfMemoryError` after the same number of arrays in both forms.

**Since then: a second hook, for mruby only.** mruby `master` (after 4.1.1) has `mrb_gc_adjust_memory_usage()` ([mruby/mruby#8132](https://github.com/mruby/mruby/pull/8132)), so that its own GC can count what the buffers hold. The core reports each buffer through `gpu_core_set_memory_adjust`: its size before it is created, and the same size, negative, when it is released or could not be created. The policy above stays as it is, behind it. Spinel offers a package no function for that (none was found in `77102de8`), so its binding sets no hook. That is why the hook is declared in `src/core/gpu_core_internal.h`, and `gpu_core.h`, which the other gems copy, did not change. See README.md, "mruby master (after 4.1.1): its own GC counts the buffers".

**One rule for the bindings.** The hook runs inside `gpu_core_buffer_create`, so inside a core function. An array that the function is using must be reachable at that moment, or its finalizer frees a buffer in use. In mruby the arguments and `self` are on the VM stack. In Spinel the rule is: *an array whose handle is passed to a core function is held in a local variable, in `self` or in an argument until the call returns.*

```ruby
NArray.wrap(Native.gpu_na_add(@handle, other.handle))          # right: self and other are alive
Native.gpu_na_add(@handle, other.reshape(1, 4).handle)         # wrong: nothing holds the reshaped array
```

To find mistakes, the core has a stress switch (`GPU_CORE_GC_STRESS=1`): it asks for a collection at every creation. What that collection frees goes back to the device, not to the pool, and the host record of every buffer freed while the switch is on is kept, filled with a fixed pattern, until the device shuts down. So a handle used after its buffer was freed fails where it is used, instead of reading the buffer that the same creation makes next (README.md, "Memory and the GC"). Both forms run their tests once with it.

## 6. The cores, gem by gem

The tables list what a core provides. The exact signatures are the implementation issues' to settle. What matters here is where the line between core and binding runs.

### runtime (`src/core/gpu_core.h`)

Today's `gpu_rt_*` API in `include/gpu_runtime.h` is the model. The core API is that API without `mrb`, without the three functions that work on `mrb_value` (`gpu_rt_buffer_wrap`, `_get`, `_check`), and with error values.

| Group | Core | Notes |
|---|---|---|
| Context | start on first use, ready, info, feature, limits, list of devices, choose a device, shutdown | The strings of `GPU.info` have getters, since the FFI passes no struct of strings |
| Buffers | create, release, size, dtype, ndim, shape, count, map, unmap, sync, a tag | The tag is one `uint32_t` a gem may set on a buffer. narray uses it for "complex" |
| Pipelines | create from SPIR-V, release, count | The reason for a failure is in the last-error record |
| Dispatch | record a dispatch, sync, pending, sync mode | The descriptor struct stays: other cores call this, Ruby does not |
| Memory | bytes held, heap, step, limit, counters of collections | `GPU.memory`, `GPU.gc_threshold=`, `GPU.memory_limit=` |
| Hooks | collect; since then also the report of what a buffer holds, for mruby only | [Device memory](#device-memory) |
| Errors | the record, `gpu_core_fail` | [Errors](#4-errors) |
| Profiler | begin, end, and the records as plain structs: dispatches, waits, transfers; the table as text; the trace as JSON written by C | Today `gpu_profile.c` builds Ruby Hashes and Arrays (116 of its 722 lines use mruby's API). The collection of records is core. Building the Ruby objects is binding |
| Buffer pool | inside the core | Being written now. It sits below both bindings, so both forms get it. Its memory counts in the bytes held |

`gpu_rt_*` stays, as part of the binding for mruby: each function calls the core and raises when the core reports failure. A gem written on `gpu_runtime.h` today keeps working, and a gem can move to the core one function at a time.

How much of today's C is already core: `gpu_vulkan.c` uses mruby's API in 31 of 850 lines and `gpu_buffer.c` in 17 of 219. Nearly all of them are `mrb_raisef`, `mrb_malloc` and `mrb_free`.

### narray (`src/core/gpu_narray_core.h`)

`gpu_narray.c` is where most of the work is: 1,315 lines, of which 320 use mruby's API.

| Group | Core | Stays in each binding |
|---|---|---|
| Creation | create from dtype and shape; `seq`; `fill` with an integer or a float | Reading a shape from arguments |
| Host data in | write `n` elements from `double` or `int64_t`, with the conversion rules of today's `elem_set` | Walking a nested Array; mruby's big Integers |
| Host data out | read `n` elements from an offset as `double` or `int64_t` | Building the Array, nested by the shape |
| `cast`, `reshape` | from a buffer to a new buffer; the inferred extent of `reshape` | |
| `[]` | a slice from one index for each dimension: kind (integer, range, all), begin, end, flags for an open end and an exclusive end. The range rules and their messages | Reading Integer, Range and `true` |
| Arithmetic | `+ - * /` between two arrays with broadcasting and promotion, with an integer scalar, with a float scalar; negation; the complex rules | Telling an Integer from a Float; the class of the result (below) |
| `sum` | as `double` for float32, as `int64_t` for the integer dtypes | Integer or Float |
| FFT | `rfft`, `fft2`, `ifft2`, `real`, `magnitude`, `power_spectrum`, `fftfreq` | |
| `.npy` files | load and save by path | Being written now, as a core and a binding |
| Pipelines | the built-in SPIR-V and its pipelines | |

**The class of a result.** An array's class is its dtype's (`GPU::SFloat`, `GPU::UInt8`, ...), or `GPU::SComplex`. Today C looks classes up by name. In the design the core returns a buffer, and the binding chooses the class from the buffer's dtype and tag. Spinel accepted this (`NArray.wrap` in [experiment 4](#15-experiments)).

**A scalar's kind matters.** `a * 2` keeps an integer array's dtype and `a * 2.0` makes float32. So the core has two functions, and the binding picks one. Spinel keeps Integer and Float apart in such a method; checked.

### kernel (`src/core/gpu_kernel_core.h`)

The tracer, the code generator and the caches are Ruby already (`mrblib/gpu_kernel.rb`, 1,173 lines), and both forms share them.

| Group | Core | Stays in each binding |
|---|---|---|
| Compile | GLSL to SPIR-V with `glslangValidator`, or from the table ([section 10](#10-ahead-of-time-kernels)); the pipeline | The `GPU::Kernel` object and its instance variables |
| `Kernel#call` | checks the arrays' shapes and dtypes against the kernel, and dispatches; a reduction returns a `double` | When the dtypes differ, calling `variant` (Ruby) and then the core again |
| `Fused#call` | the plan: the signature (`2:bb`), the strides and the push constants from the arguments; the dispatch | Calling `specialize` (Ruby) for a signature that has no kernel yet |
| Arguments | a list built by calls: reset, add an array, add an integer, add a float | The FFI passes no list of pointers |
| Float literals | `gpu_kn_float_literal(double, char *)` | [Section 9](#9-the-shared-ruby-code) |

`fuse_plan` (170 lines of C) is the rule that decides a signature. It stays C, in the core, and both forms call it. The spike of 2026-12-12 wrote it a second time in Ruby for Spinel. That copy is dropped.

### image (`src/core/gpu_image_core.h`)

| Group | Core | Stays in each binding |
|---|---|---|
| Colormap | from a buffer, a colormap's index, and optional limits, to a `uint8` buffer of `[height, width, 3]`; the names | Symbol or String to a name; the keyword arguments |
| PNG | the bytes needed at most; encode into the caller's memory; write to a path | The String. Spinel passes an `IO::Buffer` and reads the String from it; checked |
| Checks | two dimensions, dtype, not complex (by the tag) | The class of a wrong argument, in the message |

`png.c` is plain C already. The faster encoder and the colormap's limits on the GPU are being written now, and both are core.

### camera (`src/core/gpu_camera_core.h`)

`v4l2_capture.c` uses no mruby API. `camera.c` is mostly binding.

| Group | Core | Stays in each binding |
|---|---|---|
| Open | a V4L2 device, or a file of raw YUYV frames | |
| Read | the next frame's luma as a `uint8` buffer of `[height, width]`; a status tells the end of a file from an error | `nil` at the end |
| The rest | width, height, rewind, close, closed, whether V4L2 is there, the timestamp of the last frame | The timestamp is being written now |

### Lines of C today

| Gem | C lines (without blank lines and SPIR-V headers) | Lines that use mruby's API | Methods defined in C |
|---|---|---|---|
| runtime | 2,770 | 419 | 22 |
| narray | 1,198 | 320 | 29 |
| kernel | 542 | 136 | 5 |
| image | 646 | 88 | 4 |
| camera | 636 | 88 | 9 |

(Counted on 2026-12-12 for the Spinel note; comments are not counted.)

## 7. The binding for mruby

What stays in `src/*.c`:

- the module, the classes and the methods (`mrb_define_*`), and the gem's init and final functions;
- `mrb_get_args`, and the checks on Ruby values: Integer or Float, a big Integer, Symbol or String, Range, a nested Array;
- building Ruby values: Arrays, Hashes, Strings, Symbols;
- `RData`, the `mrb_data_type` and its `dfree`;
- `gpu_mrb_raise_last`, and `TypeError`s about an argument's class;
- the collect hook, with mruby's two conditions (the GC disabled, objects being iterated), and in the other gems' bindings `gpu_mrb_collect_for(mrb)` before a core call that may create a buffer;
- the GC arena around loops that make objects;
- `mrb_funcall` where a Ruby method must run between two core calls;
- the `gpu_rt_*` API of `gpu_runtime.h`, as wrappers over the core.

A method's body becomes: read the arguments, call the core, raise on failure, wrap the result. In [experiment 1](#15-experiments) the bindings for mruby of three small gems were 56, 47 and 24 lines of C, and the bindings for Spinel 47, 56 and 21 lines of Ruby.

Nothing changes for a user of the mruby form. Every test of today must pass unchanged at each step. That is the check that a split changed nothing.

## 8. The binding for Spinel

### The file

One Ruby file at the root of the gem's repository, named after the package. It declares the core's functions, defines what the binding for mruby defines in C, and then loads the shared Ruby:

```ruby
# gpu_narray.rb
require "gpu_runtime"

module GPU
  module NANative
    ffi_func :gpu_na_add,  [:ptr, :ptr], :ptr
    ffi_func :gpu_na_read, [:ptr, :long, :float_array, :long], :long
    # ...
  end

  class NArray
    # The class of a buffer is its dtype's, or SComplex.
    def self.wrap(handle)
      GPU.raise_last if handle == nil
      a = GPU.class_of(handle).allocate
      a.adopt(handle)
      a
    end

    def adopt(handle)
      @handle = handle
      ObjectSpace.define_finalizer(self, proc { Native.gpu_core_buffer_release(handle) })
    end

    def handle = @handle

    def +(other)
      if other.is_a?(NArray)   then NArray.wrap(NANative.gpu_na_add(@handle, other.handle))
      elsif other.is_a?(Integer) then NArray.wrap(NANative.gpu_na_add_int(@handle, other))
      elsif other.is_a?(Float)   then NArray.wrap(NANative.gpu_na_add_float(@handle, other))
      else raise TypeError, "GPU::NArray#+ expects an NArray or a Numeric on the right ..."
      end
    end
  end
end

require_relative "mrblib/gpu_narray"     # the shared Ruby, the same file mruby compiles
```

`ffi_lib "vulkan"` is in the runtime's file only.

### What Spinel accepted

[Experiment 4](#15-experiments) wrote a binding with the shapes of Example 1's API over a small fake core, and Spinel `4aba5e87` compiled it without a change to the approach:

- `img[112...368, 192...448]`, `img[3, 4]`, `img[true, 0..1]`, `img[2.., ...3]`: one method `[](*index)` that takes Integers, Ranges and `true`, and returns an array or a Float;
- `GPU::SFloat.cast(x)` for an array, a flat Array and a nested Array;
- the class of a result chosen at run time from the dtype;
- `a * 2`, `a * 0.5` and `a * b` in one method, with Integer and Float kept apart;
- `sum` that returns an Integer for an integer array and a Float for float32;
- `low.(a, b, 2, 0.5)`: any number of arrays and numbers, pushed to the core one by one;
- `colormap(name = :viridis, vmin: nil, vmax: nil)`;
- finalizers: no buffer was alive after `GC.start`.

### What Spinel got wrong, and the rules that follow

1. **A class's own `new` does not dispatch class methods to the subclass.** Inside `def self.new(*shape)`, a call of another class method (`dtype_code`) ran the base class's, also when `new` was called on a subclass. So `GPU::UInt8.new(6, 8)` made a float32 array. The same method under another name dispatched correctly. The reproduction is 20 lines and is in [experiment 4](#15-experiments). **Rule: a binding defines `initialize`, never `self.new`.** With `initialize` and `self.class.dtype_code` everything behaved as in mruby.
2. **An `ffi_func` is called through its module** (`Native.gpu_na_add(...)`), also from inside that module's own methods.
3. **A pointer must not enter an Array or a Hash of mixed values** (Spinel's FFI document). A handle lives in an instance variable or a local.
4. **The rule of [section 5](#5-ownership-the-collectors-and-device-memory)** about arrays that a core function uses.

### Packages

**One package for each gem, in the gem's repository.** The gems stay separate for mruby, and a user of one gem should not need the others in Spinel either. The dependencies in `spin.toml` are those of `mrbgem.rake`.

**The problem found: spin gives a package's C no path to another package's headers.** spin compiles each C file with `cc -O2 -c file.c -I <the package's own root> -I <Spinel's headers>` (`tools/spin.rb`, `native_objs`). `spin.toml` has no key for an include path. So `#include <gpu_core.h>` in narray's core fails:

```
mruby-gpu-image/src/core/gpu_img_core.c:1:10: fatal error: 'gpu_core.h' file not found
```

Three ways around it were tried ([experiment 1](#15-experiments)):

| Way | Result |
|---|---|
| `CPATH` names the other packages' header directories | Builds and runs. But every user must set it, and the `Makefile` of `spin pack` needs it too |
| **Each package carries a copy of the headers it includes**, next to its core sources, included with quotes | **Builds and runs with no setting**, with `spin build` and with `make` from `spin pack` |
| One package for all gems | Not built. It needs one repository that holds all five gems (submodules), and forwarding headers |

The design takes the second way. The copies are few: `gpu_core.h` in narray, kernel, image and camera, and `gpu_narray_core.h` in kernel. Two things keep a copy honest:

- CI compares each copy with the header at the runtime commit that the gem's tests use, and fails on a difference.
- The copy has the API version in it, and the gem's init asks the runtime for that version, as `gpu_rt_require` does today. A stale copy is then an error when the program starts, not a crash later.

The lasting fix is for spin to put the roots of a package's dependencies on the include path of its C, as it already does for Ruby. That is a request to Spinel ([open question 6](#16-open-questions)).

**Since then: spin does it.** [matz/spinel#18890](https://github.com/matz/spinel/pull/18890) was merged on 2026-12-25. `spin build`, and the `Makefile` that `spin pack` writes, now compile a package's C with its own root on `-I`, then the roots of its dependencies and of theirs, then Spinel's headers. A pack contains the headers of all of them, and an edit of a dependency's header compiles the C that depends on it again. `SPINEL_COMMIT` has this since 2026-12-26.

**The copies stay all the same.** The other four gems keep `src/core/gpu_core.h` and the workflow `header-copies.yml`, which compares it with the one on this repository's `main`. Their job `Build the core alone` compiles `src/core/*.c` with nothing else on the include path, and with the copy it does not have to clone mruby-gpu-runtime. mruby's build and spin's then compile the core from the same `#include "gpu_core.h"`.

A gem that dropped its copy would have to change that line too, because it is the root of a package that is searched and not its `src/core/`. Checked on 2026-12-26 with mruby-gpu-narray `3713ee7` and Spinel `77102de8`: without the copy, `#include "gpu_core.h"` is still not found. With `#include <src/core/gpu_core.h>`, narray's nine programs pass in `spin test`, and a pack of a small application builds with `make`. mruby would then need the runtime's root on its include path as well.

**A dependency is pinned by `spin.lock`.** With a git dependency, `spin lock` wrote the full commit, and a later commit in the dependency was not picked up until the lock was written again. Checked. An application commits its `spin.lock`. A library does not.

**Caches.** spin keeps compiled package C in `$XDG_CACHE_HOME/spin/native/<package>-<version>-<cc>/` and fetched packages in `$XDG_CACHE_HOME/spin/packages/<package>-<version>/`. Two checkouts of one package at one version share those. CI and a worktree therefore set `XDG_CACHE_HOME` to a directory of their own.

### The `mruby.h` clash

The prototype of 2026-12-12 compiled the runtime's C against a stand-in `mruby.h`. Spinel's runtime has a header of that name (`lib/regexp/shim/mruby.h`), and the `Makefile` of `spin pack` searches Spinel's directories first (`-Ilib -Ilib/regexp -Ilib/regexp/shim`, then `-Inative/<package>`). That order is still so at `4aba5e87`. Since then the package's own directory comes first, as in `spin build` ([matz/spinel#18889](https://github.com/matz/spinel/pull/18889), merged 2026-12-25).

With a core that includes no `mruby.h`, there is nothing to clash. The binding for mruby does include it, but it is not in `sources`, so spin never compiles it. A pack of three packages built with plain `make`, and its binary linked only `libSystem`. Checked.

The stand-in header is dropped. It let a spike run in a day, but it kept `longjmp` across the core and could not carry `mrb->gc`.

### The program

mruby has no `require` for gems, and Spinel needs one. So an application has a file of two lines for Spinel, and the program itself is one file for both forms:

```ruby
# app/bin/lowpass.rb, for Spinel only
require "gpu_camera"; require "gpu_kernel"; require "gpu_image"
require_relative "../../lowpass_file"       # the program, as mruby runs it
```

`require_relative` to a file outside the application's directory worked. Checked.

## 9. The shared Ruby code

**Today's `mrblib` compiles under Spinel `4aba5e87` as it is.** `mrblib/gpu_narray.rb` (163 lines), `mrblib/gpu_kernel.rb` (1,173 lines) and `mrblib/image.rb` (29 lines) of the main branches were compiled unchanged, with stand-ins for what the bindings define. Spinel compiles only code that is reached, so the test calls every public method of the three files: 38 results, the same from CRuby 4.0.9 and from Spinel. The output of 27 tracer cases (390 lines of GLSL and error messages) is the same from Spinel, mruby 4.0.0 and mruby 3.4.0 with the real gems, but for one float literal (below).

Two things must change, both in kernel.

### 1. `iterate`

Spinel refuses a block inside a block that `instance_exec` runs, when the inner block reads the outer block's parameter:

```ruby
GPU.kernel_source { |x| iterate(x, 20) { |g, i| (g + x / g) * 0.5 } }
# spinel: unsupported proc referencing an uncaptured outer variable `B1_9_x` (later slice)
```

This is still so at `4aba5e87`. An `iterate` whose block reads only its own parameters compiles. The change is three lines:

```diff
-    def iterate(init, count, &block)
-      raise ArgumentError, "iterate requires a block" unless block
+    def iterate(init, count)
+      raise ArgumentError, "iterate requires a block" unless block_given?
...
-      body = Expr.numeric(instance_exec(acc, idx, &block), "iterate body")
+      body = Expr.numeric(yield(acc, idx), "iterate body")
```

With it Spinel accepts the nested form, and the GLSL is the same as before, byte for byte, also when the inner block calls the kernel's vocabulary (`sin`, `where`, a second `iterate`). The inner block's `self` is the outer block's, which `instance_exec` already set. Checked with CRuby and Spinel.

### 2. Float literals

The tracer prints a Float into the GLSL with `Float#to_s`. The forms print differently:

| `100.0 / 3` | |
|---|---|
| CRuby 4.0.9, Spinel | `33.333333333333336` |
| mruby 4.0.0, mruby 3.4.0 | `33.3333333333333` |

Of 2,016 values tried, 1,831 print differently in mruby 4.0.0. The text is the key of the kernel cache and of the ahead-of-time table, and two texts can also give two different float32 values in the shader. Example 1's numbers (`0.01`, `1.0`, `0.0`) print the same everywhere, so Example 1 is not affected, but the twin test of anything else is.

Ruby's own formatting is no way out. These were tried in CRuby, Spinel, mruby 4.0.0 and mruby 3.4.0, on 2,016 values (the first two rows and the last two) or 20,020 values (the two in the middle):

| Way to print | Same text in all four? |
|---|---|
| `Float#to_s` | No |
| `"%.17g" % f` | No: mruby does not round the 17th digit correctly (`33.333333333333339`) |
| The shortest of `"%.1g"` to `"%.9g"` that reads back as the same float32 | No: 13 values differ in mruby 4.0.0, which switches to the exponent form at another point |
| The same with `"%.0e"` to `"%.8e"` | No: mruby prints `1.e+00` and `1.0e-02` for `"%.0e"` |
| The bits of the float32: `[f].pack("e").unpack("V")` | Yes |
| `"%.9g" % f`, always nine digits | Yes, but nine digits of the Float do not always name the float32 nearest to it, and nine digits of that float32 are hard to read (`0.01` becomes `0.00999999978`) |

**The design: the core prints the literal.** `gpu_kn_float_literal(double value, char *out)` rounds to float32 and writes the shortest decimal that reads back as that float32, with C's `snprintf` and `strtof`. Both forms call the same C, so the text is the same, and the value in the shader is exactly the float32 nearest to the Ruby Float. The alternative is the bits (`uintBitsToFloat(0x3c23d70au)`), which needs no C but makes the GLSL hard to read ([open question 2](#16-open-questions)).

### Rules for the shared Ruby from here on

- No `eval` of a string, no `define_method` with a computed name. (`[:+, :-, :*, :/].each { |op| define_method(op) ... }` is a literal list and compiles.)
- No block inside an `instance_exec` block that reads the outer block's parameters.
- A String literal is frozen in Spinel: `s = ""; s << "x"` raises. Write `+""`.
- A method that Spinel must compile exists in both bindings. Adding a method to one binding and calling it from `mrblib` breaks the other form's build. CI catches it.
- Float output of a program differs between the forms (`puts 0.1 + 0.2`). Tests compare bytes, or format with `"%.6f"`.

## 10. Ahead-of-time kernels

mruby-gpu-kernel#15 is being built now: the `GPU.fuse` blocks of a program are traced when the program is built, and the SPIR-V goes into a table, so the device needs no glslang. Its spike (branch `yujiteshima/aot-spike`) made the same SPIR-V for both forms.

**One table, in one generated C file, linked by both forms.**

```c
/* gpu_precompiled.c, written by the build step */
#include "gpu_kernel_core.h"
static const uint32_t k0[] = { 0x07230203, ... };
const gpu_kn_precompiled gpu_kn_precompiled_table[] = {
  { "<the GLSL source, or its hash>", k0, sizeof(k0) },
};
const size_t gpu_kn_precompiled_count = 1;
```

The kernel's core has a weak definition of the table with no entries. A program that has a table links the generated file, and its strong definition wins. A program without one links too.

| Form | Where the generated file goes |
|---|---|
| mruby | `src/` of a generated mrbgem that depends on mruby-gpu-kernel, added with one `conf.gem` line |
| Spinel | `native/` of the application's own package, named in its `sources` |
| Plain C | compiled with the program |

Checked in [experiment 3](#15-experiments): an application package with a table of real SPIR-V (796 bytes, from `glslangValidator --vn`) over a weak default in a dependency's C, through a git dependency, with `spin build` and with `make` from `spin pack`. The application without a table linked as well and found nothing. The spike before it ran such a table in a Spinel binary on the Mac and on the Raspberry Pi 5, without glslang.

For the table to hit in both forms, both must print the same GLSL. That is [section 9](#9-the-shared-ruby-code)'s float literal. Until it is fixed, the build step traces with the form the program will run in.

## 11. The twin test

**What it proves:** one program, built in both forms from the same checkouts of the five gems, gives the same bytes.

**Where:** mruby-gpu-examples, `example1/twin/`.

```
example1/twin/
  twin.rb            the program: Example 1 over the frames of a file
  spinel/            the Spinel application: spin.toml, spin.lock, bin/twin.rb (two lines)
  run.sh             builds both forms, runs both, compares
```

**The program** runs the five lines of `lowpass_file.rb` for each of N recorded frames (`frames_640x480.yuyv`, from `make_frames.rb`, which writes the same bytes on every machine). For each frame it writes:

- `out_<i>.f32`: the filtered 256 x 256 as float32, before the colormap;
- `lowpass_<i>.png`: the image;
- one line of text without a Float: the frame's number and the sizes of the two files.

**The comparison** is `cmp` on every file and `diff` on the text. The last line is `ALL CHECKS PASSED`, as in `example1/check.sh`.

**Why the bytes should be equal.** Both forms run the same core, compiled by the same compiler on the same machine, the same SPIR-V, on the same device. The Ruby above the core decides only which core functions run, in which order, with which arguments. Three things could still differ, and the design answers each:

| Could differ | Answer |
|---|---|
| The GLSL text of a traced kernel, and so its SPIR-V | [Section 9](#9-the-shared-ruby-code)'s literal; and both forms link the same table |
| Host floating-point code compiled with other flags | Rule 8 of [section 3](#3-rules-for-a-core) |
| The order of dispatches, if a collection runs at another moment | A collection frees buffers and never changes a result. The batch may be cut at another place, which does not change what a dispatch computes |

The twin test compares the two forms **on one machine**. Results on two machines differ (another GPU and driver), in mruby alone as much as between the forms.

**The same sources.** `run.sh` takes one directory of checkouts. mruby gets it as `MRUBY_GPU_GEMS`. The Spinel application's `spin.toml` names the same directories as path dependencies. In CI the directory holds the commits under test.

**Where it runs:**

| Machine | How the Spinel form gets there |
|---|---|
| This Mac (MoltenVK) | `spin build` |
| CI, lavapipe, x86-64 and arm64 | `spin build`, with the pinned Spinel |
| Raspberry Pi 5 (V3D) | `spin pack` on the Mac or in CI, then `make` on the Pi. The Pi's Ruby 3.2.3 cannot build Spinel |

**A twin test for each gem.** Before Example 1 runs, each gem needs the same check on its own. A gem's `test/spinel/*.rb` are programs with a committed `.expected` file, run by `spin test`. The same programs run under mruby in the gem's CI, and the output is compared with the same `.expected`. A test without `.expected` would be compared with CRuby, which has no binding, so every test has one.

In [experiment 1](#15-experiments) a small twin of three packages passed: 11 lines of output, the same from Spinel, mruby 4.0.0 and mruby 3.4.0.

## 12. Example 1 in plain C

A third form, as the baseline: `example1/c/lowpass.c` in mruby-gpu-examples, about 100 lines, written on the five cores' headers and built by a `Makefile` that compiles the cores. No mruby and no Spinel.

```c
gpu_camera *cam = gpu_cam_open_file("frames_640x480.yuyv", 640, 480);
gpu_core_buffer *frame = gpu_cam_read_gray(cam);
gpu_core_buffer *f32   = gpu_na_cast(frame, GPU_CORE_DTYPE_FLOAT32);
gpu_core_buffer *img   = gpu_na_slice(f32, index, 2);            /* [112...368, 192...448] */
gpu_core_buffer *f     = gpu_na_fftfreq(256, 1.0);
/* low.(f.reshape(1, 256), f.reshape(256, 1)): the kernel comes from the table */
...
gpu_img_write_png(colors, "lowpass.png");
```

The fused kernel is traced from a Ruby block, so the C program takes its SPIR-V from the table of [section 10](#10-ahead-of-time-kernels), by its signature.

What it is for:

- **The comparison.** Size of the binary, start-up time, time of a frame, and memory, for mruby, Spinel and C on the same machine. This is the number behind "the form a rewrite would have".
- **A three-way twin test.** The C program's files must equal the other two forms' files.
- **A test of the cores.** If Example 1 cannot be written in C on the cores alone, something is still in a binding that belongs in a core. It is also the cores' first user that is not a binding.

It is written after the cores of Example 1's path exist, and before the Spinel bindings are finished: it finds the gaps earlier.

## 13. CI

### Spinel, pinned

One line in the CI template's inputs:

```yaml
SPINEL_COMMIT: 77102de819c48bc24cfb2b5620b24b61f9fd3a3a
```

`4aba5e87` (2026-12-12) is the commit of every check in this document that names no other, and nothing here needs a newer one. The pin moved to `77102de8` on 2026-12-26, for the three changes of [open question 6](#16-open-questions) that are merged. A job builds it:

1. `ruby/setup-ruby` with Ruby 3.4 or later. Building Spinel runs `ruby tools/gen_respond_to_tables.rb`, which needs Prism. Ubuntu 24.04's Ruby 3.2 has none, and neither has the Raspberry Pi's 3.2.3.
2. `git clone`, `git checkout $SPINEL_COMMIT`, `make deps && make`. On this Mac that took 64 s with `-j8`. On the Raspberry Pi 5 it took 9 min 11 s on 2026-12-12, with the generated header copied from the Mac.
3. `actions/cache` keeps `bin/` and `lib/`, keyed by the commit and the runner's architecture, so most runs skip the build.

Moving the pin is a pull request that changes one line, and the twin tests decide whether it is safe. A scheduled job builds Spinel's `master` once a week and runs the twin tests. Its failure is a warning, not a red main branch.

### Jobs

| Job | In | What it does |
|---|---|---|
| The suites of today | every gem | Unchanged: mruby 3.4.0 and 4.0.0, x86-64 and arm64, lavapipe |
| Core alone | every gem | Compiles `src/core/*.c` with `-Wall -Werror` and no mruby include path. A core that includes `mruby.h` fails here |
| Header copies | narray, kernel, image, camera | `cmp` each copied header with the dependency's |
| `spin test` | every gem | Builds the gem as a package and runs `test/spinel/`, on lavapipe, with `XDG_CACHE_HOME` in the workspace. Also runs the same programs under mruby against the same `.expected` |
| GC stress | runtime, narray | The tests once with `GPU_CORE_GC_STRESS=1`, in both forms |
| The twin test | examples; later as a downstream suite of each gem | [Section 11](#11-the-twin-test) |
| Pack | examples | `spin pack`, then `make` with no Spinel on `PATH`, on arm64. This is what the Pi does |

A Spinel job needs the Vulkan loader's development files (`libvulkan-dev`) for `-lvulkan`. It needs no `pkg-config`. On this Mac, which has none, `CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib` is enough.

## 14. Estimates, order and risks

### Estimates

In working days of one worker, tests and review rounds included. They assume the experiments' layout, and are good to about half as much again.

| Gem | Core | Binding for mruby | Binding for Spinel | Tests and CI | Sum |
|---|---|---|---|---|---|
| runtime | 4: error values through `gpu_vulkan.c`, `gpu_buffer.c`, `gpu_api.c` (about 45 raises); the collect hook | 1: `gpu_rt_*` as wrappers | 2 | 2: the Spinel job in the CI template | 9 |
| runtime, the profiler | 2: records as structs | 1 | 1 | 1 | 5 |
| narray | 6: 1,198 lines, 320 on mruby's API | 2 | 4: indexing, `cast`, `to_a`, the classes | 2 | 14 |
| kernel | 3: the plan, the two calls, the literal | 1 | 2 | 1, and `iterate` | 7 |
| image | 1.5 | 0.5 | 1 | 0.5 | 3.5 |
| camera | 1 | 0.5 | 1 | 0.5 | 3 |
| examples | | | | 3 for the twin test, 2 for the C program, 1 for the Pi | 6 |
| **Sum** | | | | | **47.5** |

For **Example 1 only**, less is needed: no profiler, and of narray only `cast`, slicing, `reshape`, `fftfreq`, `fft2`, `ifft2`, `real`, `*` and `to_a`. That is about 30 days. Between 2026-12-13 and 2027-03-23 there are 14 weeks. After the runtime's core, the gems can be done side by side.

### Order

| Step | What | Done when |
|---|---|---|
| 0 | Decide the open questions. Send the reports to Spinel | |
| 1 | **runtime: the core, with `gpu_rt_*` as wrappers.** No change for mruby | Every gem's suite of today passes on it, unchanged |
| 2 | **runtime: the Spinel package and the CI job** | `spin test` passes on lavapipe: buffers, errors, the collect hook |
| 3 | **narray: the core and both bindings**, Example 1's path first | narray's suite passes; `test/spinel/` passes in both forms |
| 4 | **image, camera, kernel**, side by side. kernel takes the table from #15 | the same, for each |
| 5 | **Example 1 in plain C** | Its files equal mruby's |
| 6 | **The twin test of Example 1**: Mac, CI, then the Pi | `ALL CHECKS PASSED` on all three |
| 7 | The rest: the other dtypes and operations of narray, `map`, `map2` and reductions of kernel, the profiler, `GPU.devices` | Each gem's whole suite runs in both forms |
| 8 | README sections, and the numbers for the final report | |

Steps 1 and 3 touch the files that other work is changing now (the buffer pool, `.npy` files, the PNG encoder, the colormap's limits, frame timestamps, ahead-of-time kernels). That work lays its new C out as a core and a binding already. A step starts from main after those pull requests are merged, and a step that must run next to one of them takes the files the other does not touch.

### Risks

| Risk | How likely | What limits it |
|---|---|---|
| **Spinel changes.** It moves every day, and a later commit may refuse what `4aba5e87` accepts | High over three months | The pin. The weekly job on `master` says early |
| **Spinel compiles something wrongly without saying so**, as with `self.new` | It happened once in one day of experiments | The twin tests: every binding method is run in both forms. The rule against `self.new` |
| **The header copies drift** | Low | The CI job and the version check at start |
| **A finalizer frees a buffer in use**, when a binding breaks the rule of section 5 | Medium, in new binding code | The stress switch, in CI |
| **Host float code differs between the two builds of a core** | Low with clang, not known with GCC on the Pi | Rule 8. The twin test on the Pi is the check |
| **The split changes the mruby form** | Medium: narray's C is rewritten around error values | Every test of today, unchanged, at each step. 1,594 tests across the five gems |
| **Two bindings drift apart** | Medium over time | `test/spinel/` runs the same programs in both forms. A method added to one binding only breaks the other's build |
| **The work collides with the other branches** | High in December | The order above |
| **Spinel's build needs Prism** | Certain on the Pi | `spin pack` |
| **The Spinel form cannot do what a script can**: a new script on the device means a new build | By design | Both forms stay. This is the reason for two |
| **Time.** P4 is the grant's heaviest phase, and this is an added task | Medium | Example 1 first (30 days). Step 7 can move past the final report |

## 15. Experiments

All in a directory of the worktree that git ignores, on 2026-12-13: Apple M6, macOS, Apple clang 21.0.0, MoltenVK, Ruby 4.0.9, glslang 16.6.0, Spinel `4aba5e87`, mruby 4.0.0 and 3.4.0. spin's caches were in the worktree (`XDG_CACHE_HOME`).

### Experiment 1: packages that carry C and depend on each other; buffers between them

Three small gems in the layout of [section 2](#2-layers-and-layout), each an mrbgem and a spin package: `gpu_runtime` (buffers, errors, memory), `gpu_narray` (its core calls the runtime's), `gpu_image` (its core takes a buffer that narray's Ruby made). The cores work on host memory, with no GPU: the experiment is about the build and the boundaries. One program, `twin.rb`, of 47 lines.

| Check | Result |
|---|---|
| A package's C includes another package's header | **Fails**: spin passes only the package's own root as an include path |
| The same, with `CPATH` | Builds and runs |
| The same, with a copy of the header in each package | Builds and runs, with no setting |
| The binding for mruby in the same tree | spin warns about each file (`... is not named by [package] sources and was NOT compiled`). An `exclude` line stops the warnings |
| A buffer made by one package's Ruby, passed to another package's C | Works: the Ruby object gives its pointer (`a.handle`) |
| Bytes with NUL from C to a Ruby String | Works, through an `IO::Buffer` and `get_string` |
| `spin pack`, then `make` with no setting | Builds; the same output; links `libSystem` only |
| The same cores as mrbgems, mruby 4.0.0 and 3.4.0 | Build; mruby needs `src/core/*.c` added to `spec.objs`, since it compiles `src/*.c` only |
| **The twin** | **11 lines of output, the same from Spinel, mruby 4.0.0 and mruby 3.4.0** |
| The program's entry for Spinel | `require_relative` to a file outside the application works |

Sizes, for scale only: the Spinel binary of the twin is 577 KB, and the mruby binary with its default gems is 1,483 KB.

### Experiment 2: device memory and the collectors

In the same gems. [Section 5](#5-ownership-the-collectors-and-device-memory) has the table: with the collect hook, both forms hold at most 72 KiB in 18 buffers and start 250 collections; without it, 10,592 KiB (mruby) and 4,348 KiB (Spinel). After the loop 4 buffers are alive, and none after `GC.start`, in both forms. A memory limit raises `GPU::OutOfMemoryError` at the same array in both.

### Experiment 3: a SPIR-V table linked into a Spinel binary

[Section 10](#10-ahead-of-time-kernels). A package with a weak `gpu_aot_find` that finds nothing; an application whose own C defines it over a real SPIR-V module. The application with the table printed `double: 796 bytes of SPIR-V, magic 0x7230203`, and the one without printed `not in the table`. The package came through a git dependency (`file://`), `spin lock` wrote its commit, and `make` from `spin pack` built the same program.

### Experiment 4: the shared `mrblib`, and a binding with Example 1's shapes

**`mrblib` unchanged.** [Section 9](#9-the-shared-ruby-code): the three files compile; 38 results are the same from CRuby and Spinel; 390 lines of GLSL are the same from Spinel and both mrubys but for one literal; `iterate` with an outer parameter is refused, and is accepted with `yield`.

**Float literals.** [Section 9](#9-the-shared-ruby-code)'s table.

**A binding with Example 1's shapes** (314 lines of Ruby over a fake core in `ffi_source`). [Section 8](#8-the-binding-for-spinel) lists what Spinel accepted. The one wrong result:

```ruby
class Base
  def self.code = 0
  def self.new(*shape)          # a class's own new
    a = allocate
    a.setup(code, shape.size)   # `code` should be the receiver's
    a
  end
  def self.make(*shape)         # the same body under another name
    a = allocate
    a.setup(code, shape.size)
    a
  end
  def setup(code, n) = (@code = code; @n = n)
  def show = "#{self.class.name} code #{@code}"
end
class Child < Base
  def self.code = 1
end
puts Child.new(6, 8).show    # CRuby: Child code 1    Spinel 4aba5e87: Child code 0
puts Child.make(6, 8).show   # CRuby: Child code 1    Spinel 4aba5e87: Child code 1
```

### What was not checked

- The real Vulkan core behind the new API. The prototype of 2026-12-12 and the kernel's spike ran the runtime's Vulkan core in a Spinel binary on the Mac and on the Pi, but through the stand-in header.
- GCC and the Raspberry Pi 5. Nothing in this task ran on the Pi.
- Linux and lavapipe with spin (the include-path finding comes from spin's source, which is the same on every platform).
- Shutdown order in Spinel ([section 5](#5-ownership-the-collectors-and-device-memory)).
- The profiler in Spinel.

## 16. Open questions

Each with a recommendation.

1. **Where do the Spinel packages live?**
   A package for each gem, in the gem's repository, needs copies of core headers until spin gives package C a path to its dependencies. One package for everything avoids the copies, but needs a repository that holds all five gems, and no gem can be used alone.
   **Recommendation: a package for each gem, with the copies and the CI check, and a request to Spinel.** It keeps a gem whole in one repository, both forms and both bindings in one pull request, and it works with spin as it is today.
   **Since then:** done so, in all five gems. The request was merged on 2026-12-25 ([matz/spinel#18890](https://github.com/matz/spinel/pull/18890)). The copies and the CI check stay, for the job that builds a core alone ([Packages](#packages)).

2. **How is a Float printed into GLSL?**
   By a core function, as the shortest decimal of the float32; or as the float32's bits.
   **Recommendation: the core function.** The GLSL stays readable, and `kernel_source` is something users look at. The bits are the fallback if the C library's `strtof` turns out to differ between platforms. Either way, every key in an ahead-of-time table changes once.

3. **Who owns the message of a `TypeError` about an argument's class?**
   The core cannot see a Ruby class. Each binding can write the message, or pass the class's name to a core function that writes it.
   **Recommendation: each binding writes it, and one test program in `test/spinel/` lists every such message and runs in both forms.** There are about 20, and they change rarely.

4. **What must run in both forms by 2027-03-23?**
   **Recommendation: Example 1 and what it uses, with the twin test on the Mac, in CI and on the Pi, and the plain-C program.** The rest of the gems' surface (step 7) follows when there is time, and the README says what the Spinel form has. `lowpass_loop.rb` uses `GPU.profile`, so the twin test's program does not use the profiler.

5. **When does the pinned Spinel move?**
   **Recommendation: only by a pull request that the twin tests pass, and at least once before the final report,** so that the report can name a recent commit. The weekly job on `master` gives the warning.
   **Since then:** it moved on 2026-12-26, from `4aba5e87` to `77102de8`.

6. **What is reported to Spinel, and in which order?** The maintainer sends; drafts can be written.
   - Package C cannot include a dependency's headers (a request: put the dependencies' roots on its include path). **Merged on 2026-12-25:** [matz/spinel#18890](https://github.com/matz/spinel/pull/18890).
   - A class's own `new` dispatches class methods to the base class (a bug, with the reproduction above).
   - A block inside an `instance_exec` block that reads the outer block's parameter is refused.
   - The `Makefile` of `spin pack` searches Spinel's `mruby.h` before a package's. **Merged on 2026-12-25:** [matz/spinel#18889](https://github.com/matz/spinel/pull/18889).
   - Found later: `spin pack` copies the headers under `build/` too, so when a package has two programs, the pack of one contains the pack of the other. **Merged on 2026-12-25:** [matz/spinel#18888](https://github.com/matz/spinel/pull/18888).
   - Building Spinel needs a Ruby with Prism, which the README does not say.
   **Recommendation: the first two first.** The first removes the copies. The second is the only one where Spinel gave a wrong result without a message.

7. **Should more of the binding for mruby become shared Ruby?**
   If the public methods were Ruby in `mrblib` over small primitives, both forms would share the argument handling too.
   **Recommendation: no, not now.** It rewrites tested C for the form that works, and Ruby is 0.02 ms of a frame either way. The twin tests keep the two bindings in step.

8. **Does `gpu_rt_*` stay?**
   **Recommendation: yes, as wrappers, through the grant.** Gems written on `gpu_runtime.h` keep working, and the split of each gem can go function by function.

9. **Does the twin test run on the Raspberry Pi 5 for this design, or only for the final report?**
   **Recommendation: once at step 6, and again for the final report.** Before that there is nothing to run there that the Mac does not show, and the Pi is shared.

## Sources

- The issue: [#28](https://github.com/yujiteshima/mruby-gpu-runtime/issues/28). Device memory and the GC: #24, #25, and README.md, "Memory and the GC".
- Spinel `4aba5e87`: `docs/spin.md`, `docs/FFI.md`, `docs/internals/spin.md`, `tools/spin.rb`.
- Spinel `77102de8`, the pinned commit since 2026-12-26, which has [matz/spinel#18888](https://github.com/matz/spinel/pull/18888) (what `spin pack` copies), [#18889](https://github.com/matz/spinel/pull/18889) (the package's own root first in a pack) and [#18890](https://github.com/matz/spinel/pull/18890) (the roots of the dependencies on `-I`), all merged on 2026-12-25.
- The prototype of 2026-12-12 (not in a repository): the runtime's Vulkan core and the Ruby of narray and kernel as a Spinel binary, on the Mac and the Raspberry Pi 5.
- mruby-gpu-kernel, branch `yujiteshima/aot-spike`, `spike/aot/README.md`: the ahead-of-time spike, both routes.
- mruby-gpu-examples, branch `yujiteshima/frame-cpu-mrbgpu-77`, `example1/README.md`, "Where a frame's time goes on the Raspberry Pi 5".
