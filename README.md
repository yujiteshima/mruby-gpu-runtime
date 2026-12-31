# mruby-gpu-runtime

> **The Vulkan Compute runtime shared by mruby's GPU gems.**

🚧 **Being extracted from [mruby-gpu-narray](https://github.com/yujiteshima/mruby-gpu-narray)** as part of the Ruby Association Grant 2026 project "Expanding GPU computing libraries for mruby" ([selection result](https://www.ruby.or.jp/en/news/20261102)). **The C API (`include/gpu_runtime.h` and `src/core/gpu_core.h`) may change during `0.x`.**

## Status

The Vulkan core of mruby-gpu-narray now lives here: device and queue setup, buffers and their memory, the descriptor layouts, pipeline creation, and the deferred batch that records dispatches and submits them once. So do the `GPU` module functions about the device and the batch: `GPU.info`, `GPU.device_name`, `GPU.sync`, `GPU.pending`, `GPU.sync_mode` and `GPU.memory`.

- The C API is `include/gpu_runtime.h` (backed by the plain C core in `src/core/gpu_core.h`): opaque handles for the context, buffers and pipelines, and functions that start with `gpu_rt_`. It is at API version 0.1 and **may change during `0.x`**; see [Writing a gem on the C API](#writing-a-gem-on-the-c-api).
- Release history is tracked in [`CHANGELOG.md`](CHANGELOG.md): `v0.2.0` is tagged at `5ce773c`, and `v0.1.0` at `6cb106b`. The gem has been on [mgem-list](https://github.com/mruby/mgem-list) since 2026-12-25 ([mruby/mgem-list#583](https://github.com/mruby/mgem-list/pull/583)), so a gem that depends on it needs only its name; see [Depending on it](#depending-on-it) and [`docs/mgem-list.md`](docs/mgem-list.md).
- A pipeline's layout is described by value: the number of storage buffers, the number of uniform buffers and the size of the push constants, up to what the device allows (`gpu_rt_context_limits`).
- Pipelines are cached. The same SPIR-V with the same layout is compiled once, however many times it is asked for.
- Each buffer has a `VkDeviceMemory` of its own. A freed buffer waits in a pool, and the next buffer of its size takes it, so a loop that makes the same temporaries in every round stops asking the device for memory; see [The buffer pool](#the-buffer-pool).
- The runtime starts mruby's GC when the buffers have grown by a threshold, and when the device has no memory for a buffer, so a loop that makes temporary arrays needs no `GC.start`; see [Memory and the GC](#memory-and-the-gc). On mruby `master` (after 4.1.1), mruby's own GC counts what the buffers hold as well; see [mruby master (after 4.1.1)](#mruby-master-after-411-its-own-gc-counts-the-buffers).
- The device can be chosen, and `GPU.info[:features]` says what it can do; see [Devices and features](#devices-and-features).
- `GPU.profile { ... }` shows where the time of a block goes, as a table and as a trace for Perfetto; see [Profiling](#profiling).
- The Vulkan code is a core in plain C, with no mruby header and with its errors as values, under the binding for mruby; see [The core](#the-core).
- The same core runs under Spinel, with a binding in Ruby: the `GPU` module, its errors, the GC for device memory, and the profiler (`GPU.profile`, `GPU::Profile`, `GPU.benchmark`, `GPU.measure_bandwidth`, `GPU.counters`); see [The Spinel form](#the-spinel-form).

## What it will provide

- Device selection and feature reporting (`GPU.info`): done, see [Devices and features](#devices-and-features)
- Buffers that carry a dtype and a shape, and a batch that records dispatches and submits them once
- Pipelines created from SPIR-V, with the shaders embedded in the binary: see [Shaders in a GPU gem](#shaders-in-a-gpu-gem)
- A C API with a single header for gem authors (`include/gpu_runtime.h`)
- A profiler: `GPU.profile { ... }` with per-dispatch GPU time and Chrome trace output: done, see [Profiling](#profiling)
- A GitHub Actions template that runs the tests on Mesa lavapipe, so no GPU is needed

[mruby-gpu-narray](https://github.com/yujiteshima/mruby-gpu-narray) and [mruby-gpu-kernel](https://github.com/yujiteshima/mruby-gpu-kernel) will be rebuilt on top of it. Like them, it links only against the Vulkan loader.

Progress is tracked in the [GitHub Project](https://github.com/users/yujiteshima/projects/3).

## Example 1

[Example 1](https://github.com/yujiteshima/mruby-gpu-examples) (`example1/lowpass.rb` and `example1/lowpass_loop.rb`) runs a 2-D FFT low-pass filter on 640x480 camera frames (central 256x256 crop). From `mruby-gpu-runtime`, it uses:

- **Vulkan device and context** (Vulkan initializes on first GPU use; `lowpass_loop.rb` calls `GPU.info` to print `:device` and `:backend`).
- **Device buffers** allocated under the hood by `mruby-gpu-narray`, `mruby-gpu-kernel`, `mruby-gpu-camera`, and `mruby-gpu-image`.
- **Batched deferred dispatch** shared across all GPU gems: each frame records 26 dispatches across 2 batches (one wait when `out.colormap` reads `out` back to determine limits, and one when `write_png` reads the colors).
- **GC-aware device memory and the buffer pool**: `lowpass_loop.rb` contains no `GC.start`, yet runs continuously without exhausting device memory and reuses freed buffers across frames (Raspberry Pi 5 measurements are in [The buffer pool](#the-buffer-pool)).
- **Profiling** (`GPU.profile` in `lowpass_loop.rb`): records per-frame GPU time from timestamp queries (or CPU-side fallback), wall time, dispatch count, wait count, and prints `prof.table` for the last frame.

## Supported devices

The table below reflects what has been measured and recorded in [`mruby-gpu-narray/docs/devices/`](https://github.com/yujiteshima/mruby-gpu-narray/blob/main/docs/devices/README.md) and in CI:

| Device | Driver | Status |
|---|---|---|
| Raspberry Pi 5 (`V3D 7.1.10.2`) | V3DV (Mesa 25.2.8) | Verified; recorded 2026-12-12 (`storage_8bit`, `timestamp_query`, `subgroups`, `memory_budget`) |
| Apple M6 | MoltenVK 1.4.2 | Verified; recorded 2026-12-12 (`storage_8bit`, `timestamp_query`, `subgroups`, `memory_budget`; runtime sees Vulkan 1.1) |
| Linux `x86_64` (`ubuntu-24.04` CI) | Mesa lavapipe 25.2.8 (`llvmpipe`, 256-bit) | Verified in CI; recorded 2026-12-12 |
| Linux `arm64` (`ubuntu-24.04-arm` CI) | Mesa lavapipe 25.2.8 (`llvmpipe`, 128-bit) | Verified in CI; recorded 2026-12-12 |
| Jetson AGX Orin | — | Not recorded yet |
| GeForce GTX 1080 Ti | — | Not recorded yet |

On Apple M6 through the Android Emulator 37.3.10 with KosmicKrisp (Mesa 26.3.0-devel), `maxStorageBufferRange` is `4294967295`, but timestamp queries are broken (3 profiler tests fail; see [How the time is measured](#how-the-time-is-measured)).

## Devices and features

A machine can have several Vulkan devices. A Raspberry Pi 5 has two, the V3D GPU and llvmpipe, which runs on the CPU.

```ruby
GPU.devices
# => [{index: 0, name: "V3D 7.1.10.2", type: :integrated},
#     {index: 1, name: "llvmpipe (LLVM 20.1.2, 128 bits)", type: :cpu}]

GPU.device = 1            # by index
GPU.device = "llvmpipe"   # or by name
GPU.device = nil          # the default again
```

The device starts at the first GPU operation, and it is chosen then, by the first of these that says something:

1. `GPU.device = index_or_name`, called before the first GPU operation.
2. The environment variable `MRUBY_GPU_DEVICE`, an index or a name. A script that makes no choice then runs unchanged on another device: `MRUBY_GPU_DEVICE=llvmpipe mruby script.rb`.
3. The first device that is not a CPU, or device 0 when every device is one.

- An index is the position in `GPU.devices`, which is the order Vulkan lists the devices in. That order can differ between machines and drivers; a name does not depend on it.
- A name matches the device whose name is equal to it, ignoring case. If there is none, it matches a device whose name contains it, so `"V3D"` finds `"V3D 7.1.10.2"` whatever the driver version. When several devices match, the one with the lowest index is used.
- `type` is `:integrated`, `:discrete`, `:virtual`, `:cpu` (a software rasterizer such as llvmpipe or lavapipe) or `:other`.
- `GPU.devices` and `GPU.device=` do not start the device.
- When no device matches, `GPU.device=` raises `ArgumentError`, and a `MRUBY_GPU_DEVICE` that matches nothing raises `GPU::DeviceError` when the device starts. Both messages list the devices.
- Once the device has started it cannot change, because the buffers and pipelines of every GPU gem live on it. `GPU.device=` then accepts only the device in use, and raises `GPU::Error` for another one.

`GPU.info` describes the device in use:

```ruby
GPU.info
# => {device: "V3D 7.1.10.2", api_version: "1.3.305", backend: "Vulkan", max_workgroups: 65535,
#     max_storage_buffer_size: 1073741824, device_index: 0, device_type: :integrated,
#     features: {storage_8bit: true, timestamp_query: true, subgroups: true, memory_budget: false}}
```

The values above are an example. `GPU.info[:features]` always has these four keys, and each value is `true` or `false`. The keys are stable: code may rely on them.

| Key | `true` when | C API |
|---|---|---|
| `:storage_8bit` | The device has `VK_KHR_8bit_storage` with `storageBuffer8BitAccess`: a shader may declare 8-bit integers in a storage buffer. | `GPU_RT_FEATURE_STORAGE_8BIT` |
| `:timestamp_query` | The compute queue writes timestamps (`timestampValidBits` is not 0, and `timestampPeriod` is positive). | `GPU_RT_FEATURE_TIMESTAMP_QUERY` |
| `:subgroups` | Compute shaders may use subgroup operations, at least the basic ones (`VkPhysicalDeviceSubgroupProperties`). | `GPU_RT_FEATURE_SUBGROUPS` |
| `:memory_budget` | The device has `VK_EXT_memory_budget`. | `GPU_RT_FEATURE_MEMORY_BUDGET` |

`true` means that the device has the feature and that the runtime has turned it on, so it can be used. The runtime turns on 8-bit storage and the memory-budget extension whenever the device has them; the other two need nothing turned on. A gem asks with `gpu_rt_context_has_feature`, which gives the same answers.

### The largest storage buffer

`GPU.info[:max_storage_buffer_size]` is the device's `maxStorageBufferRange`: the most bytes that one binding of a storage buffer covers. A dispatch binds a storage buffer whole, so a buffer must fit in that many bytes in whole 32-bit words, and the largest array is the value rounded down to a multiple of 4 bytes: 4294967292 on MoltenVK, which reports 4294967295. Creating a larger storage buffer raises `ArgumentError` at once, before any memory is asked for, so it is never a shader that reads past what the device binds:

```
gpu_rt_buffer_create: a storage buffer of 134217732 bytes, and the most on this device is 134217728 (maxStorageBufferRange)
```

- The check is in the core, so it holds for every gem and for both forms. A gem whose core creates its buffers reads the limit with `gpu_core_max_storage_buffer_size()`.
- It counts the buffer's memory, which is whole 32-bit words. Where the limit is not a multiple of 4, as on MoltenVK, an array of bytes the size of the limit, or up to 2 bytes smaller, does not fit either, and the message gives both sizes.
- A buffer that is only a uniform buffer is not checked here. A dispatch checks it against `maxUniformBufferRange`.
- Vulkan guarantees 134217728 bytes (128 MiB), so an array that fits in that fits on every device.

| Device | Driver | `max_storage_buffer_size` |
|---|---|---|
| Raspberry Pi 5: V3D 7.1.10.2 | V3DV (Mesa 25.2.8) | 1073741824 (1 GiB) |
| Apple M6 | MoltenVK 1.4.2 | 4294967295 (4 GiB less 1 byte) |
| Apple M6, in the Android Emulator 37.3.10 with the host's GPU | KosmicKrisp (Mesa 26.3.0-devel) | 4294967295 |
| CI's `ubuntu-24.04` and `ubuntu-24.04-arm` runners | lavapipe (Mesa 25.2.8) | 134217728 (128 MiB) |

## Profiling

`GPU.profile` runs a block and records what its GPU work did: each dispatch and its time, each wait for a batch, and each host transfer.

```ruby
prof = GPU.profile do
  a = GPU::SFloat[1, 2, 3, 4, 5, 6, 7, 8]
  (a * 2 + 1 - 3 + 4).to_a
end
puts prof.table
prof.write_trace("trace.json")   # open it in https://ui.perfetto.dev
```

```
GPU.profile on Apple M6: 3020.000 us, 4 dispatches, 1 wait, 2 transfers
dispatch time: GPU time from timestamp queries

operation  count      time (us)      mean (us)   share
scale          1          7.791          7.791    36.5%
adds           3         13.542          4.514    63.5%
total          4         21.333

wait               count      time (us)  GPU busy (us)  dispatches
buffer                 1       1032.291         21.333           4
total                  1       1032.291         21.333           4

transfers          count          bytes      time (us)
mapped buffers         2             64          3.584
```

The four dispatches ran in one batch, and the host waited once, at `to_a`. On this Mac the GPU was busy for 21 µs of that 1 ms wait.

| | |
|---|---|
| `GPU.profile(timestamps: true, bandwidth: false) { ... }` | Runs the block and returns a `GPU::Profile`. `timestamps: false` times the dispatches on the CPU side even where the device has timestamp queries. `bandwidth: true` runs `GPU.measure_bandwidth` before the block starts if no measurement is cached yet. |
| `GPU.profiling?` | `true` while a `GPU.profile` block runs. |
| `GPU.benchmark(n: 100, warmup: 5, timestamps: true) { ... }` | Runs the block `warmup` times, then measures `n` repeats, returning a `Hash` (`:n`, `:warmup`, `:device`, `:clock`, `:cpu`, `:gpu`) with mean, sample stddev, min, median, max and `:times_us` (in microseconds). `:gpu` is `nil` when timestamps are disabled, unavailable, or unusable. `to_s` formats the summary. |
| `GPU.measure_bandwidth(bytes: 4 << 20, iterations: 10, timestamps: true)` | Times `vkCmdCopyBuffer` between two temporary buffers (`2 * bytes` transferred per iteration), caches the median SI GB/s (`10^9 B/s`) until device shutdown, and returns `{bytes:, transferred_bytes:, iterations:, time_us:, bandwidth_gb_s:, clock:}`. Uses device-local memory when available and never fabricates a peak bandwidth. |
| `GPU.measured_bandwidth` | The cached GB/s from `GPU.measure_bandwidth`, or `nil` if not measured yet. |
| `GPU.counters` | Inspects `VK_KHR_performance_query` availability and returns `{supported:, extension:, sampling:, reason:, count:, counters:}`. |
| `#table` / `#to_s` | The text table, including bytes, effective GB/s, ratio to measured device bandwidth, source locations, roofline classification, memory & GC summary, fusion suggestions, and performance counter status. |
| `#trace` | The Chrome trace JSON, as a String (including GC pause slices and GPU Memory counter events). |
| `#write_trace(path)` | Writes `#trace` to a file and returns the path. |
| `#html` | Self-contained single-file HTML5 report (zero external CDN dependencies) with interactive CPU/Wait/GPU timeline, per-Ruby-line cost breakdown, roofline scatter plot & hints, concrete `GPU.fuse` suggestions, and memory/pool/GC timeline & allocation sites. |
| `#write_html(path)` | Writes `#html` to a file and returns the path. |
| `#to_json` | Versioned JSON snapshot (`"schema": "mruby-gpu-profile/1"`) capturing dispatches, waits, transfers, fusion suggestions, memory/GC events, bandwidth, and counters. |
| `#write_json(path)` | Writes `#to_json` to a file and returns the path. |
| `GPU::Profile.from_json(str)` | Parses a JSON snapshot String back into a full `GPU::Profile` (supporting `#table`, `#html`, `#trace`, `#roofline`, `#memory`, and `GPU::Profile.diff`). |
| `GPU::Profile.load_json(path)` | Loads a `GPU::Profile` snapshot from a JSON file on disk. |
| `GPU::Profile.diff(before, after)` | Compares two `GPU::Profile` objects (before/after an optimization or across devices), aligning operations, Ruby source lines, wait reasons, and memory/pool/GC stats; returns a `Hash` (`:summary`, `:memory`, `:operations`, `:sources`, `:waits`, `:table`) whose `#to_s` prints the formatted diff table. |
| `#dispatches` | `[{label:, source:, batch:, time_us:, clock:, groups:, bytes:, bandwidth_gb_s:, bandwidth_ratio:, bottleneck:, hint:}, ...]` in the order they were recorded. |
| `#roofline` | `{available:, measured_bandwidth_gb_s:, measured_bandwidth_clock:, summary: {memory_bound:, launch_bound:, compute_bound:, unclassified:}, operations: [...]}` classifying dispatches against measured copy bandwidth (`GPU.measure_bandwidth`), with actionable hints. |
| `#memory` | `{start_bytes:, end_bytes:, start_live_bytes:, end_live_bytes:, peak_bytes:, peak_live_bytes:, allocs:, frees:, alloc_bytes:, pool_hits:, pool_misses:, pool_hit_rate:, gc_count:, gc_total_us:, gc_max_us:, gc_events:, alloc_sites:, timeline:, warnings:}` recording buffer allocation sites, peak memory contributors, buffer-pool hit rate, and runtime GC pauses. |
| `#fusion_suggestions` | `[{start:, count:, labels:, batch:, elements:, bytes:, time_us:, source:}, ...]` for consecutive element-wise dispatches in one batch on same-sized arrays sharing a buffer that `GPU.fuse` could combine. |
| `#measured_bandwidth` | The cached device bandwidth in GB/s at the time the profile ended, or `nil`. |
| `#counters` | Snapshot of `GPU.counters` at the time the profile ended. |
| `#waits` | `[{reason:, batch:, dispatches:, time_us:, gpu_us:}, ...]`, one for each batch. |
| `#transfers` | `[{bytes:, time_us:}, ...]`, one for each mapping. |
| `#clock` | `:gpu` (timestamp queries) or `:cpu`: which kind of time the dispatches have. |
| `#time_us` | How long the block took. |

What is recorded:

- **A dispatch** is named by the label its gem gave `gpu_rt_dispatch` (`"scale"`, `"adds"`, `"kernel"`, ...), or else its pipeline's label. The profiler also records:
  - **Source line** (`:source`): in mruby, the Ruby `file:line` that issued the dispatch, read from mruby's call stack (skipping `gpu_runtime.rb` and `mrblib/gpu_*.rb` wrapper frames when a caller exists; `nil` when debug info is absent). In Spinel, `:source` is `nil` because Spinel compiles to native code without mruby's call-info debug stack.
  - **Bytes and bandwidth** (`:bytes`, `:bandwidth_gb_s`, `:bandwidth_ratio`): `:bytes` is the sum of the logical sizes of distinct buffers (storage and uniform) bound to the dispatch, because Vulkan descriptors do not distinguish read-only from read-write access. Effective bandwidth is `bytes / ns` (SI GB/s), or `nil` when bytes or duration is 0. `:bandwidth_ratio` divides that by `GPU.measured_bandwidth` when measured, and is `nil` otherwise.
- **Fusion suggestions** (`#fusion_suggestions`) find runs of two or more consecutive dispatches in the same batch whose storage buffers share a positive element count and identical workgroup dimensions, where each adjacent pair shares a storage buffer and the labels are not already fused (`"fuse"`) or known non-element-wise ops (`"sum"`, `"sum_int"`, `"dot"`, `"reduce"`, `"cmag"`, `"matmul"`, `"conv"`, `"transpose"`, `"sort"`, `"scan"`, `"hist"`, `"histogram"`, or `"fft_*"`, `"sum_*"`, `"reduce_*"`).
- **Roofline classification** (`#roofline`, dispatch `:bottleneck` and `:hint`) requires a measured device copy bandwidth from `GPU.measure_bandwidth` (or `GPU.profile(bandwidth: true)`) so no peak bandwidth is ever fabricated. Each executed dispatch is classified as `:memory_bound` (`>= 50%` of measured copy bandwidth), `:launch_bound` (`<= 64 KiB` or `<= 20 µs` with `< 25%` bandwidth ratio), or `:compute_bound` (larger/longer dispatches below 50% bandwidth), paired with a concrete hint.
- **Memory & GC spike diagnostics** (`#memory`) record buffer allocations (with Ruby `file:line` allocation sites in mruby), pool hits vs misses, buffer frees, peak live and total (`live + pool`) bytes during the block, and runtime GC pauses (`:threshold` and `:oom_retry` with start time, duration, and bytes freed), surfacing automatic warnings for GC spikes, low pool hit rates, and `:memory` early batch flushes.
- **Standalone HTML report** (`#html`, `#write_html(path)`) generates a single offline HTML5 file with inline CSS, SVG charts, and interactive tooltips—no CDN or external tools required.
- **Snapshots & diff comparison** (`#to_json`, `#write_json`, `GPU::Profile.from_json`, `GPU::Profile.load_json`, `GPU::Profile.diff`) let you save profiles from separate runs or different devices (e.g. Raspberry Pi 5 vs Mac, or before/after `GPU.fuse`) and diff wall time, GPU time, percentage change, speedup, aligned operations, aligned Ruby source lines, waits, and memory/pool/GC counters directly.
- **Hardware performance counters** (`GPU.counters`, `#counters`) query Vulkan's `VK_KHR_performance_query` extension honestly via `vkGetPhysicalDeviceFeatures2` and `vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR`. On devices without it (such as lavapipe and MoltenVK), `:supported` is `false` with `:reason` explaining why and `:counters` empty. Where supported, counter metadata (`:index`, `:name`, `:category`, `:description`, `:unit`, `:scope`, `:storage`) is enumerated; per-dispatch counter sampling is not enabled (`:sampling` is always `false`). Because lavapipe and MoltenVK do not expose `VK_KHR_performance_query`, the counter-enumeration path could not be exercised on real hardware counters here.
- **A wait** is the host ending a batch, submitting it and waiting for its fence. Its reason says why the batch ran then: `:sync` (`GPU.sync`, `gpu_rt_sync`), `:buffer` (a buffer the batch uses was mapped or synced, as by `to_a`), `:descriptor_sets` or `:push_constants` (the batch was full), `:eager` (`GPU.sync_mode = :eager`), `:sync_mode` (setting `:eager`), `:profile` (the end of a block) or `:memory` (a GC that the runtime started freed buffers that the batch uses; see [Memory and the GC](#memory-and-the-gc)). There is also `:timestamp_queries`, for a batch with more dispatches than the profiler has queries, which the descriptor sets do not allow today. `gpu_us` is how long the GPU was busy with it, when there are timestamps.
- **A transfer** is one mapping of a buffer, from `gpu_rt_buffer_map` to `gpu_rt_buffer_unmap`. Every read and write of narray goes through one. Its bytes are the buffer's size, and its time starts after the wait the mapping may cause, which is a wait of its own.

### The trace

`#write_trace` writes the Trace Event Format's JSON object form, which [Perfetto](https://ui.perfetto.dev) and `chrome://tracing` open. Times are microseconds from the start of the block. One process has three tracks:

| Track | Slices |
|---|---|
| host | the block (`GPU.profile`), the recording of each dispatch (`record scale`), each transfer (`map`) |
| wait | each wait for a batch, named by its reason (`wait (buffer)`) |
| GPU | each dispatch, named by its label, with `source`, `bytes`, `bandwidth_gb_s`, `bandwidth_ratio`, and `fusion_group` (when part of a fusion suggestion) in `args` |

`otherData` carries device metadata, `measured_bandwidth_gb_s`, `measured_bandwidth_clock`, `fusion_suggestions`, and `performance_counters`.

### How the time is measured

- **Timestamps.** Where the compute queue has timestamp queries (`GPU.info[:features][:timestamp_query]`), a batch recorded inside a profile writes one timestamp before its first dispatch and one after each dispatch (`BOTTOM_OF_PIPE`). A dispatch's time runs from the timestamp before it to its own, so it includes the barrier between it and the dispatch before. Ticks are masked to the queue's `timestampValidBits`, counted from the batch's first timestamp so that one wrap-around does no harm, and turned into nanoseconds with `timestampPeriod`.
- **Without timestamps** (`timestampValidBits` is 0), or with `timestamps: false`, the host can only time a whole batch, from the end of recording to the fence. Each dispatch of the batch gets an equal share of that. `#clock` is then `:cpu`, and the table and the trace say so.
- **The query pool** has `GPU_MAX_DESC_SETS + 2` (258) queries. It is created by the first profile that uses timestamps and kept until the device is torn down. A batch recorded inside a profile resets the whole pool as its first command. A batch holds at most 256 dispatches, because each takes a descriptor set, so it never needs more queries than the pool has; the runtime checks that anyway, and would end the batch early as it does for the other budgets.
- **Two clocks.** GPU time is not host time, and the offset between them is not measured. The dispatches of a batch keep the durations and gaps their timestamps give, and the batch as a whole is placed on the host's time axis so that it ends when the host's wait for it ended. It is moved later if that would put it before the submit, or over the batch before it. Timestamps that say the GPU was busy for more than twice as long as the host waited (plus 1 ms) cannot be right, and that batch is shown with CPU-side time instead.
- **KosmicKrisp**, Mesa's Vulkan driver on Metal, writes timestamps that cannot be used. This was seen with Mesa 26.3.0-devel, as the Android Emulator 37.3.10 ships it, on an Apple M6, both in the emulator with `-gpu host` and on the Mac with `VK_DRIVER_FILES`.
  - In a command buffer, the first four timestamps carry the same tick, whatever ran between them. A batch of one to three dispatches therefore gets a GPU time of 0.0.
  - From the fifth timestamp on, the value is 0, and the query still says it is available ([mesa#16668](https://gitlab.freedesktop.org/mesa/mesa/-/issues/16668)). A batch of four or more dispatches writes five or more timestamps, so its last one is 0. Taken from the first in unsigned 64-bit arithmetic (`timestampValidBits` is 64), that puts the batch's end nearly 2^64 ticks after its start. The check above then shows that batch with CPU-side time, and its wait has `gpu_us: nil`.
  - Three of the profiler's tests fail on KosmicKrisp for this reason. MoltenVK on the same Mac gives timestamps that increase.
- **Host time** is `CLOCK_MONOTONIC` (`CLOCK_MONOTONIC_RAW` on macOS, whose `CLOCK_MONOTONIC` counts whole microseconds).

### Blocks

- `GPU.profile` first runs whatever was recorded before it, without recording that, so every batch it sees holds only its own dispatches. When the block ends, its dispatches that still wait run (a wait with the reason `:profile`), so each has its time.
- A profile inside another records into both: the inner one gets what happened during its block, and the outer one all of its own block, the inner one's included. The inner one uses the outer one's kind of time; asking it for another raises `ArgumentError`.
- An exception in the block ends the profile and goes on, with its class unchanged; nothing is returned. `break` ends it too.
- `GPU.profile` starts the device, like any GPU operation, even when its block does no GPU work.
- A `GPU::Profile` is a copy: it does not change after its block, and outlives the device.

### Overhead

With no profile running, the runtime tests one flag at each place it would record something: no clock is read, nothing is allocated, and no command is added to the batch. Inside a profile, each dispatch adds a timestamp write, and each batch a query-pool reset and one `vkGetQueryPoolResults`.

Timestamps may make the wait longer, but on the devices measured so far the difference is small next to the spread between runs. On a Raspberry Pi 5 with V3D (Mesa V3DV), six runs each of a 4M-element `(a * 2 + 1 - 3 + 4).head(8)`, on two days, waited 37.0 ms on average with timestamps and 36.0 ms without, while single runs ranged from 30 to 42 ms. On llvmpipe, three runs each waited about 8.5 ms (18%) longer with timestamps. To see what timestamps cost on a device, run the block several times with and without `timestamps: false`.

## Memory and the GC

A buffer's memory is freed when the GC collects the Ruby object that owns it. The GC of mruby 3.4.0, 4.0.0 and 4.1.x counts objects, not device memory: an array of a million floats is one small object to it. So it runs rarely, and buffers that nothing reaches any more pile up. (mruby `master`, after 4.1.1, can count what the buffers hold, too: see [mruby master (after 4.1.1)](#mruby-master-after-411-its-own-gc-counts-the-buffers).) The runtime therefore starts the GC itself, and a loop like this one needs no `GC.start`:

```ruby
a = GPU::SFloat.new(1 << 20).seq
loop { (a * 2 + 1 - 3 + 4).head(8) }   # four temporaries of 4 MB in each round
```

On a Raspberry Pi 5 with 2 GB (V3D, a heap of 987 MiB), this loop used to raise `GPU::OutOfMemoryError` after 60 to 80 rounds. Now the buffers hold at most 132 MiB however long it runs.

The runtime starts a full GC in two places, both when a buffer is created:

1. **Early, by a threshold.** When the memory of the buffers would grow by more than the threshold, the GC runs first. The growth is counted from what the buffers held after the last GC that the runtime started, or from the least they have held since then. So the runtime does not need to know when mruby runs a GC of its own: the buffers which that GC frees lower the count. Unreachable buffers never hold much more than the threshold.
2. **When an allocation fails.** When the device, or the host, has no memory for a buffer, the GC runs and the allocation is tried once more. `GPU::OutOfMemoryError` is raised only if that fails too. This covers what the threshold does not see: memory that other programs hold, what a small buffer costs the device beyond its size, and the number of allocations a device allows (`maxMemoryAllocationCount`), which neither rule counts.

- **The threshold** is an eighth of the heap that buffers come from, and at most 256 MiB. The heap is the device's (`VkPhysicalDeviceMemoryProperties`), or its budget where the device has `VK_EXT_memory_budget` and reports a smaller one. The budget is read once, when the device starts. On the Raspberry Pi 5 above the threshold is 123 MiB, and on a Mac with 32 GB it is 256 MiB.
- **Large arrays.** When a new buffer is larger than a quarter of the threshold, the threshold counts as four times that buffer for this creation, and at most as half the heap. So at most one creation in four starts a GC, however large the arrays are. Without this, arrays larger than half the threshold (62 MiB on the Pi, a 4096x4096 float32 image) would start a full GC at every creation.
- **The batch.** A buffer that a recorded dispatch still uses is not freed when the GC collects it, but after the batch has run. After a failed allocation, the runtime therefore runs the batch if any such buffer waits. After an early GC, it runs the batch only when the buffers that wait hold a threshold's worth: the temporaries of the expression being evaluated are usually among them, and running the batch for those few would cut every batch short. What still waits is freed at the next sync point. `GPU.profile` shows a batch run for this reason as a wait with the reason `:memory`. It is one more early sync point, like a full batch. The profile does not show the host time of the GC itself.
- **What the GC frees** is what nothing reaches, as always. In a gem's C code, the objects made since the function was called are in mruby's GC arena, the arguments and `self` are on the VM stack, and a buffer that is not wrapped yet is not a GC object. So `gpu_rt_buffer_create` frees nothing that its caller still uses, as long as the caller keeps the object of each buffer reachable, which `gpu_rt_buffer_get` already asks for. A gem that restores the GC arena itself must keep its buffers reachable some other way. The GC runs between two allocations, never during one.
- **The stress switch.** With the environment variable `GPU_CORE_GC_STRESS=1`, a full GC also runs before every creation of a buffer, in both forms. A gem, or a binding for Spinel, that leaves the object of a buffer in use unreachable then frees that buffer at once, and its tests fail every time instead of once in many runs. Two more rules make such a buffer fail where it is used. Without them, the creation that freed it would hand its host record and its device buffer straight to the new buffer, and the old handle would read the new buffer without an error:
  - **What this GC frees goes back to the device, not to the pool.** So the creation that ran the GC cannot take the device buffer that the GC has just freed. A buffer that the pending batch still uses goes to the device after the batch has run. What the program frees itself, with a GC of its own (`GC.start`, or one that mruby or Spinel starts) or by releasing a buffer, goes to the pool as it does without the switch.
  - **Freed records are kept.** The host record behind a buffer's handle is not freed: it is filled with a fixed pattern and kept until the device shuts down. A handle used after its buffer was freed then reads a size, a shape and a dtype that no buffer has, never those of a newer buffer. A map with it, or a dispatch that binds it, raises `GPU::Error`, and the message says that the buffer has already been freed. Releasing it a second time ends the program. Each buffer freed while the switch is on costs about 170 bytes of host memory until then (the record, 160 bytes on a 64-bit host, and a pointer to it).
  - These GCs are not counted in `GPU.memory[:gc_runs]`. But they free buffers sooner, and what they free never reaches the pool, so the counts of the runtime's GCs and of the pool are not what they are without the switch. In this gem's tests, the retry test creates 50 buffers that nothing holds under a limit of 8: without the switch, the GCs that the limit starts free them into the pool, and 42 of the 50 come from there. With the switch, the GC before each creation frees the buffer before it and gives it to the device, so the limit is never reached, nothing enters the pool, and none come from it.
  - The variable is read when the device starts. CI runs this gem's tests once with it.
- **`GC.disable`** also stops the GCs that the runtime starts, and so does a block of `ObjectSpace.each_object` while it runs. No GC is counted then. A failed allocation still runs the batch if freed buffers wait for it, is tried once more, and then raises.
- **The cost** is one full GC for each threshold's worth of new buffers, or one for every four buffers when they are large. In the loop above that is one GC in about 8 rounds on the Raspberry Pi 5, and one in 16 on the Mac. A full GC of that small program takes about 0.03 ms on the Pi and under 0.01 ms on the Mac, against 55 ms and 0.7 ms for a round, so the loop is not measurably slower than with `GC.start` written by hand. The GC's time grows with the number of Ruby objects that are alive, not with the bytes of the buffers. With the threshold turned off (`GPU.gc_threshold = 0`) the loop still runs on the Pi, by the second rule alone, but it fills the heap each time and is three times slower.

### mruby master (after 4.1.1): its own GC counts the buffers

mruby's `master` branch (after 4.1.1; not included in released 3.4.0, 4.0.0 or 4.1.x) has `mrb_gc_adjust_memory_usage()` ([mruby/mruby#8132](https://github.com/mruby/mruby/pull/8132)): a gem says how many bytes its objects hold outside mruby's heap, and mruby's own GC runs by that number too. The runtime uses the function where mruby has it. `mrbgem.rake` looks for it in the headers of the mruby that is being built, so there is nothing to set, and nothing to do in a gem that uses the runtime: every buffer is created and released in the core, also those of the other GPU gems. (A gem that reported its GPU buffers itself would count them twice.) With mruby 3.4.0, 4.0.0 and 4.1.x this code is not compiled, and everything above is as it was.

- **What is counted.** The bytes that were asked for when a buffer is created, from just before that until the GC frees its object or C code releases it. It makes no difference whether the memory comes from the device or from [the pool](#the-buffer-pool). The buffers in the pool are not counted, and neither is a freed buffer that waits for its batch: no GC could free those. When a buffer cannot be created, its bytes are taken back before the exception is raised.
- **When mruby's GC runs then.** A minor GC for every `GC.malloc_threshold` bytes (16 MiB unless the program sets it; what mruby allocates for itself counts too), and a full GC when the buffers hold four times that, or twice what they held after the last full GC if that is more. With very many Ruby objects alive, it is up to 16 times instead of four.
- **What that does.** On an Apple M6, the buffers of the loop above hold at most 268 MiB with mruby 4.0.0, where the runtime's early GC frees them. With mruby `a0ecb7d` of 2026-12-26 they hold at most 60 MiB: mruby's own GC frees them, and the runtime starts none. Smaller arrays need less: 1,200 temporaries of 256 KiB, 300 MiB together, hold at most 16 MiB at a time, and 1 MiB with `GC.malloc_threshold = 1 << 20`. All of these are the same with the runtime's early GC turned off (`GPU.gc_threshold = 0`), but for mruby 4.0.0, where the loop above then holds 2 GB.
- **The runtime's two rules stay,** as a backstop. mruby is told first, so its GC frees what it can, and the runtime then looks at what is left. The rules cover what mruby's GC cannot know: that the device has no memory left, and that freed buffers wait for the batch, which only the runtime can run. They also cover a program that sets `GC.malloc_threshold = 0`, which stops mruby's GC from running by bytes.
- **In the numbers.** `GPU.memory[:gc_runs]` and `GPU.profile` report the GCs that the runtime starts, not mruby's own. So `:gc_runs` can stay 0 while mruby's GC keeps the buffers few.
- **`GC.disable`** stops these GCs too. The buffers are counted all the same, and the next one after `GC.enable` can start the GC.

### The buffer pool

Creating a device buffer and freeing one are calls into the kernel. A program that makes a new array for every result pays for both each time, and a GC that frees some hundreds of buffers at once holds the program up while it does. So a freed buffer is not given back to the device while the pool has room for it: it waits there, with its memory, and the next buffer of the same size and usage takes it.

- **What matches.** The size in bytes, rounded up to whole 32-bit words, and the usage (storage, uniform or both). The dtype and the shape do not matter. A loop that computes the same expression in every round finds every buffer it needs in the pool, once the GC has run for the first time.
- **The contents** of a buffer from the pool are what its last owner left. The contents of a new buffer were never defined; a gem must write a buffer before it reads it.
- **The GC runs when it did before.** `:bytes` counts the buffers in use, and a buffer from the pool makes it grow like a new one. The pool only changes where the freed buffers go.
- **The pool is bounded twice.** Its buffers hold at most `GPU.memory[:pool_limit]` bytes, and there are at most 4096 of them. Against the limit a buffer counts its memory, and at least 4096 bytes, because the device gives a buffer whole pages. The default limit is the GC threshold in force (the default threshold when the early GC is off), so the pool has room for what the buffers may grow by between two GCs; `GPU.pool_limit=` sets another.
- **A freed buffer that does not fit** in the pool is given back to the device at once, in the GC's finalizer, as every buffer was before the pool. So is every buffer when the pool is off, and a buffer that is larger than the limit. A GC that frees more than the pool has room for therefore still calls the device once for each buffer beyond it.
- **Sizes that are no longer used.** A buffer that has waited through two GCs of the runtime, or through 8192 creations of buffers, without being taken is given back: at most two such buffers at each creation, the oldest first, so that these calls are spread out. Until then, old buffers of sizes that are no longer asked for can keep newer ones out of a full pool.
- **When memory runs out,** the pool is emptied first and the allocation is tried again, with no GC. If it fails with an empty pool, the GC runs as described above; the buffers it frees go to the pool, and the next attempt takes one of them, or empties the pool and tries again. If freed buffers still wait for their batch then, the batch is run for them before `GPU::OutOfMemoryError` is raised. (Before, a creation that had started an early GC and then found no memory raised without running the batch.)
- **`GPU.memory_limit`** counts the buffers in use and those in the pool together, like the device. Setting it empties the pool.
- A buffer that a recorded dispatch still uses goes to the pool after its batch has run. If the wait for the batch fails, the runtime waits for the queue instead, and if that fails too, the buffers of the batch are given back to the device and not to the pool.
- A buffer that was freed while it was mapped (a function raised between map and unmap) is unmapped in the finalizer.
- `GPU.pool_limit = 0` turns the pool off: every buffer is then created by the device and given back to it, as before the pool.

What it does for a frame of [Example 1](https://github.com/yujiteshima/mruby-gpu-examples) on a Raspberry Pi 5 (V3D, mruby 4.0.0), which makes 12 buffers, 4.3 MB together:

| | Without the pool | With the pool |
|---|---|---|
| A frame, median of the wall time (five runs of 600 frames each, taking turns) | 31.7 to 31.9 ms | 29.1 to 29.4 ms |
| A frame, mean of the wall time | 32.2 to 32.8 ms | 29.5 to 30.4 ms |
| CPU time of a frame, mean (stack samples of 2000 frames) | 27.6 ms | 24.0 ms |
| of which creating buffers, in the kernel | 2.89 ms | 0.04 ms |
| of which freeing buffers, in the kernel | 1.27 ms | none sampled |
| Frames with 32 to 45 ms more CPU time in a step that creates a buffer (three runs of 2000 frames) | 49, 47 and 50: one frame in 41 | none |
| Buffers that the device created, of 24,002 in 2000 frames | 24,002 | 363 |
| The most device memory held | 131.7 MB | 131.7 MB |

Without the pool, a GC freed some hundreds of buffers at once, each with a call into the kernel, and the frame in which that happened took about 40 ms longer. Most of those GCs were mruby's own: the runtime started 6 in 2000 frames. With the pool a GC only moves the buffers to the pool. The slowest frames of a run are not faster, though. They are blocked while the example writes its PNG file, with the usual CPU time, with and without the pool: single frames of 100 to 320 ms without it, and with it also bursts of 10 to 20 frames of 125 to 520 ms each, and single frames of more than a second. The cause is the SD card, not the pool: `write_png` truncates the file, and ext4 makes the truncation wait until the previous frame's PNG has been written to the card. In runs that took turns in ABBA order, 19 frames took more than 100 ms with the pool and 22 without it, in 13,991 frames each. The runs above took turns ABAB, with the pool first in each pair ([mruby-gpu-examples#11](https://github.com/yujiteshima/mruby-gpu-examples/issues/11)).

`GPU.memory` reports what the buffers hold and what the runtime did. This is Example 1 on the Raspberry Pi 5 after 600 frames:

```ruby
GPU.memory
# => {bytes: 22195968, buffers: 64, peak_bytes: 131164928, heap_bytes: 1035454464,
#     gc_threshold: 129431808, gc_runs: 1, gc_retries: 0, limit: nil,
#     pool_bytes: 107432448, pool_buffers: 304, pool_limit: 129431808, pool_hits: 6832, pool_misses: 370}
```

| Key | |
|---|---|
| `:bytes` | Device memory the buffers in use hold now: the sizes the runtime asked the device for, which can be less than what the device uses (4 bytes for an array of one float on MoltenVK, where the device uses a page). It includes buffers that the GC has collected and that wait for their batch. It does not include the pool: the device has given the runtime `:bytes` + `:pool_bytes`. |
| `:buffers` | How many buffers that is. |
| `:peak_bytes` | The most `:bytes` + `:pool_bytes` has been. |
| `:heap_bytes` | The heap, or its budget, that the default threshold comes from. |
| `:gc_threshold` | The threshold in bytes; 0 when the early GC is off. |
| `:gc_runs` | GCs that the runtime has started. One that could not run, because the GC was disabled, is not counted. |
| `:gc_retries` | Of those, the ones after an allocation failed. |
| `:limit` | `GPU.memory_limit`, or `nil`. |
| `:pool_bytes` | Device memory of the freed buffers that wait in the pool, counted like `:bytes`. |
| `:pool_buffers` | How many buffers that is; at most 4096. |
| `:pool_limit` | The most the pool keeps, with each buffer counted as at least 4096 bytes; 0 when the pool is off. |
| `:pool_hits` | Buffers that were taken from the pool. |
| `:pool_misses` | Buffers that the device created. Each buffer is one or the other; a creation that fails is neither. |

| | |
|---|---|
| `GPU.gc_threshold = bytes` | Sets the threshold. `0` turns the early GC off, so the runtime starts the GC only when an allocation fails. `nil` is the default again. It does not change when mruby's own GC runs; that is `GC.malloc_threshold=`, on [mruby master (after 4.1.1)](#mruby-master-after-411-its-own-gc-counts-the-buffers). |
| `GPU.memory_limit = bytes` | The most memory the buffers may hold, those in the pool included. A buffer beyond it is refused as if the device had no memory left: the pool is emptied, then the GC runs, the allocation is tried again, and `GPU::OutOfMemoryError` is raised if the buffer still does not fit. `nil`, the default, is no limit. Setting it empties the pool. |
| `GPU.pool_limit = bytes` | The most memory that freed buffers may hold in the pool. `0` turns the pool off. `nil` is the default again: the threshold. A pool that holds more than the new limit gives its oldest buffers back at once. |

`GPU.memory` starts the device, like `GPU.info`. The three setters do not. `GPU.memory_limit` is how the tests reach the out-of-memory path on machines with plenty of memory, and it lets a program run on a large machine within the memory of a small one.

## Depending on it

mruby-gpu-narray, mruby-gpu-kernel, mruby-gpu-image and mruby-gpu-camera build on this gem. It is on mgem-list (see [`docs/mgem-list.md`](docs/mgem-list.md)), so such a gem names it in its `mrbgem.rake`, and mruby finds the repository and the branch there:

```ruby
spec.add_dependency 'mruby-gpu-runtime'
```

To build on a fork or on another branch, name both:

```ruby
spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'
```

Always give the branch in that form. Without it, mruby clones `master`, which this repository does not have, and the build stops.

mruby reads this line only when the build configuration does not list mruby-gpu-runtime itself. A build that lists it by path never fetches it, so a wrong line goes unnoticed there. Check the line once with a build configuration that leaves mruby-gpu-runtime out, as mruby-gpu-narray's CI does.

## Writing a gem on the C API

A GPU gem includes one header, `<gpu_runtime.h>`, and never calls Vulkan itself. The header starts with a complete example and the conventions; this is the outline.

| | |
|---|---|
| Version | `GPU_RT_API_VERSION`, `gpu_rt_require(mrb, major, minor)` |
| Context (`gpu_rt_context`) | `gpu_rt_context_get`, `gpu_rt_context_ready`, `gpu_rt_context_info`, `gpu_rt_context_has_feature`, `gpu_rt_context_limits` |
| Buffers (`gpu_rt_buffer`) | `gpu_rt_buffer_create`, `gpu_rt_buffer_wrap`, `gpu_rt_buffer_release`, `gpu_rt_buffer_get`, `gpu_rt_buffer_check`, `gpu_rt_buffer_size`, `gpu_rt_buffer_map`, `gpu_rt_buffer_unmap`, `gpu_rt_buffer_dtype`, `gpu_rt_buffer_ndim`, `gpu_rt_buffer_shape`, `gpu_rt_buffer_count`, `gpu_rt_dtype_size`, `gpu_rt_dtype_name` |
| Pipelines (`gpu_rt_pipeline`) | `gpu_rt_pipeline_create`, `gpu_rt_pipeline_release`, `gpu_rt_pipeline_count` |
| Dispatch | `gpu_rt_dispatch` |
| Sync | `gpu_rt_sync`, `gpu_rt_buffer_sync`, `gpu_rt_pending` |
| Errors | `gpu_rt_error_kind`, `gpu_rt_error_class` |
| A gem with a core | `gpu_mrb_raise_last`, `gpu_mrb_collect_for` |

- `gpu_rt_context_get(mrb)` starts Vulkan the first time it is called, so a program that never uses the GPU never pays for it. The device is chosen there, as [Devices and features](#devices-and-features) describes; a gem does not choose it.
- `gpu_rt_context_info` fills a `gpu_rt_device_info` with what `GPU.info` reports, including the device's index and its `gpu_rt_device_type`. `gpu_rt_context_has_feature` answers for one `gpu_rt_feature`.
- A buffer is created with a size in bytes and a usage, and wrapped as a Ruby object at once, so that the GC frees it. `gpu_rt_buffer_create` may run the GC, and then the batch; see [Memory and the GC](#memory-and-the-gc). `gpu_rt_buffer_get` reads the buffer of a `GPU::NArray` that Ruby passes in.
- A buffer records a dtype (`float32`, `uint8`, `uint16` or `int32`) and a shape of up to `GPU_RT_MAX_DIMS` (4) dimensions. A description that names neither is one-dimensional float32, with the element count taken from the size. A description with a shape needs no size. A size that disagrees with the shape, or is not a whole number of elements, raises `ArgumentError`. The runtime does not convert or check elements; the gem reads the dtype and shape of a buffer and decides what to do.
- A pipeline is created from SPIR-V bytes and a layout described by value: `{ .storage_buffers = 2, .push_constant_size = 4 }`, or with `.uniform_buffers = 1` for a shader that also reads a uniform buffer. The storage buffers take bindings 0, 1, ... of set 0 and the uniform buffers the bindings after them. The runtime does not read the SPIR-V, so the description has to match the shader.
- Creating a pipeline that already exists, with the same SPIR-V and the same layout, returns another handle to it and compiles nothing. Each handle is released once.
- A buffer and a pipeline belong to the device they were created on. When a program closes an `mrb_state`, the runtime shuts the device down for the other states too, and their next GPU operation starts it again. What they created before is gone then: `gpu_rt_buffer_map`, `gpu_rt_buffer_sync` and `gpu_rt_dispatch` refuse it with a `GPU::Error` that says it `was created before the last gpu_core_shutdown()`. The size, the shape and the dtype of such a buffer can still be read. Releasing a buffer or a pipeline is safe at any time, and the GC does it as usual.
- `gpu_rt_dispatch` records a dispatch, with a label that names the operation, into the batch that all GPU gems share. Nothing runs until a result is needed: `gpu_rt_buffer_map` waits for the dispatches that touch that buffer, and `gpu_rt_sync` for all of them.
- Every function takes `mrb` first and raises a Ruby exception when it fails: `GPU::Error` or a subclass for a failure of the device, the driver or a shader, and `ArgumentError` or `TypeError` for a mistake in the call. See [Errors](#errors).
- A gem in two forms, for mruby and for [Spinel](#the-spinel-form), keeps its operations in a core of plain C that calls the runtime's core, `<gpu_core.h>` ([The core](#the-core)), and reports a failure as a value. Its binding for mruby raises that failure with `gpu_mrb_raise_last(mrb)`, which gives the class and the message that a `gpu_rt_` function gives for it, and calls `gpu_mrb_collect_for(mrb)` before a call of its core that may create a buffer, so that the GCs the runtime starts for device memory run on that state, and [mruby master (after 4.1.1)](#mruby-master-after-411-its-own-gc-counts-the-buffers) counts the buffer for it. A gem written on the `gpu_rt_` functions alone needs neither. They came in API version 0.1: a new minor number would have stopped every gem that asks for 0.1, and they change nothing for those gems.
- `gpu_rt_require(mrb, 0, 1)` in the gem's init function stops the gem with a message that names both versions and the calling source file when the runtime provides another API version. Where the compiler has `__FILE_NAME__` (clang 9 and later, GCC 12 and later), the message names only the file, for example `gpu_narray.c`, so the path of the gem's source tree is not built into the binary. With an older compiler it names the full path the file was compiled from.

In `mrbgem.rake` the gem needs only the dependency. The include path and the Vulkan loader come with it:

```ruby
spec.add_dependency 'mruby-gpu-runtime'
```

[`test/capi`](test/capi) is a small gem written this way, with its shaders embedded as SPIR-V, as the next section describes.

## Shaders in a GPU gem

A gem's own compute shaders are built into the binary as SPIR-V. The program then reads no shader file when it runs, and the binary still works after it is moved to another directory. The SPIR-V is committed as C headers, one for each shader, so building the gem needs no glslang. [`test/capi`](test/capi) works this way, with its headers directly in `src/`.

| | |
|---|---|
| Source | `shader/<name>.comp`, in GLSL |
| Header | `src/shader/<name>_spv.h`, written by `glslangValidator -V --vn <array> <name>.comp -o <header>` |
| Writing the headers again | `make -C shader`, with glslang 16.6.0 |
| Check | the `Check the SPIR-V` job of the [CI template](docs/ci-template.md) |

1. Keep the GLSL sources in `shader/`, with a Makefile there that writes one header for each `.comp`:

   ```make
   # After editing a shader: make -C shader, with glslang 16.6.0, the
   # GLSLANG_VERSION of .github/workflows/ci.yml. Commit the headers.
   GLSLANG ?= glslangValidator

   all: $(patsubst %.comp,../src/shader/%_spv.h,$(wildcard *.comp))

   ../src/shader/%_spv.h: %.comp
   	@mkdir -p $(@D)
   	$(GLSLANG) -V --vn mygem_$*_spv $< -o $@

   .PHONY: all
   ```

2. Commit the headers. One source file in `src/` includes them by a relative path, and creates the pipelines from the arrays:

   ```c
   #include "shader/add_spv.h"   /* const uint32_t mygem_add_spv[] */

   gpu_rt_pipeline *add = gpu_rt_pipeline_create(mrb, ctx, mygem_add_spv, sizeof(mygem_add_spv),
                                                 &layout, "add", NULL);
   ```

3. In the gem's copy of the CI template, set `SPIRV_FILES: src/shader/*_spv.h` and `SHADER_BUILD: make -C shader`.

- `mrbgem.rake` needs no line for this: no include path, no extra source and no build step. mruby compiles `src/*.c`, and `#include "..."` looks in the directory of the including file first. The build does not run glslang, even when it is installed, and writes nothing into the gem's source tree.
- After editing a `.comp`, run `make -C shader`, and commit the `.comp` and its header together. Until then, the build keeps using the old header.
- Name each array after the gem (`--vn mygem_add_spv`). The arrays have external linkage: two gems with a shader of the same name would not link into one mruby if their arrays had the same name. Include each header in one source file only, since it defines the array. (`test/capi` uses short names, because it is a test gem.)
- Use glslang 16.6.0. `glslangValidator --version` prints `Glslang Version: 11:16.6.0`. glslang writes its version into the first line of every header, and another version may also compile a shader differently, so the CI makes the headers again with exactly this version and fails on any difference. Khronos publishes builds for Linux, macOS and Windows with the [16.6.0 release](https://github.com/KhronosGroup/glslang/releases/tag/16.6.0). Ubuntu 24.04's `glslang-tools` is 15.1.0, so it will not do.
- To move to another glslang version, change `GLSLANG_VERSION` and `GLSLANG_SHA256` in `.github/workflows/ci.yml`, run `make -C shader` with that version, and commit the workflow and every header in one commit.

## Errors

The runtime defines the exception classes of every GPU gem:

```
StandardError
├── GPU::Error                 anything the GPU side does wrong
│   ├── GPU::DeviceError       no usable device, initialisation failed, device lost
│   ├── GPU::OutOfMemoryError  host or device memory, or another resource, ran out
│   ├── GPU::UnsupportedError  the device lacks an extension, a feature or a format
│   └── GPU::CompileError      a shader could not be made into a pipeline
└── ArgumentError
    └── GPU::ShapeError        arrays whose sizes or shapes do not fit the operation
```

```ruby
begin
  result = (a + b).to_a
rescue GPU::OutOfMemoryError
  # free some arrays and try again
rescue GPU::Error => e
  # the device, the driver or a shader failed
end
```

- `rescue GPU::Error` catches every failure of the device, the driver or a shader. They were `RuntimeError` before, so `rescue RuntimeError` no longer catches them; `rescue StandardError` and a bare `rescue` still do.
- A mistake in the call stays an `ArgumentError` or a `TypeError`, and is not a `GPU::Error`. `GPU::ShapeError` is the `ArgumentError` for arrays that do not fit each other or the operation, so code that rescues `ArgumentError` keeps working.
- A message names the operation, the Vulkan call and the `VkResult`, for example `creating a buffer of 1125899906842624 bytes: vkAllocateMemory failed: out of device memory (VkResult -2)`. The message of a failed dispatch starts with the dispatch's label, and a dispatch that does not fit its pipeline names the binding.

The class of a failed Vulkan call comes from its `VkResult`:

| `VkResult` | Class |
|---|---|
| `VK_ERROR_OUT_OF_HOST_MEMORY` (-1), `VK_ERROR_OUT_OF_DEVICE_MEMORY` (-2), `VK_ERROR_MEMORY_MAP_FAILED` (-5), `VK_ERROR_TOO_MANY_OBJECTS` (-10), `VK_ERROR_FRAGMENTED_POOL` (-12), `VK_ERROR_OUT_OF_POOL_MEMORY` (-1000069000), `VK_ERROR_FRAGMENTATION` (-1000161000) | `GPU::OutOfMemoryError` |
| `VK_ERROR_INITIALIZATION_FAILED` (-3), `VK_ERROR_DEVICE_LOST` (-4), `VK_ERROR_INCOMPATIBLE_DRIVER` (-9) | `GPU::DeviceError` |
| `VK_ERROR_LAYER_NOT_PRESENT` (-6), `VK_ERROR_EXTENSION_NOT_PRESENT` (-7), `VK_ERROR_FEATURE_NOT_PRESENT` (-8), `VK_ERROR_FORMAT_NOT_SUPPORTED` (-11) | `GPU::UnsupportedError` |
| `VK_ERROR_INVALID_SHADER_NV` (-1000012000) | `GPU::CompileError` |
| any other | `GPU::Error`; but `GPU::DeviceError` while the device is being started, and `GPU::CompileError` from `gpu_rt_pipeline_create` |

A gem raises the same classes through the C API. `gpu_rt_error_class(mrb, kind)` returns the class of a `gpu_rt_error_kind`, and the `gpu_rt_error` that `gpu_rt_pipeline_create` fills in carries the kind:

```c
mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
           "shape mismatch: %d vs %d", (int)n, (int)m);
```

## The core

The C of this gem is in two parts, so that a second form of the runtime, for [Spinel](docs/spinel.md), can share the first:

- **The core**, `src/core/`, with [`src/core/gpu_core.h`](src/core/gpu_core.h) and [`src/core/gpu_profile_core.h`](src/core/gpu_profile_core.h): the device, the buffers and their pool, the pipelines, the batch, and the profiler. It includes no mruby header. A function that fails returns `NULL` or `-1` instead of raising, and leaves the reason in a last-error record: `gpu_core_last_error_kind()` and `gpu_core_last_error_message()`, and for a Vulkan failure the operation, the reason and the `VkResult`. Host memory comes from `malloc`.
- **The binding for mruby**, `src/*.c`: the `GPU` module, the C API of `include/gpu_runtime.h`, and the mruby binding for the profiler (including call-stack source lines). Each `gpu_rt_` function calls the core, and raises the class that the core's error stands for with the core's message. A gem on the C API sees the same classes and messages as before. The messages name the `gpu_rt_` functions in both forms.

The core decides when a GC must run for device memory ([Memory and the GC](#memory-and-the-gc)). How to run one is up to the binding, through a hook (`gpu_core_set_collect`): the binding for mruby runs `mrb_full_gc`, and returns that it ran none while the GC is disabled. A second hook, `gpu_core_set_memory_adjust`, reports what each buffer holds, for a GC that counts it ([mruby master (after 4.1.1)](#mruby-master-after-411-its-own-gc-counts-the-buffers)). Only this gem's binding for mruby sets it, so it is in the core's internal header, `src/core/gpu_core_internal.h`, and not in `gpu_core.h`.

The CI builds the core alone, with gcc and clang, `-Wall -Werror` and no mruby include path, and links it with nothing but the Vulkan loader; see `Build the core alone` in [docs/ci-template.md](docs/ci-template.md). The same job runs the core's own tests on lavapipe, the C programs in `test/core/`: [`restart_test.c`](test/core/restart_test.c), over `gpu_core.h` alone, is about buffers and pipelines that outlive their device, and [`memory_adjust_test.c`](test/core/memory_adjust_test.c) about what the core reports to a GC that counts the buffers.

## The Spinel form

[Spinel](https://github.com/matz/spinel) compiles a Ruby program ahead of time into one executable. This repository is a spin package as well as an mrbgem: `spin.toml` makes it the package `gpu_runtime`, and `require "gpu_runtime"` loads [`gpu_runtime.rb`](gpu_runtime.rb), the binding for Spinel. It declares the core's functions with `ffi_func` and defines the `GPU` module over them in Ruby. spin compiles the core, `src/core/`, and never the binding for mruby. The design is in [docs/spinel.md](docs/spinel.md).

```toml
# spin.toml of an application
[dependencies]
gpu_runtime = { git = "https://github.com/yujiteshima/mruby-gpu-runtime" }
```

What each form has:

| | mruby | Spinel |
|---|---|---|
| `GPU.info`, `GPU.device_name`, `GPU.devices`, `GPU.device=` | Yes | Yes |
| `GPU.sync`, `GPU.pending`, `GPU.sync_mode`, `GPU.sync_mode=` | Yes | Yes |
| `GPU.memory`, `GPU.gc_threshold=`, `GPU.memory_limit=`, `GPU.pool_limit=` | Yes | Yes |
| `GPU::Error` and its subclasses | Yes | Yes: the same classes, the same messages |
| Buffers and pipelines, for the other gems | The C API, `include/gpu_runtime.h` | `GPU::Native`, the core's functions, and `GPU.raise_last` |
| A GC for device memory ([Memory and the GC](#memory-and-the-gc)) | `mrb_full_gc` | `GC.start`, from an `ffi_callback` |
| What the buffers hold, in the count of the form's own GC | [`master` (after 4.1.1)](#mruby-master-after-411-its-own-gc-counts-the-buffers) | No: Spinel has no function for it |
| `GPU.profile`, `GPU.profiling?`, `GPU::Profile`, `GPU.benchmark`, `GPU.measure_bandwidth`, `GPU.counters` | Yes | Yes (`:source` is `nil` in Spinel; everything else matches mruby) |
| narray, kernel, image and camera | Yes | Yes: each gem has a Spinel binding over its plain-C core |

The two bindings give the same answers because the core decides everything but the Ruby objects: the messages are the core's, and each kind of error becomes the same class in both (`gpu_mrb_raise_last` in `src/gpu_api.c`, `GPU.raise_last` in `gpu_runtime.rb`). The bindings for mruby of the other gems raise with the same function, which `include/gpu_runtime.h` declares; see [Writing a gem on the C API](#writing-a-gem-on-the-c-api). One message is not the core's in either form: a `NoMemoryError`, when the host has no memory for a buffer or a pipeline handle. mruby raises the one it made when the state opened, since making another needs memory, so the core's message is lost. That object's message reads "Out of memory" until mruby's first GC and "NoMemoryError" after it (mruby 3.4.0, 4.0.0 and 4.1.x), and a program that the `mruby` command runs starts after that GC. mruby `master` (after 4.1.1) keeps "Out of memory" ([mruby/mruby#8121](https://github.com/mruby/mruby/pull/8121)). Spinel raises a `NoMemoryError` without a message, which reads "NoMemoryError". Spinel runs no final functions of gems, so the device is shut down in `at_exit`, and a buffer freed after that frees its host memory only.

For the binding of another gem, `gpu_runtime.rb` lists the rules. The one that matters most: an object whose buffer handle is passed to a core function is held in a local, in `self` or in an argument until the call returns. The core may start a GC inside the call, and the GC must not free a buffer that the call is using.

[`test/spinel/`](test/spinel/README.md) holds the programs that `spin test` runs, each with the output it must print: the `GPU` module, every kind of error, buffers, the collect hook, a handle used after its buffer was freed, buffers that outlive their device, and the largest storage buffer. CI runs them on lavapipe, x86-64 and arm64, with Spinel built at a pinned commit (`SPINEL_COMMIT`), and once more with [the stress switch](#memory-and-the-gc). The programs that use only what both forms have, the `GPU` module, every kind of error, the largest storage buffer and the profiler, run under mruby too, and must print the same bytes.

## Build and test

To build this gem on its own, add it to `build_config.rb`:

```ruby
MRuby::Build.new do |conf|
  conf.toolchain :gcc          # use :clang on macOS
  conf.gembox 'default'
  conf.gem '/path/to/mruby-gpu-runtime'
  conf.gem '/path/to/mruby-gpu-runtime/test/capi'   # test bindings for the C API
  # On macOS, point at Homebrew's Vulkan (skip on Linux/Pi, where it's standard):
  # conf.cc.include_paths     << '/opt/homebrew/include'
  # conf.linker.library_paths << '/opt/homebrew/lib'
end
```

```sh
cd /path/to/mruby && MRUBY_CONFIG=build_config.rb rake
./build/host/bin/mruby /path/to/mruby-gpu-runtime/test/runtime_test.rb   # ALL TESTS PASSED
```

CI does this with mruby 3.4.0 and 4.0.0, and with mruby's `master` branch as well: `MRUBY_MASTER` in [docs/ci-template.md](docs/ci-template.md).

To run the tests with a GC before every creation of a buffer, as CI does once, set `GPU_CORE_GC_STRESS=1` ([Memory and the GC](#memory-and-the-gc)). The script then says that it does not test the counts of the runtime's GCs.

`test/capi` gives the test script a way to call the C API, and in `core_test.c` the few things of the core that the tests need besides: the error record and the stress switch. Without it, the script tests the `GPU` module only, and says that it skipped the rest. Its shaders are committed as SPIR-V (`test/capi/src/*_spv.h`); after editing one, run `make -C test/capi/shader` with glslang 16.6.0 (see [Shaders in a GPU gem](#shaders-in-a-gpu-gem)). The CI makes these headers again, fails if they differ from the commit, and runs `spirv-val` on them; see [docs/ci-template.md](docs/ci-template.md).

The core's own tests need no mruby. From the root of this repository (on macOS, add `-I/opt/homebrew/include -L/opt/homebrew/lib`):

```sh
for t in restart_test memory_adjust_test; do
  cc -std=gnu99 -Isrc/core test/core/$t.c src/core/*.c -lvulkan -o /tmp/$t
  /tmp/$t                                # ALL TESTS PASSED
  GPU_CORE_GC_STRESS=1 /tmp/$t
done
```

The tests of mruby-gpu-narray, mruby-gpu-kernel, mruby-gpu-image and mruby-gpu-camera run on top of this gem as well, in the CI too.

## License

MIT
