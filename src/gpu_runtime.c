/* gpu_runtime.c -- the GPU module: device information and the batch.
 *
 * These module functions moved here from mruby-gpu-narray together with the
 * Vulkan core, because they describe the device and the shared batch rather
 * than arrays. Their behaviour is unchanged. They call the core
 * (src/core/gpu_core.h), and raise what it reports.
 */
#include "gpu_internal.h"
#include <mruby/array.h>
#include <mruby/hash.h>
#include <mruby/string.h>
#ifdef GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE   /* mrbgem.rake looks for it */
#include <mruby/gc.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* ---- The collect hook (gpu_core_set_collect) ----
 *
 * The core decides when a GC must run for device memory (gpu_buffer.c,
 * "Memory and the GC"), and this runs it, on the state that last asked for a
 * buffer (gpu_mrb_collect_for). mrb_full_gc does nothing while the GC is
 * disabled (GC.disable) or objects are being iterated
 * (ObjectSpace.each_object): then no GC runs, and the core counts none. Nor
 * does one run when that state has closed and no other has asked since. */

static mrb_state *g_mrb = NULL;

static int gpu_mrb_collect(void) {
  mrb_state *mrb = g_mrb;
  if (!mrb || mrb->gc.disabled || mrb->gc.iterating) return 0;
  mrb_full_gc(mrb);
  return 1;
}

/* ---- The memory-adjust hook (gpu_core_set_memory_adjust) ----
 *
 * mruby master (after 4.1.1) counts memory outside its heap that its objects own, and
 * starts its GC by it: a minor GC for each GC.malloc_threshold bytes that
 * are added, and a full one when what is alive has doubled. The core reports
 * each buffer: when it is created, which may run the GC, and when it is
 * released, which never does (gpu_buffer.c, "Memory and the GC").
 *
 * The count is a state's own, so what was added for a state must be taken
 * back from the same one. A buffer is created for the state that is named
 * (gpu_mrb_collect_for), and released for the state that says so, which
 * another one may have been named after: gpu_mrb_buffer_release names it for
 * the length of the release. The hook is registered while a state is named.
 * So a buffer that is created for no state is not reported, and nothing is
 * reported to a state that is gone. */

#ifdef GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE
static void gpu_mrb_memory_adjust(int64_t delta) {
  const ptrdiff_t diff = (ptrdiff_t)delta;
  if (!g_mrb || diff != delta) return;   /* the core reports nothing a ptrdiff_t cannot hold */
  mrb_gc_adjust_memory_usage(g_mrb, diff);
}
#endif

void gpu_mrb_collect_for(mrb_state *mrb) {
  g_mrb = mrb;
#ifdef GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE
  gpu_core_set_memory_adjust(mrb ? gpu_mrb_memory_adjust : NULL);
#endif
}

void gpu_mrb_buffer_release(mrb_state *mrb, gpu_core_buffer *buf) {
#ifdef GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE
  mrb_state *const named = g_mrb;
  gpu_mrb_collect_for(mrb);
  gpu_core_buffer_release(buf);
  gpu_mrb_collect_for(named);
#else
  (void)mrb;
  gpu_core_buffer_release(buf);
#endif
}

int gpu_mrb_test_adjusts_memory(void) {
#ifdef GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE
  return 1;
#else
  return 0;
#endif
}

/* Start the device, or raise why it cannot start. */
static void start(mrb_state *mrb) {
  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
}

/* A number of bytes as an Integer, at most MRB_INT_MAX. */
static mrb_value bytes_value(mrb_state *mrb, int64_t n) {
  return mrb_int_value(mrb, (uint64_t)n > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : (mrb_int)n);
}

static mrb_value gpu_s_device_name(mrb_state *mrb, mrb_value self) {
  start(mrb);
  return mrb_str_new_cstr(mrb, gpu_core_device_name());
}

static mrb_value gpu_s_info(mrb_state *mrb, mrb_value self) {
  start(mrb);
  char api_ver[32];
  snprintf(api_ver, sizeof(api_ver), "%d.%d.%d",
    (int)gpu_core_device_api_major(),
    (int)gpu_core_device_api_minor(),
    (int)gpu_core_device_api_patch());

  mrb_value h = mrb_hash_new(mrb);
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_cstr(mrb, "device")),
               mrb_str_new_cstr(mrb, gpu_core_device_name()));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_cstr(mrb, "api_version")),
               mrb_str_new_cstr(mrb, api_ver));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_cstr(mrb, "backend")),
               mrb_str_new_cstr(mrb, gpu_core_backend()));
  /* The dispatch bound, so callers (and bug reports) can see the largest
   * array a single operation can cover: max_workgroups * 256 elements. */
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_cstr(mrb, "max_workgroups")),
               mrb_fixnum_value((mrb_int)gpu_core_max_workgroups()));
  /* The device's maxStorageBufferRange, in bytes, or the lower limit a test
   * set. A storage buffer must fit in it in whole 32-bit words, so the
   * largest array is this rounded down to a multiple of 4 bytes (4294967292
   * on MoltenVK, which reports 4294967295). Creating a larger one raises
   * ArgumentError. */
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "max_storage_buffer_size")),
               bytes_value(mrb, gpu_core_max_storage_buffer_size()));
  /* Which of GPU.devices this is. */
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "device_index")),
               mrb_fixnum_value((mrb_int)gpu_core_device_index()));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "device_type")),
               mrb_symbol_value(mrb_intern_cstr(mrb,
                 gpu_core_device_type_name(gpu_core_device_type()))));
  /* The optional features, true when the device has one and the runtime has
   * turned it on: the same answers as gpu_rt_context_has_feature. The keys
   * are part of the interface (README.md, "Devices and features"). */
  mrb_value f = mrb_hash_new(mrb);
  mrb_hash_set(mrb, f, mrb_symbol_value(mrb_intern_lit(mrb, "storage_8bit")),
               mrb_bool_value(gpu_core_has_feature(GPU_CORE_FEATURE_STORAGE_8BIT)));
  mrb_hash_set(mrb, f, mrb_symbol_value(mrb_intern_lit(mrb, "timestamp_query")),
               mrb_bool_value(gpu_core_has_feature(GPU_CORE_FEATURE_TIMESTAMP_QUERY)));
  mrb_hash_set(mrb, f, mrb_symbol_value(mrb_intern_lit(mrb, "subgroups")),
               mrb_bool_value(gpu_core_has_feature(GPU_CORE_FEATURE_SUBGROUPS)));
  mrb_hash_set(mrb, f, mrb_symbol_value(mrb_intern_lit(mrb, "memory_budget")),
               mrb_bool_value(gpu_core_has_feature(GPU_CORE_FEATURE_MEMORY_BUDGET)));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "features")), f);
  return h;
}

/* GPU.devices -> [{ index: 0, name: "V3D 7.1.10.2", type: :integrated }, ...]
 *
 * Every Vulkan device of this machine, in index order. type is :integrated,
 * :discrete, :virtual, :cpu (a software rasterizer) or :other. Does not start
 * the device, so it can be called before GPU.device=. */
static mrb_value gpu_s_devices(mrb_state *mrb, mrb_value self) {
  /* The core keeps the list, so building the Ruby objects may raise. */
  int64_t count = gpu_core_devices();
  if (count < 0) gpu_mrb_raise_last(mrb);

  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (int64_t i = 0; i < count; i++) {
    mrb_value d = mrb_hash_new(mrb);
    mrb_hash_set(mrb, d, mrb_symbol_value(mrb_intern_lit(mrb, "index")),
                 mrb_fixnum_value((mrb_int)i));
    mrb_hash_set(mrb, d, mrb_symbol_value(mrb_intern_lit(mrb, "name")),
                 mrb_str_new_cstr(mrb, gpu_core_devices_name(i)));
    mrb_hash_set(mrb, d, mrb_symbol_value(mrb_intern_lit(mrb, "type")),
                 mrb_symbol_value(mrb_intern_cstr(mrb,
                   gpu_core_device_type_name(gpu_core_devices_type(i)))));
    mrb_ary_push(mrb, ary, d);
  }
  return ary;
}

/* GPU.device = index | name | nil
 *
 * Choose the device the context starts on: an index of GPU.devices, a name
 * (equal ignoring case, or else contained in the device's name), or nil for
 * the default again (MRUBY_GPU_DEVICE, or the first device that is not a
 * CPU). Call it before the first GPU operation. Once the device has started
 * only the device in use is accepted, and anything else raises GPU::Error.
 * Raises ArgumentError, with the list of devices, when none matches, and an
 * earlier choice then stays. nil raises GPU::DeviceError when
 * MRUBY_GPU_DEVICE matches no device. */
static mrb_value gpu_s_set_device(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  mrb_get_args(mrb, "o", &v);
  long r;
  if (mrb_nil_p(v)) {
    r = gpu_core_device_choose(0, 0, NULL);
  } else if (mrb_integer_p(v)) {
    r = gpu_core_device_choose(1, (int64_t)mrb_integer(v), NULL);
  } else if (mrb_string_p(v)) {
    r = gpu_core_device_choose(0, 0, mrb_string_value_cstr(mrb, &v));
  } else {
    mrb_raisef(mrb, E_TYPE_ERROR,
      "GPU.device= takes an index (Integer), a name (String) or nil, got %s",
      mrb_obj_classname(mrb, v));
  }
  if (r != 0) gpu_mrb_raise_last(mrb);
  return v;
}

/* GPU.sync -> nil. Run everything recorded so far and wait for it. Reading a
 * result does this implicitly; call it yourself to time a batch, or before
 * handing a buffer to something outside this library. */
static mrb_value gpu_s_sync(mrb_state *mrb, mrb_value self) {
  if (gpu_core_sync() != 0) gpu_mrb_raise_last(mrb);
  return mrb_nil_value();
}

/* GPU.pending -> Integer: dispatches recorded but not yet submitted. */
static mrb_value gpu_s_pending(mrb_state *mrb, mrb_value self) {
  return mrb_fixnum_value((mrb_int)gpu_core_pending());
}

/* GPU.sync_mode -> :deferred | :eager
 *
 * :deferred (default) records dispatches and submits them together when a
 * result is needed. :eager submits and waits after every dispatch -- the
 * behaviour before batching existed, kept for measuring the difference. */
static mrb_value gpu_s_sync_mode(mrb_state *mrb, mrb_value self) {
  /* Two literals, not one ternary: mrb_intern_lit takes sizeof its argument. */
  return mrb_symbol_value(gpu_core_sync_mode() ? mrb_intern_lit(mrb, "eager")
                                               : mrb_intern_lit(mrb, "deferred"));
}

static mrb_value gpu_s_set_sync_mode(mrb_state *mrb, mrb_value self) {
  mrb_sym mode;
  mrb_get_args(mrb, "n", &mode);
  if (mode == mrb_intern_lit(mrb, "eager")) {
    /* Nothing may stay queued once the mode says nothing is: the core runs
     * the batch. */
    if (gpu_core_set_sync_mode(1) != 0) gpu_mrb_raise_last(mrb);
  } else if (mode == mrb_intern_lit(mrb, "deferred")) {
    gpu_core_set_sync_mode(0);
  } else {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "GPU.sync_mode must be :deferred or :eager, got :%n", mode);
  }
  return mrb_symbol_value(mode);
}

/* ---- Buffer memory (gpu_buffer.c, "Memory and the GC") ---- */

static mrb_value stat_value(mrb_state *mrb, long stat) {
  return bytes_value(mrb, gpu_core_memory(stat));
}

/* GPU.memory -> { bytes:, buffers:, peak_bytes:, heap_bytes:, gc_threshold:,
 *                 gc_runs:, gc_retries:, limit:, pool_bytes:, pool_buffers:,
 *                 pool_limit:, pool_hits:, pool_misses: }
 *
 * What the buffers of every GPU gem hold on the device, and what the runtime
 * did about it:
 *
 *   bytes         device memory the buffers in use hold now, including
 *                 buffers that are freed but wait for the batch that uses
 *                 them, and not the buffers in the pool
 *   buffers       how many buffers that is
 *   peak_bytes    the most `bytes` + `pool_bytes` has been
 *   heap_bytes    the heap buffers come from: its size, or its budget if the
 *                 device reports a smaller one
 *   gc_threshold  the runtime starts a GC before `bytes` grows by more than
 *                 this; 0 when it never does
 *   gc_runs       GCs the runtime has started
 *   gc_retries    of those, the ones after an allocation failed
 *   limit         GPU.memory_limit, or nil
 *   pool_bytes    device memory of the freed buffers that wait in the pool
 *                 for a new buffer of their size
 *   pool_buffers  how many buffers that is
 *   pool_limit    the most the pool keeps; 0 when there is no pool
 *   pool_hits     buffers that were taken from the pool
 *   pool_misses   buffers that the device created
 *
 * Starts the device, like GPU.info. */
static mrb_value gpu_s_memory(mrb_state *mrb, mrb_value self) {
  start(mrb);
  const int64_t limit = gpu_core_memory(GPU_CORE_MEMORY_LIMIT);
  mrb_value h = mrb_hash_new(mrb);
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "bytes")),
               stat_value(mrb, GPU_CORE_MEMORY_BYTES));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "buffers")),
               stat_value(mrb, GPU_CORE_MEMORY_BUFFERS));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "peak_bytes")),
               stat_value(mrb, GPU_CORE_MEMORY_PEAK_BYTES));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "heap_bytes")),
               stat_value(mrb, GPU_CORE_MEMORY_HEAP_BYTES));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "gc_threshold")),
               stat_value(mrb, GPU_CORE_MEMORY_GC_THRESHOLD));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "gc_runs")),
               stat_value(mrb, GPU_CORE_MEMORY_GC_RUNS));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "gc_retries")),
               stat_value(mrb, GPU_CORE_MEMORY_GC_RETRIES));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "limit")),
               limit ? bytes_value(mrb, limit) : mrb_nil_value());
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "pool_bytes")),
               stat_value(mrb, GPU_CORE_MEMORY_POOL_BYTES));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "pool_buffers")),
               stat_value(mrb, GPU_CORE_MEMORY_POOL_BUFFERS));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "pool_limit")),
               stat_value(mrb, GPU_CORE_MEMORY_POOL_LIMIT));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "pool_hits")),
               stat_value(mrb, GPU_CORE_MEMORY_POOL_HITS));
  mrb_hash_set(mrb, h, mrb_symbol_value(mrb_intern_lit(mrb, "pool_misses")),
               stat_value(mrb, GPU_CORE_MEMORY_POOL_MISSES));
  return h;
}

/* The argument of GPU.gc_threshold=, GPU.memory_limit= and GPU.pool_limit=: nil, or a number
 * of bytes that is not negative. Returns 0 for nil. */
static int bytes_arg(mrb_state *mrb, const char *name, int64_t *out) {
  mrb_value v;
  mrb_get_args(mrb, "o", &v);
  *out = 0;
  if (mrb_nil_p(v)) return 0;
  if (!mrb_integer_p(v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s takes a number of bytes (Integer) or nil, got %s",
               name, mrb_obj_classname(mrb, v));
  }
  if (mrb_integer(v) < 0) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s takes a number of bytes, and %v is negative", name, v);
  }
  *out = (int64_t)mrb_integer(v);
  return 1;
}

/* GPU.gc_threshold = bytes | nil
 *
 * How much the memory of the buffers may grow before the runtime starts a
 * GC. 0 turns that off: the runtime then starts a GC only when an allocation
 * fails. nil is the default again, an eighth of the heap and at most 256 MiB.
 * Does not start the device. */
static mrb_value gpu_s_set_gc_threshold(mrb_state *mrb, mrb_value self) {
  int64_t bytes;
  int set = bytes_arg(mrb, "GPU.gc_threshold=", &bytes);
  gpu_core_set_gc_threshold(set ? bytes : -1);
  return mrb_get_arg1(mrb);
}

/* GPU.memory_limit = bytes | nil
 *
 * The most device memory the buffers may hold. A buffer that would take them
 * past it is refused as if the device had no memory left: the runtime runs
 * the GC, tries again, and raises GPU::OutOfMemoryError if the buffer still
 * does not fit. For tests, and for running a program on a large machine
 * within the memory of a small one. nil, the default, is no limit. Buffers
 * that exist stay, also when they hold more than the new limit. The limit
 * counts the buffers that wait in the pool too, and setting it empties the
 * pool, so that it counts from the buffers in use. Does not start the
 * device. */
static mrb_value gpu_s_set_memory_limit(mrb_state *mrb, mrb_value self) {
  int64_t bytes;
  if (bytes_arg(mrb, "GPU.memory_limit=", &bytes) && bytes == 0) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.memory_limit= takes a number of bytes above 0, or nil");
  }
  gpu_core_set_memory_limit(bytes);   /* 0, for nil, is none */
  return mrb_get_arg1(mrb);
}

/* GPU.pool_limit = bytes | nil
 *
 * The most device memory that freed buffers may hold while they wait in the
 * pool for a new buffer of their size. 0 turns the pool off: every buffer
 * is then created by the device and given back to it when it is freed. nil
 * is the default again, which is GPU.memory[:gc_threshold], or the default
 * of that when the early GC is off. Against the limit a buffer counts its
 * memory, and at least 4096 bytes. A pool that holds more than a new limit
 * gives the oldest buffers back at once. Does not start the device. */
static mrb_value gpu_s_set_pool_limit(mrb_state *mrb, mrb_value self) {
  int64_t bytes;
  int set = bytes_arg(mrb, "GPU.pool_limit=", &bytes);
  gpu_core_set_pool_limit(set ? bytes : -1);
  return mrb_get_arg1(mrb);
}

void mrb_mruby_gpu_runtime_gem_init(mrb_state *mrb) {
  gpu_mrb_collect_for(mrb);
  gpu_core_set_collect(gpu_mrb_collect);
  struct RClass *gpu = mrb_define_module(mrb, "GPU");
  mrb_define_module_function(mrb, gpu, "device_name", gpu_s_device_name, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "info",        gpu_s_info,        MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "sync",        gpu_s_sync,        MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "pending",     gpu_s_pending,     MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "sync_mode",   gpu_s_sync_mode,   MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "sync_mode=",  gpu_s_set_sync_mode, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "devices",     gpu_s_devices,     MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "device=",     gpu_s_set_device,  MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "memory",        gpu_s_memory,           MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "gc_threshold=", gpu_s_set_gc_threshold, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "memory_limit=", gpu_s_set_memory_limit, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, gpu, "pool_limit=",   gpu_s_set_pool_limit,   MRB_ARGS_REQ(1));
  gpu_profile_define(mrb, gpu);   /* GPU.profile, GPU.profiling?, GPU::Profile */

  /* The exception classes of every GPU gem (gpu_runtime.h, "Errors"). Defined
   * here so that they exist before the gems that raise them are initialised. */
  struct RClass *error = mrb_define_class_under(mrb, gpu, "Error", E_STANDARD_ERROR);
  mrb_define_class_under(mrb, gpu, "DeviceError",      error);
  mrb_define_class_under(mrb, gpu, "OutOfMemoryError", error);
  mrb_define_class_under(mrb, gpu, "UnsupportedError", error);
  mrb_define_class_under(mrb, gpu, "CompileError",     error);
  mrb_define_class_under(mrb, gpu, "ShapeError",       E_ARGUMENT_ERROR);
}

/* Closing a state shuts the device down, as the runtime has always done, even
 * while another state is open. The buffers and the pipelines of that state
 * have no device then, and its next GPU operation starts a new one: using them
 * raises GPU::Error, and its GC frees them (src/core/gpu_core_internal.h,
 * "Handles that outlive their device"). The hooks stay. They are the same
 * functions for every state, and the states still open need them: without them
 * a state would get no GC when a buffer does not fit, and GPU.profile would
 * have nothing to record with. Only the state that closes is forgotten, so
 * that the collect hook never runs the GC of a state that is gone, and the
 * memory-adjust hook, which reports to that state, is unregistered with it.
 * The next buffer that another state asks for sets both again
 * (gpu_rt_buffer_create). The heap of the closing state is freed after this:
 * the free function of its buffers names it for each release, and only the
 * count of a state that still exists is lowered. */
void mrb_mruby_gpu_runtime_gem_final(mrb_state *mrb) {
  gpu_core_shutdown();   /* calls the profiler's shutdown hook */
  if (g_mrb == mrb) gpu_mrb_collect_for(NULL);
}
