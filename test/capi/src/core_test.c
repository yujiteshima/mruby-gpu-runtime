/* core_test.c -- what the tests need from the core itself.
 *
 * capi_test.c uses gpu_runtime.h and nothing else, the way a GPU gem does.
 * This file goes past it on purpose, to the core (gpu_core.h): it records
 * failures and reads the record and the core's statistics, which a gem does
 * not need to, and it lowers the largest storage buffer, which only a test
 * does. It raises the core's failures as every binding does, with
 * gpu_mrb_raise_last from gpu_runtime.h. It serves two kinds of test:
 *
 *   - The programs that both forms run (test/spinel/test/errors_test.rb and
 *     storage_limit_test.rb): test/spinel/gpu_runtime_test.rb defines the
 *     same functions and constants in Ruby for the binding for Spinel, so
 *     one program prints the same in mruby and in Spinel.
 *   - The tests of the stress switch and of the largest storage buffer in
 *     test/runtime_test.rb.
 *
 * How a gem with a core uses the core and the two functions of
 * gpu_runtime.h, "A gem with a core", is binding_test.c.
 */
#include "core_test.h"
#include <gpu_core.h>
#include <gpu_runtime.h>
#include <mruby/array.h>
#include <mruby/class.h>
#include <mruby/string.h>
#include <errno.h>

/* GPURuntimeTest.fail_then_raise(kind, format, a = "", b = "", c = "")
 * Records a failure with gpu_core_fail, as the core records its own, and
 * raises it with gpu_mrb_raise_last, as the binding raises every failure of
 * the core. `format` may hold %s and %% only; each %s takes the next of a,
 * b and c. For GPU_CORE_IO, errno is ENOENT when the failure is recorded. */
static mrb_value t_fail_then_raise(mrb_state *mrb, mrb_value self) {
  mrb_int kind;
  const char *format, *a = "", *b = "", *c = "";
  mrb_get_args(mrb, "iz|zzz", &kind, &format, &a, &b, &c);
  int strings = 0;
  for (const char *p = format; *p; p++) {
    if (*p != '%') continue;
    p++;
    if (*p == 's') {
      strings++;
    } else if (*p != '%') {
      mrb_raise(mrb, E_ARGUMENT_ERROR, "fail_then_raise: the format may hold %s and %% only");
    }
  }
  if (strings > 3) mrb_raise(mrb, E_ARGUMENT_ERROR, "fail_then_raise: at most three %s");
  if (kind == GPU_CORE_IO) errno = ENOENT;
  long r = gpu_core_fail((long)kind, format, a, b, c);
  if (r != -1) mrb_raisef(mrb, E_RUNTIME_ERROR, "gpu_core_fail returned %d", (int)r);
  gpu_mrb_raise_last(mrb);
  return mrb_nil_value();   /* not reached */
}

static mrb_value string_or_nil(mrb_state *mrb, const char *s) {
  return s ? mrb_str_new_cstr(mrb, s) : mrb_nil_value();
}

/* GPURuntimeTest.last_error_kind, _message, _vk_result, _operation, _reason:
 * the core's last-error record. */
static mrb_value t_last_error_kind(mrb_state *mrb, mrb_value self) {
  return mrb_fixnum_value((mrb_int)gpu_core_last_error_kind());
}

static mrb_value t_last_error_message(mrb_state *mrb, mrb_value self) {
  return string_or_nil(mrb, gpu_core_last_error_message());
}

static mrb_value t_last_error_vk_result(mrb_state *mrb, mrb_value self) {
  return mrb_fixnum_value((mrb_int)gpu_core_last_error_vk_result());
}

static mrb_value t_last_error_operation(mrb_state *mrb, mrb_value self) {
  return string_or_nil(mrb, gpu_core_last_error_operation());
}

static mrb_value t_last_error_reason(mrb_state *mrb, mrb_value self) {
  return string_or_nil(mrb, gpu_core_last_error_reason());
}

/* GPURuntimeTest.limit_storage_buffers(bytes) -> nil
 * Lowers the largest storage buffer to `bytes`, so that the core refuses
 * what a device with that maxStorageBufferRange would
 * (gpu_core_test_limit_storage_buffers). 0, a negative number, or one above
 * the device's limit is the device's limit again. */
static mrb_value t_limit_storage_buffers(mrb_state *mrb, mrb_value self) {
  mrb_int bytes;
  mrb_get_args(mrb, "i", &bytes);
  gpu_core_test_limit_storage_buffers((int64_t)bytes);
  return mrb_nil_value();
}

/* GPURuntimeTest.core_buffer_size(size, usage, dtype) -> Integer
 * Creates a buffer of `size` bytes, with one dimension, through the core, as
 * a gem's core creates its buffers; releases it; and returns its size. A
 * failure is raised with gpu_mrb_raise_last, as every binding raises the
 * core's failures. */
static mrb_value t_core_buffer_size(mrb_state *mrb, mrb_value self) {
  mrb_int size, usage, dtype;
  mrb_get_args(mrb, "iii", &size, &usage, &dtype);
  gpu_mrb_collect_for(mrb);
  gpu_core_buffer *buf = gpu_core_buffer_create((size_t)size, (uint32_t)usage, (long)dtype,
                                                0, 0, 0, 0, 0);
  if (!buf) gpu_mrb_raise_last(mrb);
  const size_t bytes = gpu_core_buffer_size(buf);
  gpu_core_buffer_release(buf);
  return mrb_int_value(mrb, (mrb_int)bytes);
}

/* GPURuntimeTest.gc_stress? -> whether GPU_CORE_GC_STRESS turned the core's
 * stress switch on. GPU.memory leaves it out, and the core knows it once the
 * device has started, so this starts the device. */
static mrb_value t_gc_stress(mrb_state *mrb, mrb_value self) {
  gpu_rt_context_get(mrb);
  return mrb_bool_value(gpu_core_memory(GPU_CORE_MEMORY_GC_STRESS) != 0);
}

/* GPURuntimeTest.dangling -> [own struct, own device buffer, old reads as old, old freed]
 *
 * What test/spinel/test/dangling_test.rb checks, in mruby. A buffer of 16
 * bytes, float32, whose object nothing holds once the GC arena is restored,
 * and then a new buffer of 16 bytes, uint8, whose creation is where the
 * stress switch collects. Read before anything can run mruby's own GC: the
 * new buffer is released at once instead of wrapped. Call it with
 * GPU.gc_threshold = 0 and no memory limit, so that no GC of the core's runs
 * either. Without the switch the old buffer is alive throughout, and the
 * first three are true; with it they are true only if the old struct was
 * kept and its device buffer did not go to the pool. The fourth is whether
 * the old buffer was freed: with the switch it must be. */
static mrb_value t_dangling(mrb_state *mrb, mrb_value self) {
  gpu_rt_context *ctx = gpu_rt_context_get(mrb);
  struct RClass *buffer_class =
    mrb_class_get_under(mrb, mrb_module_get(mrb, "GPURuntimeTest"), "Buffer");
  int ai = mrb_gc_arena_save(mrb);
  gpu_rt_buffer_desc old_desc = { .size = 16, .usage = GPU_RT_BUFFER_STORAGE, .dtype = GPU_RT_DTYPE_FLOAT32 };
  gpu_rt_buffer *old = gpu_rt_buffer_create(mrb, ctx, &old_desc);
  gpu_rt_buffer_wrap(mrb, buffer_class, old);
  mrb_gc_arena_restore(mrb, ai);   /* the object is garbage from here on */
  const int64_t buffers = gpu_core_memory(GPU_CORE_MEMORY_BUFFERS);
  const int64_t hits = gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS);
  gpu_rt_buffer_desc new_desc = { .size = 16, .usage = GPU_RT_BUFFER_STORAGE, .dtype = GPU_RT_DTYPE_UINT8 };
  gpu_rt_buffer *buf = gpu_rt_buffer_create(mrb, ctx, &new_desc);   /* the switch collects here */
  const mrb_bool own_struct = (void *)buf != (void *)old;
  const mrb_bool own_memory = gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS) == hits;
  const mrb_bool reads_old = gpu_core_buffer_dtype((const gpu_core_buffer *)old) != GPU_CORE_DTYPE_UINT8;
  const mrb_bool freed = gpu_core_memory(GPU_CORE_MEMORY_BUFFERS) == buffers;   /* one gone, one made */
  gpu_rt_buffer_release(mrb, buf);
  mrb_value r[4] = {
    mrb_bool_value(own_struct), mrb_bool_value(own_memory),
    mrb_bool_value(reads_old), mrb_bool_value(freed),
  };
  return mrb_ary_new_from_values(mrb, 4, r);
}

void core_test_init(mrb_state *mrb, struct RClass *t) {
  mrb_define_module_function(mrb, t, "fail_then_raise", t_fail_then_raise, MRB_ARGS_ARG(2, 3));
  mrb_define_module_function(mrb, t, "last_error_kind", t_last_error_kind, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "last_error_message", t_last_error_message, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "last_error_vk_result", t_last_error_vk_result, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "last_error_operation", t_last_error_operation, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "last_error_reason", t_last_error_reason, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "gc_stress?", t_gc_stress, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "dangling", t_dangling, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "limit_storage_buffers", t_limit_storage_buffers, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, t, "core_buffer_size", t_core_buffer_size, MRB_ARGS_REQ(3));
  /* The kinds, usages and dtypes that the programs both forms run name, as
   * GPU::Native names them in Spinel. */
  mrb_define_const(mrb, t, "GPU_CORE_SHAPE", mrb_fixnum_value(GPU_CORE_SHAPE));
  mrb_define_const(mrb, t, "GPU_CORE_OUT_OF_MEMORY", mrb_fixnum_value(GPU_CORE_OUT_OF_MEMORY));
  mrb_define_const(mrb, t, "GPU_CORE_NO_MEMORY", mrb_fixnum_value(GPU_CORE_NO_MEMORY));
  mrb_define_const(mrb, t, "GPU_CORE_KIND_COUNT", mrb_fixnum_value(GPU_CORE_KIND_COUNT));
  mrb_define_const(mrb, t, "GPU_CORE_BUFFER_STORAGE", mrb_fixnum_value(GPU_CORE_BUFFER_STORAGE));
  mrb_define_const(mrb, t, "GPU_CORE_BUFFER_UNIFORM", mrb_fixnum_value(GPU_CORE_BUFFER_UNIFORM));
  mrb_define_const(mrb, t, "GPU_CORE_DTYPE_FLOAT32", mrb_fixnum_value(GPU_CORE_DTYPE_FLOAT32));
  mrb_define_const(mrb, t, "GPU_CORE_DTYPE_UINT8", mrb_fixnum_value(GPU_CORE_DTYPE_UINT8));
}
