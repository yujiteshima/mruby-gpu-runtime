/* core_test.c -- what the tests need from the core itself.
 *
 * capi_test.c uses gpu_runtime.h and nothing else, the way a GPU gem does.
 * This file goes past it on purpose, to the core (gpu_core.h), for the
 * tests of the stress switch in test/runtime_test.rb.
 *
 * No gem should copy it: the core is not part of the C API.
 */
#include "core_test.h"
#include <gpu_core.h>
#include <gpu_runtime.h>
#include <mruby/array.h>
#include <mruby/class.h>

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
  mrb_define_module_function(mrb, t, "gc_stress?", t_gc_stress, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, t, "dangling", t_dangling, MRB_ARGS_NONE());
}
