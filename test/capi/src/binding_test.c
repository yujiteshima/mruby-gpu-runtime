/* binding_test.c -- a second caller of the two functions of gpu_runtime.h,
 * "A gem with a core", written as the binding for mruby of such a gem is.
 *
 * A gem in two forms (docs/spinel.md) has a core that creates its buffers
 * with gpu_core_buffer_create() and reports a failure as a value. Its
 * binding for mruby includes gpu_runtime.h and gpu_core.h, which this gem
 * exports, and nothing from the runtime's src/. Before a call of its core
 * that may create a buffer, it names its mrb_state with
 * gpu_mrb_collect_for(); when the core reports a failure, it raises it with
 * gpu_mrb_raise_last(). This file does the same, with the runtime's core in
 * the place of a gem's, so that test/runtime_test.rb can compare what it
 * raises, and how it gets the GC, with what the gpu_rt_ functions do.
 */
#include "binding_test.h"
#include <gpu_core.h>
#include <gpu_runtime.h>
#include <mruby/array.h>
#include <mruby/class.h>

/* A new GPURuntimeTest::Buffer that the core creates, as a binding does it. */
static mrb_value core_buffer(mrb_state *mrb, size_t size, uint32_t usage, long dtype,
                             uint32_t ndim, const uint32_t d[GPU_CORE_MAX_DIMS]) {
  gpu_mrb_collect_for(mrb);   /* a GC that this creation starts runs on this state */
  gpu_core_buffer *buf = gpu_core_buffer_create(size, usage, dtype, ndim, d[0], d[1], d[2], d[3]);
  if (!buf) gpu_mrb_raise_last(mrb);
  struct RClass *klass = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPURuntimeTest"), "Buffer");
  return gpu_rt_buffer_wrap(mrb, klass, buf);
}

/* GPURuntimeTest.core_buffer(size, usage, dtype = 0, shape = nil) -> Buffer
 *
 * What gpu_rt_buffer_create() makes of the description { .size, .usage,
 * .dtype, .shape }, through the core: core_buffer(size, usage) is
 * Buffer.with_usage(size, usage), and core_buffer(0, 1, dtype, shape) is
 * Buffer.typed(dtype, shape). */
static mrb_value t_core_buffer(mrb_state *mrb, mrb_value self) {
  mrb_int size, usage, dtype = GPU_CORE_DTYPE_FLOAT32;
  mrb_value shape = mrb_nil_value();
  mrb_get_args(mrb, "ii|io", &size, &usage, &dtype, &shape);
  uint32_t ndim = 0, d[GPU_CORE_MAX_DIMS] = { 0 };
  if (!mrb_nil_p(shape)) {
    mrb_check_type(mrb, shape, MRB_TT_ARRAY);
    ndim = (uint32_t)RARRAY_LEN(shape);
    for (mrb_int i = 0; i < RARRAY_LEN(shape) && i < GPU_CORE_MAX_DIMS; i++) {
      d[i] = (uint32_t)mrb_integer(mrb_ary_ref(mrb, shape, i));
    }
  }
  return core_buffer(mrb, (size_t)size, (uint32_t)usage, (long)dtype, ndim, d);
}

/* GPURuntimeTest.core_floats(n) -> Buffer of n floats, as Buffer.floats(n)
 * makes it, through the core. */
static mrb_value t_core_floats(mrb_state *mrb, mrb_value self) {
  mrb_int n;
  mrb_get_args(mrb, "i", &n);
  const uint32_t d[GPU_CORE_MAX_DIMS] = { 0 };
  return core_buffer(mrb, (size_t)n * sizeof(float), GPU_CORE_BUFFER_STORAGE,
                     GPU_CORE_DTYPE_FLOAT32, 0, d);
}

void binding_test_init(mrb_state *mrb, struct RClass *t) {
  mrb_define_module_function(mrb, t, "core_buffer", t_core_buffer, MRB_ARGS_ARG(2, 2));
  mrb_define_module_function(mrb, t, "core_floats", t_core_floats, MRB_ARGS_REQ(1));
}
