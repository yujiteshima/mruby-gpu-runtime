/* gpu_scale.c -- minimal GPU gem built on mruby-gpu-runtime's C API.
 *
 * Implements GPU::Scale::Buffer (a float32 buffer wrapping gpu_rt_buffer) with
 * one compute shader: out[i] = in[i] * scale.
 */
#include <gpu_runtime.h>
#include <mruby/array.h>
#include <mruby/class.h>
#include <mruby/data.h>
#include <mruby/variable.h>
#include <stdint.h>
#include <string.h>

#include "shader/scale_spv.h"   /* const uint32_t gpu_scale_scale_spv[] */

typedef struct scale_push_constants {
  uint32_t n;
  float    scale;
} scale_push_constants;

static gpu_rt_pipeline *g_scale_pipe;

static struct RClass *buffer_class(mrb_state *mrb) {
  struct RClass *gpu   = mrb_module_get(mrb, "GPU");
  struct RClass *scale = mrb_module_get_under(mrb, gpu, "Scale");
  return mrb_class_get_under(mrb, scale, "Buffer");
}

static gpu_rt_pipeline *ensure_scale_pipeline(mrb_state *mrb, gpu_rt_context *ctx) {
  if (!g_scale_pipe) {
    gpu_rt_layout layout = {
      .storage_buffers    = 2,
      .push_constant_size = (uint32_t)sizeof(scale_push_constants),
    };
    g_scale_pipe = gpu_rt_pipeline_create(
        mrb, ctx, gpu_scale_scale_spv, sizeof(gpu_scale_scale_spv),
        &layout, "scale", NULL);
  }
  return g_scale_pipe;
}

static void check_numeric_array(mrb_state *mrb, mrb_value ary) {
  mrb_int len = RARRAY_LEN(ary);
  for (mrb_int i = 0; i < len; i++) {
    mrb_value v = mrb_ary_ref(mrb, ary, i);
    if (!mrb_float_p(v) && !mrb_integer_p(v)) {
      mrb_raisef(mrb, E_TYPE_ERROR,
                 "expected Integer or Float at index %d, got %C",
                 (int)i, mrb_obj_class(mrb, v));
    }
  }
}

/* GPU::Scale::Buffer.from_array(values) -> Buffer */
static mrb_value buf_s_from_array(mrb_state *mrb, mrb_value self) {
  mrb_value ary;
  mrb_get_args(mrb, "A", &ary);
  check_numeric_array(mrb, ary);

  mrb_int len = RARRAY_LEN(ary);
  if ((uint64_t)len > UINT32_MAX) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "array is too large for a 32-bit element count");
  }
  uint32_t n = (uint32_t)len;

  gpu_rt_context *ctx = gpu_rt_context_get(mrb);
  gpu_rt_buffer_desc desc = {
    .usage = GPU_RT_BUFFER_STORAGE,
    .dtype = GPU_RT_DTYPE_FLOAT32,
    .ndim  = 1,
    .shape = { n },
  };
  gpu_rt_buffer *buf = gpu_rt_buffer_create(mrb, ctx, &desc);
  /* Wrap at once so the GC owns `buf` even if anything below raises. */
  mrb_value obj = gpu_rt_buffer_wrap(mrb, mrb_class_ptr(self), buf);

  if (n > 0) {
    /* Elements were validated above, so reading them cannot raise between map and unmap. */
    float *dst = (float *)gpu_rt_buffer_map(mrb, buf);
    for (uint32_t i = 0; i < n; i++) {
      mrb_value v = mrb_ary_ref(mrb, ary, (mrb_int)i);
      dst[i] = mrb_float_p(v) ? (float)mrb_float(v) : (float)mrb_integer(v);
    }
    gpu_rt_buffer_unmap(mrb, buf);
  }
  return obj;
}

/* buf.size -> Integer */
static mrb_value buf_size(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  return mrb_fixnum_value((mrb_int)gpu_rt_buffer_count(mrb, buf));
}

/* buf.to_a -> Array of Float (waits for recorded dispatches touching buf) */
static mrb_value buf_to_a(mrb_state *mrb, mrb_value self) {
  gpu_rt_buffer *buf = gpu_rt_buffer_get(mrb, self);
  size_t n = gpu_rt_buffer_count(mrb, buf);
  if (n == 0) {
    return mrb_ary_new(mrb);
  }

  float *tmp = (float *)mrb_malloc(mrb, n * sizeof(float));
  float *src = (float *)gpu_rt_buffer_map(mrb, buf);
  memcpy(tmp, src, n * sizeof(float));
  gpu_rt_buffer_unmap(mrb, buf);

  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)n);
  int ai = mrb_gc_arena_save(mrb);
  for (size_t i = 0; i < n; i++) {
    mrb_ary_push(mrb, ary, mrb_float_value(mrb, tmp[i]));
    mrb_gc_arena_restore(mrb, ai);
  }
  mrb_free(mrb, tmp);
  return ary;
}

/* buf.scale(factor) -> new Buffer (recorded into the shared deferred batch) */
static mrb_value buf_scale(mrb_state *mrb, mrb_value self) {
  mrb_float factor;
  mrb_get_args(mrb, "f", &factor);

  gpu_rt_context *ctx = gpu_rt_context_get(mrb);
  gpu_rt_buffer *in = gpu_rt_buffer_get(mrb, self);
  size_t count = gpu_rt_buffer_count(mrb, in);
  if (count > UINT32_MAX) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "buffer is too large for a 32-bit element count");
  }
  uint32_t n = (uint32_t)count;

  /* Create the pipeline before allocating output memory so a compile error
   * allocates no buffer. */
  gpu_rt_pipeline *pipe = (n > 0) ? ensure_scale_pipeline(mrb, ctx) : NULL;

  gpu_rt_buffer_desc desc = {
    .usage = GPU_RT_BUFFER_STORAGE,
    .dtype = GPU_RT_DTYPE_FLOAT32,
    .ndim  = 1,
    .shape = { n },
  };
  /* gpu_rt_buffer_create may run a full GC. `self` stays reachable on the VM
   * stack, keeping `in` alive across the call. */
  gpu_rt_buffer *out = gpu_rt_buffer_create(mrb, ctx, &desc);
  mrb_value result = gpu_rt_buffer_wrap(mrb, buffer_class(mrb), out);

  if (n > 0) {
    scale_push_constants pc = { .n = n, .scale = (float)factor };
    gpu_rt_buffer *bufs[2] = { in, out };   /* bindings 0 and 1 */
    gpu_rt_dispatch_desc d = {
      .pipeline           = pipe,
      .buffers            = bufs,
      .buffer_count       = 2,
      .push_constants     = &pc,
      .push_constant_size = (uint32_t)sizeof(pc),
      .groups             = { (n + 255u) / 256u },
      .label              = "scale",
    };
    gpu_rt_dispatch(mrb, &d);
  }
  return result;
}

void mrb_mruby_gpu_scale_gem_init(mrb_state *mrb) {
  gpu_rt_require(mrb, 0, 1);

  struct RClass *gpu   = mrb_module_get(mrb, "GPU");
  struct RClass *scale = mrb_define_module_under(mrb, gpu, "Scale");
  struct RClass *buf   = mrb_define_class_under(mrb, scale, "Buffer", mrb->object_class);
  MRB_SET_INSTANCE_TT(buf, MRB_TT_CDATA);
  mrb_undef_class_method(mrb, buf, "new");
  mrb_define_class_method(mrb, buf, "from_array", buf_s_from_array, MRB_ARGS_REQ(1));
  mrb_define_method(mrb, buf, "size", buf_size, MRB_ARGS_NONE());
  mrb_define_method(mrb, buf, "to_a", buf_to_a, MRB_ARGS_NONE());
  mrb_define_method(mrb, buf, "scale", buf_scale, MRB_ARGS_REQ(1));
}

/* Runs before mruby-gpu-runtime's final function tears the device down. */
void mrb_mruby_gpu_scale_gem_final(mrb_state *mrb) {
  gpu_rt_pipeline_release(mrb, g_scale_pipe);
  g_scale_pipe = NULL;
}
