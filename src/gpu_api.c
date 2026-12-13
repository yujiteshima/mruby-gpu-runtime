/* gpu_api.c -- the gpu_rt_ functions of include/gpu_runtime.h.
 *
 * Each one checks what only the binding can check (the context handle, a
 * description that is missing, the Ruby class of an object), calls the core
 * (src/core/gpu_core.h), and raises when the core reports a failure. The
 * core checks everything else and writes the messages, so a program sees the
 * same message in both forms of the runtime.
 */
#include "gpu_internal.h"
#include <mruby/class.h>
#include <mruby/data.h>
#include <mruby/error.h>
#include <mruby/string.h>
#include <mruby/variable.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

/* The handles are the core's, and so are the numbers that cross between the
 * two headers unchanged. A mismatch stops the build. */
#define GPU_SAME(name, a, b) typedef char gpu_same_##name[(long)(a) == (long)(b) ? 1 : -1]
GPU_SAME(max_dims, GPU_RT_MAX_DIMS, GPU_CORE_MAX_DIMS);
GPU_SAME(storage, GPU_RT_BUFFER_STORAGE, GPU_CORE_BUFFER_STORAGE);
GPU_SAME(uniform, GPU_RT_BUFFER_UNIFORM, GPU_CORE_BUFFER_UNIFORM);
GPU_SAME(float32, GPU_RT_DTYPE_FLOAT32, GPU_CORE_DTYPE_FLOAT32);
GPU_SAME(uint8, GPU_RT_DTYPE_UINT8, GPU_CORE_DTYPE_UINT8);
GPU_SAME(uint16, GPU_RT_DTYPE_UINT16, GPU_CORE_DTYPE_UINT16);
GPU_SAME(int32, GPU_RT_DTYPE_INT32, GPU_CORE_DTYPE_INT32);
GPU_SAME(dtypes, GPU_RT_DTYPE_COUNT, GPU_CORE_DTYPE_COUNT);
GPU_SAME(storage_8bit, GPU_RT_FEATURE_STORAGE_8BIT, GPU_CORE_FEATURE_STORAGE_8BIT);
GPU_SAME(timestamp_query, GPU_RT_FEATURE_TIMESTAMP_QUERY, GPU_CORE_FEATURE_TIMESTAMP_QUERY);
GPU_SAME(subgroups, GPU_RT_FEATURE_SUBGROUPS, GPU_CORE_FEATURE_SUBGROUPS);
GPU_SAME(memory_budget, GPU_RT_FEATURE_MEMORY_BUDGET, GPU_CORE_FEATURE_MEMORY_BUDGET);
GPU_SAME(features, GPU_RT_FEATURE_COUNT, GPU_CORE_FEATURE_COUNT);
GPU_SAME(other, GPU_RT_DEVICE_OTHER, GPU_CORE_DEVICE_TYPE_OTHER);
GPU_SAME(integrated, GPU_RT_DEVICE_INTEGRATED, GPU_CORE_DEVICE_TYPE_INTEGRATED);
GPU_SAME(discrete, GPU_RT_DEVICE_DISCRETE, GPU_CORE_DEVICE_TYPE_DISCRETE);
GPU_SAME(virtual, GPU_RT_DEVICE_VIRTUAL, GPU_CORE_DEVICE_TYPE_VIRTUAL);
GPU_SAME(cpu, GPU_RT_DEVICE_CPU, GPU_CORE_DEVICE_TYPE_CPU);

/* ---- API version ---- */

void gpu_rt_require_at(mrb_state *mrb, int major, int minor, const char *file) {
  int ok = major == GPU_RT_API_VERSION_MAJOR &&
           (major == 0 ? minor == GPU_RT_API_VERSION_MINOR
                       : minor <= GPU_RT_API_VERSION_MINOR);
  if (ok) return;

  int runtime_is_older = major > GPU_RT_API_VERSION_MAJOR ||
    (major == GPU_RT_API_VERSION_MAJOR && minor > GPU_RT_API_VERSION_MINOR);
  char msg[512];
  snprintf(msg, sizeof(msg),
    "%s needs the mruby-gpu-runtime C API %d.%d, but this mruby was built with %d.%d. %s",
    file ? file : "a gem", major, minor,
    GPU_RT_API_VERSION_MAJOR, GPU_RT_API_VERSION_MINOR,
    runtime_is_older ? "Update mruby-gpu-runtime."
                     : "Update the gem, or build with an older mruby-gpu-runtime.");
  /* mruby 3.4 closes the state when a gem's init raises and reports only
   * "Invalid mrb_state", so say it where it will be seen. */
  fprintf(stderr, "mruby-gpu-runtime: %s\n", msg);
  mrb_raise(mrb, E_RUNTIME_ERROR, msg);
}

/* ---- Errors ---- */

/* Looked up by name each time rather than kept: the classes belong to one
 * mrb_state, and this only runs on the way to a raise. */
struct RClass *gpu_rt_error_class(mrb_state *mrb, gpu_rt_error_kind kind) {
  static const char *const names[GPU_RT_ERROR_KIND_COUNT] = {
    "Error", "DeviceError", "OutOfMemoryError", "UnsupportedError", "CompileError", "ShapeError"
  };
  if ((int)kind < 0 || kind >= GPU_RT_ERROR_KIND_COUNT) kind = GPU_RT_ERROR_GENERIC;
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), names[kind]);
}

/* The gpu_rt_error_kind of a core error kind: the class gpu_mrb_raise_last
 * raises, for the kinds that are GPU::Error or one of its subclasses. */
static gpu_rt_error_kind rt_kind(long kind) {
  switch (kind) {
    case GPU_CORE_DEVICE:        return GPU_RT_ERROR_DEVICE;
    case GPU_CORE_OUT_OF_MEMORY: return GPU_RT_ERROR_OUT_OF_MEMORY;
    case GPU_CORE_NO_MEMORY:     return GPU_RT_ERROR_OUT_OF_MEMORY;
    case GPU_CORE_UNSUPPORTED:   return GPU_RT_ERROR_UNSUPPORTED;
    case GPU_CORE_COMPILE:       return GPU_RT_ERROR_COMPILE;
    case GPU_CORE_SHAPE:         return GPU_RT_ERROR_SHAPE;
    default:                     return GPU_RT_ERROR_GENERIC;
  }
}

/* GPU::Camera::Error, which mruby-gpu-camera defines, or GPU::Error. */
static struct RClass *camera_error(mrb_state *mrb) {
  struct RClass *gpu = mrb_module_get(mrb, "GPU");
  if (mrb_class_defined_under(mrb, gpu, "Camera")) {
    mrb_value camera = mrb_const_get(mrb, mrb_obj_value(gpu), mrb_intern_lit(mrb, "Camera"));
    if ((mrb_type(camera) == MRB_TT_CLASS || mrb_type(camera) == MRB_TT_MODULE) &&
        mrb_class_defined_under(mrb, mrb_class_ptr(camera), "Error")) {
      return mrb_class_get_under(mrb, mrb_class_ptr(camera), "Error");
    }
  }
  return gpu_rt_error_class(mrb, GPU_RT_ERROR_GENERIC);
}

void gpu_mrb_raise_last(mrb_state *mrb) {
  const long kind = gpu_core_last_error_kind();
  /* A copy, taken before anything is allocated: making the exception may run
   * the GC, and a finalizer that calls the core may record a failure of its
   * own over this one. */
  char msg[GPU_CORE_MESSAGE_SIZE];
  snprintf(msg, sizeof(msg), "%s", gpu_core_last_error_message());
  struct RClass *c = NULL;
  switch (kind) {
    case GPU_CORE_ARGUMENT: c = E_ARGUMENT_ERROR; break;
    case GPU_CORE_TYPE:     c = E_TYPE_ERROR;     break;
    case GPU_CORE_RANGE:    c = E_RANGE_ERROR;    break;
    case GPU_CORE_INDEX:    c = E_INDEX_ERROR;    break;
    case GPU_CORE_RUNTIME:  c = E_RUNTIME_ERROR;  break;
    case GPU_CORE_CAMERA:   c = camera_error(mrb); break;
    case GPU_CORE_NO_MEMORY:
      /* What mrb_malloc raises: the NoMemoryError that mruby made when the
       * state opened, so that raising it needs no memory. */
      if (mrb->nomem_err) mrb_exc_raise(mrb, mrb_obj_value(mrb->nomem_err));
      c = gpu_rt_error_class(mrb, GPU_RT_ERROR_OUT_OF_MEMORY);
      break;
    case GPU_CORE_IO:
      /* SystemCallError with the errno of the failure, as mrb_sys_fail raises
       * it, or RuntimeError without mruby-errno. */
      errno = (int)gpu_core_last_error_errno();
      mrb_sys_fail(mrb, msg);
      break;   /* not reached */
    default:
      c = gpu_rt_error_class(mrb, rt_kind(kind));
      break;
  }
  mrb_raise(mrb, c, msg);
}

/* ---- Context ---- */

static struct gpu_rt_context the_context = { &g_ctx };

gpu_rt_context *gpu_rt_context_get(mrb_state *mrb) {
  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
  return &the_context;
}

mrb_bool gpu_rt_context_ready(mrb_state *mrb) {
  (void)mrb;
  return gpu_core_ready() ? TRUE : FALSE;
}

/* Every function that takes the handle goes through this: a NULL or a handle
 * kept from before the device was torn down is a bug in the caller, and
 * reporting it beats dereferencing a dead VkDevice. */
static void check_context(mrb_state *mrb, gpu_rt_context *ctx, const char *fn) {
  if (ctx != &the_context || !gpu_core_ready()) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
      "%s: not a live context; pass what gpu_rt_context_get returns", fn);
  }
}

void gpu_rt_context_info(mrb_state *mrb, gpu_rt_context *ctx, gpu_rt_device_info *out) {
  check_context(mrb, ctx, "gpu_rt_context_info");
  /* The core keeps the name for the process, so the caller may keep the
   * pointer. There is one device per process. */
  out->name = gpu_core_device_name();
  out->backend = gpu_core_backend();
  out->api_major = (uint32_t)gpu_core_device_api_major();
  out->api_minor = (uint32_t)gpu_core_device_api_minor();
  out->api_patch = (uint32_t)gpu_core_device_api_patch();
  out->max_workgroups = (uint32_t)gpu_core_max_workgroups();
  out->index = (uint32_t)gpu_core_device_index();
  out->type = (gpu_rt_device_type)gpu_core_device_type();
}

mrb_bool gpu_rt_context_has_feature(mrb_state *mrb, gpu_rt_context *ctx, gpu_rt_feature feature) {
  check_context(mrb, ctx, "gpu_rt_context_has_feature");
  return gpu_core_has_feature((long)feature) ? TRUE : FALSE;
}

void gpu_rt_context_limits(mrb_state *mrb, gpu_rt_context *ctx, gpu_rt_limits *out) {
  check_context(mrb, ctx, "gpu_rt_context_limits");
  out->max_storage_buffers = (uint32_t)gpu_core_max_storage_buffers();
  out->max_uniform_buffers = (uint32_t)gpu_core_max_uniform_buffers();
  out->max_push_constant_size = (uint32_t)gpu_core_max_push_constant_size();
  out->max_uniform_buffer_size = (uint32_t)gpu_core_max_uniform_buffer_size();
}

/* ---- Buffers ---- */

/* The free function of every Ruby object that owns a buffer: its GC
 * finalizer. It must not raise, and the core's release does not. */
static void gpu_buffer_free(mrb_state *mrb, void *p) {
  (void)mrb;
  gpu_core_buffer_release((gpu_core_buffer *)p);
}

const struct mrb_data_type gpu_buffer_type = {"GPU::NArray", gpu_buffer_free};

size_t gpu_rt_dtype_size(mrb_state *mrb, gpu_rt_dtype dtype) {
  (void)mrb;
  return gpu_core_dtype_size((long)dtype);
}

const char *gpu_rt_dtype_name(mrb_state *mrb, gpu_rt_dtype dtype) {
  (void)mrb;
  return gpu_core_dtype_name((long)dtype);
}

gpu_rt_buffer *gpu_rt_buffer_create(mrb_state *mrb, gpu_rt_context *ctx,
                                    const gpu_rt_buffer_desc *desc) {
  check_context(mrb, ctx, "gpu_rt_buffer_create");
  if (!desc) mrb_raise(mrb, E_ARGUMENT_ERROR, "gpu_rt_buffer_create: no description");
  /* A GC the core starts for this buffer runs on the state that asks for it. */
  gpu_mrb_collect_for(mrb);
  const uint32_t n = desc->ndim;
  gpu_rt_buffer *buf = gpu_core_buffer_create(desc->size, desc->usage, (long)desc->dtype, n,
                                              n > 0 ? desc->shape[0] : 0,
                                              n > 1 ? desc->shape[1] : 0,
                                              n > 2 ? desc->shape[2] : 0,
                                              n > 3 ? desc->shape[3] : 0);
  if (!buf) gpu_mrb_raise_last(mrb);
  return buf;
}

mrb_value gpu_rt_buffer_wrap(mrb_state *mrb, struct RClass *klass, gpu_rt_buffer *buf) {
  struct RData *data = mrb_data_object_alloc(mrb, klass, buf, &gpu_buffer_type);
  return mrb_obj_value(data);
}

void gpu_rt_buffer_release(mrb_state *mrb, gpu_rt_buffer *buf) {
  (void)mrb;
  gpu_core_buffer_release(buf);
}

gpu_rt_buffer *gpu_rt_buffer_check(mrb_state *mrb, mrb_value obj) {
  (void)mrb;
  if (mrb_type(obj) == MRB_TT_CDATA && DATA_TYPE(obj) == &gpu_buffer_type) {
    return (gpu_rt_buffer *)DATA_PTR(obj);
  }
  return NULL;
}

gpu_rt_buffer *gpu_rt_buffer_get(mrb_state *mrb, mrb_value obj) {
  gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, obj);
  if (!buf) {
    mrb_raisef(mrb, E_TYPE_ERROR, "expected a GPU buffer (GPU::NArray), got %s",
               mrb_obj_classname(mrb, obj));
  }
  return buf;
}

size_t gpu_rt_buffer_size(mrb_state *mrb, gpu_rt_buffer *buf) {
  (void)mrb;
  return gpu_core_buffer_size(buf);
}

gpu_rt_dtype gpu_rt_buffer_dtype(mrb_state *mrb, gpu_rt_buffer *buf) {
  (void)mrb;
  return (gpu_rt_dtype)gpu_core_buffer_dtype(buf);
}

uint32_t gpu_rt_buffer_ndim(mrb_state *mrb, gpu_rt_buffer *buf) {
  (void)mrb;
  return (uint32_t)gpu_core_buffer_ndim(buf);
}

void gpu_rt_buffer_shape(mrb_state *mrb, gpu_rt_buffer *buf,
                         uint32_t shape_out[GPU_RT_MAX_DIMS]) {
  (void)mrb;
  for (long i = 0; i < GPU_RT_MAX_DIMS; i++) shape_out[i] = (uint32_t)gpu_core_buffer_dim(buf, i);
}

size_t gpu_rt_buffer_count(mrb_state *mrb, gpu_rt_buffer *buf) {
  (void)mrb;
  return gpu_core_buffer_count(buf);
}

void *gpu_rt_buffer_map(mrb_state *mrb, gpu_rt_buffer *buf) {
  void *mapped = gpu_core_buffer_map(buf);
  if (!mapped) gpu_mrb_raise_last(mrb);
  return mapped;
}

void gpu_rt_buffer_unmap(mrb_state *mrb, gpu_rt_buffer *buf) {
  (void)mrb;
  gpu_core_buffer_unmap(buf);
}

/* ---- Pipelines ---- */

gpu_rt_pipeline *gpu_rt_pipeline_create(mrb_state *mrb, gpu_rt_context *ctx,
                                        const void *spirv, size_t spirv_size,
                                        const gpu_rt_layout *layout, const char *label,
                                        gpu_rt_error *error_out) {
  check_context(mrb, ctx, "gpu_rt_pipeline_create");
  if (!layout) mrb_raise(mrb, E_ARGUMENT_ERROR, "gpu_rt_pipeline_create: no layout");
  gpu_rt_pipeline *p = gpu_core_pipeline_create(spirv, spirv_size, layout->storage_buffers,
                                                layout->push_constant_size,
                                                layout->uniform_buffers, label);
  if (p) {
    if (error_out) memset(error_out, 0, sizeof(*error_out));
    return p;
  }

  /* A description the device does not take raises even with error_out, which
   * then stays as it was: it is a bug in the caller, not a pipeline that
   * failed. So does a host with no memory for the handle (NoMemoryError, as
   * mrb_malloc raised it). The record's operation and reason are static
   * strings, so the caller may keep them. */
  const long kind = gpu_core_last_error_kind();
  if (!error_out || kind == GPU_CORE_ARGUMENT || kind == GPU_CORE_NO_MEMORY) {
    gpu_mrb_raise_last(mrb);
  }
  memset(error_out, 0, sizeof(*error_out));
  error_out->operation = gpu_core_last_error_operation();
  error_out->reason = gpu_core_last_error_reason();
  error_out->vk_result = (int32_t)gpu_core_last_error_vk_result();
  error_out->kind = rt_kind(kind);
  return NULL;
}

void gpu_rt_pipeline_release(mrb_state *mrb, gpu_rt_pipeline *p) {
  (void)mrb;
  gpu_core_pipeline_release(p);
}

uint32_t gpu_rt_pipeline_count(mrb_state *mrb, gpu_rt_context *ctx) {
  check_context(mrb, ctx, "gpu_rt_pipeline_count");
  return (uint32_t)gpu_core_pipeline_count();
}

/* ---- Dispatch ---- */

void gpu_rt_dispatch(mrb_state *mrb, const gpu_rt_dispatch_desc *d) {
  if (!d) {
    if (gpu_core_dispatch(NULL) != 0) gpu_mrb_raise_last(mrb);
    return;
  }
  /* Two structs with the same fields, so copied rather than cast. */
  gpu_core_dispatch_desc cd;
  cd.pipeline = d->pipeline;
  cd.buffers = d->buffers;
  cd.buffer_count = d->buffer_count;
  cd.push_constants = d->push_constants;
  cd.push_constant_size = d->push_constant_size;
  cd.groups[0] = d->groups[0];
  cd.groups[1] = d->groups[1];
  cd.groups[2] = d->groups[2];
  cd.label = d->label;
  cd.uniform_buffers = d->uniform_buffers;
  cd.uniform_buffer_count = d->uniform_buffer_count;
  if (gpu_core_dispatch(&cd) != 0) gpu_mrb_raise_last(mrb);
}

/* ---- Sync ---- */

void gpu_rt_sync(mrb_state *mrb, gpu_rt_context *ctx) {
  check_context(mrb, ctx, "gpu_rt_sync");
  if (gpu_core_sync() != 0) gpu_mrb_raise_last(mrb);
}

void gpu_rt_buffer_sync(mrb_state *mrb, gpu_rt_buffer *buf) {
  if (gpu_core_buffer_sync(buf) != 0) gpu_mrb_raise_last(mrb);
}

uint32_t gpu_rt_pending(mrb_state *mrb, gpu_rt_context *ctx) {
  check_context(mrb, ctx, "gpu_rt_pending");
  return (uint32_t)gpu_core_pending();
}
