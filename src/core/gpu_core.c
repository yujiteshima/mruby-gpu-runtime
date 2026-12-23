/* gpu_core.c -- the functions of gpu_core.h.
 *
 * A thin layer over gpu_vulkan.c and gpu_buffer.c: it checks what a caller
 * passes in, turns the descriptions into what they take, and keeps track of
 * the pipelines so that their owners never see a Vulkan handle. The gpu_rt_
 * API of include/gpu_runtime.h is a wrapper over this (src/gpu_api.c).
 */
#include "gpu_core_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- The device ---- */

const char *gpu_core_device_name(void) { return g_ctx.device_name; }
const char *gpu_core_backend(void)     { return "Vulkan"; }

long gpu_core_device_api_major(void) {
  return g_ctx.initialized ? (long)VK_VERSION_MAJOR(g_ctx.api_version) : 0;
}

long gpu_core_device_api_minor(void) {
  return g_ctx.initialized ? (long)VK_VERSION_MINOR(g_ctx.api_version) : 0;
}

long gpu_core_device_api_patch(void) {
  return g_ctx.initialized ? (long)VK_VERSION_PATCH(g_ctx.api_version) : 0;
}

int64_t gpu_core_max_workgroups(void) {
  return g_ctx.initialized ? (int64_t)g_ctx.max_workgroups : 0;
}

int64_t gpu_core_device_index(void) {
  return g_ctx.initialized ? (int64_t)g_ctx.device_index : 0;
}

static long core_type(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return GPU_CORE_DEVICE_TYPE_INTEGRATED;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return GPU_CORE_DEVICE_TYPE_DISCRETE;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return GPU_CORE_DEVICE_TYPE_VIRTUAL;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return GPU_CORE_DEVICE_TYPE_CPU;
    default:                                     return GPU_CORE_DEVICE_TYPE_OTHER;
  }
}

long gpu_core_device_type(void) {
  return g_ctx.initialized ? core_type(g_ctx.device_type) : GPU_CORE_DEVICE_TYPE_OTHER;
}

const char *gpu_core_device_type_name(long type) {
  switch (type) {
    case GPU_CORE_DEVICE_TYPE_INTEGRATED: return gpu_device_type_name(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
    case GPU_CORE_DEVICE_TYPE_DISCRETE:   return gpu_device_type_name(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    case GPU_CORE_DEVICE_TYPE_VIRTUAL:    return gpu_device_type_name(VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU);
    case GPU_CORE_DEVICE_TYPE_CPU:        return gpu_device_type_name(VK_PHYSICAL_DEVICE_TYPE_CPU);
    default:                              return gpu_device_type_name(VK_PHYSICAL_DEVICE_TYPE_OTHER);
  }
}

long gpu_core_has_feature(long feature) {
  /* Filled in by gpu_init: detected, and turned on where that is needed. */
  if (!g_ctx.initialized || feature < 0 || feature >= GPU_CORE_FEATURE_COUNT) return 0;
  return g_ctx.features[feature] ? 1 : 0;
}

int64_t gpu_core_max_storage_buffers(void) {
  return g_ctx.initialized ? (int64_t)g_ctx.max_storage_buffers : 0;
}

int64_t gpu_core_max_uniform_buffers(void) {
  return g_ctx.initialized ? (int64_t)g_ctx.max_uniform_buffers : 0;
}

int64_t gpu_core_max_push_constant_size(void) {
  return g_ctx.initialized ? (int64_t)g_ctx.max_push_constant_size : 0;
}

int64_t gpu_core_max_uniform_buffer_size(void) {
  return g_ctx.initialized ? (int64_t)g_ctx.max_uniform_buffer_size : 0;
}

/* gpu_buffer.c, "The largest storage buffer". */
int64_t gpu_core_max_storage_buffer_size(void) {
  return g_ctx.initialized ? (int64_t)gpu_storage_buffer_max() : 0;
}

void gpu_core_test_limit_storage_buffers(int64_t bytes) {
  g_ctx.storage_buffer_limit = bytes > 0 ? (VkDeviceSize)bytes : 0;
}

/* ---- Choosing the device ---- */

static GpuDeviceEntry *g_listed = NULL;   /* the last gpu_core_devices() */
static uint32_t g_listed_len = 0;

int64_t gpu_core_devices(void) {
  uint32_t count = 0;
  GpuDeviceEntry *entries = gpu_devices_list(&count);
  if (!entries) return -1;
  free(g_listed);
  g_listed = entries;
  g_listed_len = count;
  return (int64_t)count;
}

const char *gpu_core_devices_name(int64_t index) {
  if (index < 0 || (uint64_t)index >= g_listed_len) return NULL;
  return g_listed[index].name;
}

long gpu_core_devices_type(int64_t index) {
  if (index < 0 || (uint64_t)index >= g_listed_len) return GPU_CORE_DEVICE_TYPE_OTHER;
  return core_type(g_listed[index].type);
}

long gpu_core_device_choose(long by_index, int64_t index, const char *name) {
  return gpu_device_choose(by_index != 0, index, name);
}

/* ---- Buffers ---- */

static const struct { const char *name; size_t size; } dtypes[GPU_CORE_DTYPE_COUNT] = {
  [GPU_CORE_DTYPE_FLOAT32] = { "float32", 4 },
  [GPU_CORE_DTYPE_UINT8]   = { "uint8",   1 },
  [GPU_CORE_DTYPE_UINT16]  = { "uint16",  2 },
  [GPU_CORE_DTYPE_INT32]   = { "int32",   4 },
};

size_t gpu_core_dtype_size(long dtype) {
  return dtype >= 0 && dtype < GPU_CORE_DTYPE_COUNT ? dtypes[dtype].size : 0;
}

const char *gpu_core_dtype_name(long dtype) {
  return dtype >= 0 && dtype < GPU_CORE_DTYPE_COUNT ? dtypes[dtype].name : "unknown";
}

/* For messages. */
static const char *shape_string(char *s, size_t size, uint32_t ndim, const uint32_t *shape) {
  int at = snprintf(s, size, "[");
  for (uint32_t i = 0; i < ndim; i++) {
    at += snprintf(s + at, size - (size_t)at, i ? ", %u" : "%u", (unsigned)shape[i]);
  }
  snprintf(s + at, size - (size_t)at, "]");
  return s;
}

gpu_core_buffer *gpu_core_buffer_create(size_t size, uint32_t usage, long dtype, uint32_t ndim,
                                        uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
  if (gpu_core_start() != 0) return NULL;
  if (usage == 0 || (usage & ~(uint32_t)(GPU_CORE_BUFFER_STORAGE | GPU_CORE_BUFFER_UNIFORM))) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_buffer_create: usage %d is not a combination of GPU_RT_BUFFER_ bits", (int)usage);
    return NULL;
  }
  size_t elem = gpu_core_dtype_size(dtype);
  if (elem == 0) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_rt_buffer_create: %d is not a dtype", (int)dtype);
    return NULL;
  }
  const char *name = gpu_core_dtype_name(dtype);
  if (ndim > GPU_CORE_MAX_DIMS) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_buffer_create: %d dimensions, and a buffer has at most %d",
      (int)ndim, GPU_CORE_MAX_DIMS);
    return NULL;
  }

  size_t count;
  uint32_t shape[GPU_CORE_MAX_DIMS] = { 0 };
  char s1[16 * GPU_CORE_MAX_DIMS];
  if (ndim == 0) {
    /* One dimension, as long as the bytes allow. */
    count = size / elem;
    if (size % elem != 0) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_rt_buffer_create: %llu bytes is not a whole number of %s elements (%d bytes each)",
        (unsigned long long)size, name, (int)elem);
      return NULL;
    }
    if (count > UINT32_MAX) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_rt_buffer_create: %llu %s elements, and one dimension holds at most 4294967295",
        (unsigned long long)count, name);
      return NULL;
    }
    ndim = 1;
    shape[0] = (uint32_t)count;
  } else {
    const uint32_t given[GPU_CORE_MAX_DIMS] = { d0, d1, d2, d3 };
    count = 1;
    for (uint32_t i = 0; i < ndim; i++) shape[i] = given[i];
    /* A zero extent makes the product 0 whatever the others are, so look for
     * one first: the overflow check below then only sees real products. */
    for (uint32_t i = 0; i < ndim; i++) if (shape[i] == 0) count = 0;
    for (uint32_t i = 0; count != 0 && i < ndim; i++) {
      if (count > SIZE_MAX / elem / shape[i]) {
        gpu_core_fail(GPU_CORE_ARGUMENT,
          "gpu_rt_buffer_create: a %s buffer of shape %s is more bytes than a size_t holds",
          name, shape_string(s1, sizeof(s1), ndim, shape));
        return NULL;
      }
      count *= shape[i];
    }
    if (size != 0 && size != count * elem) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_rt_buffer_create: size is %llu bytes, but shape %s of %s is %llu bytes",
        (unsigned long long)size, shape_string(s1, sizeof(s1), ndim, shape), name,
        (unsigned long long)(count * elem));
      return NULL;
    }
    size = count * elem;
  }

  GpuBuffer *buf = gpu_buffer_create_bytes((VkDeviceSize)size, usage);
  if (!buf) return NULL;
  buf->dtype = (gpu_core_dtype)dtype;
  buf->ndim = ndim;
  buf->count = count;
  memcpy(buf->shape, shape, sizeof(shape));
  return buf;
}

size_t gpu_core_buffer_size(const GpuBuffer *buf)  { return (size_t)buf->size; }
long   gpu_core_buffer_dtype(const GpuBuffer *buf) { return (long)buf->dtype; }
long   gpu_core_buffer_ndim(const GpuBuffer *buf)  { return (long)buf->ndim; }
size_t gpu_core_buffer_count(const GpuBuffer *buf) { return buf->count; }
long   gpu_core_buffer_usage(const GpuBuffer *buf) { return (long)buf->usage; }

int64_t gpu_core_buffer_dim(const GpuBuffer *buf, long axis) {
  return axis >= 0 && axis < GPU_CORE_MAX_DIMS ? (int64_t)buf->shape[axis] : 0;
}

uint32_t gpu_core_buffer_tag(const GpuBuffer *buf)          { return buf->tag; }
void     gpu_core_buffer_set_tag(GpuBuffer *buf, uint32_t t) { buf->tag = t; }

/* ---- Pipelines ---- */

static GpuPipeline *g_pipelines = NULL;   /* the cache: every pipeline the device holds */
static uint32_t g_pipelines_len = 0;
static uint32_t g_pipelines_unused = 0;   /* of those, with no handle left, waiting for the batch */

static void pipeline_unlink(GpuPipeline *e) {
  if (e->prev) e->prev->next = e->next; else g_pipelines = e->next;
  if (e->next) e->next->prev = e->prev;
  e->prev = e->next = NULL;
  g_pipelines_len--;
}

static void handle_free(gpu_core_pipeline *p) {
  free(p->label);
  free(p);
}

/* Destroy a pipeline no handle and no recorded dispatch uses. */
static void pipeline_destroy(GpuPipeline *e) {
  vkDestroyPipeline(g_ctx.device, e->pipeline, NULL);
  pipeline_unlink(e);
  free(e->spirv);
  free(e);
}

/* Check a description against what the device allows in one layout. The
 * numbers in the messages are the device's, so they differ between devices. */
static long check_layout(uint32_t storage_buffers, uint32_t push_constant_size,
                         uint32_t uniform_buffers, const char *label) {
  if (storage_buffers < 1 || storage_buffers > g_ctx.max_storage_buffers) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_pipeline_create(%s): %lld storage buffers, and a layout on this device takes 1 to %lld",
      label, (long long)storage_buffers, (long long)g_ctx.max_storage_buffers);
  }
  if (uniform_buffers > g_ctx.max_uniform_buffers) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_pipeline_create(%s): %lld uniform buffers, and a layout on this device takes at most %lld",
      label, (long long)uniform_buffers, (long long)g_ctx.max_uniform_buffers);
  }
  if ((uint64_t)storage_buffers + uniform_buffers > g_ctx.max_bindings) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_pipeline_create(%s): %lld storage and %lld uniform buffers, and a layout on this "
      "device binds at most %lld buffers in all",
      label, (long long)storage_buffers, (long long)uniform_buffers,
      (long long)g_ctx.max_bindings);
  }
  if (push_constant_size > g_ctx.max_push_constant_size) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_pipeline_create(%s): %lld bytes of push constants, and the most on this device is %lld",
      label, (long long)push_constant_size, (long long)g_ctx.max_push_constant_size);
  }
  if (push_constant_size % 4 != 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_pipeline_create(%s): %lld bytes of push constants, and the size must be a multiple of 4",
      label, (long long)push_constant_size);
  }
  return 0;
}

/* FNV-1a, 64 bits. Only a first filter: a hit is confirmed by comparing the
 * layout and every byte of the code. */
static uint64_t hash_bytes(uint64_t h, const void *data, size_t size) {
  const unsigned char *p = (const unsigned char *)data;
  for (size_t i = 0; i < size; i++) {
    h ^= p[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

/* Record why a pipeline could not be made, with the operation and the reason
 * that gpu_rt_pipeline_create's error_out reports. Returns NULL. */
static gpu_core_pipeline *pipeline_failed(const char *label, const char *operation,
                                          const char *reason, VkResult r) {
  /* A shader the device does not take is a compile error, whatever result
   * the driver chose for it; memory and the device keep their own kinds. */
  long kind = gpu_result_kind(r);
  if (kind == GPU_CORE_ERROR) kind = GPU_CORE_COMPILE;
  gpu_record(kind, (long)r, operation, reason,
             "gpu_rt_pipeline_create(%s): %s failed: %s (VkResult %d)",
             label, operation, reason, (int)r);
  return NULL;
}

gpu_core_pipeline *gpu_core_pipeline_create(const void *spirv, size_t spirv_size,
                                            uint32_t storage_buffers,
                                            uint32_t push_constant_size,
                                            uint32_t uniform_buffers, const char *label) {
  const char *shown = label ? label : "unnamed";
  if (gpu_core_start() != 0) return NULL;
  if (check_layout(storage_buffers, push_constant_size, uniform_buffers, shown) != 0) return NULL;

  /* Vulkan reads the code as 32-bit words. Handing it anything else is
   * undefined behaviour in the driver, so it is refused here. */
  if (!spirv || spirv_size == 0 || spirv_size % 4 != 0) {
    return pipeline_failed(shown, "the SPIR-V size check",
                           "the code is empty or not a whole number of 32-bit words",
                           VK_SUCCESS);
  }

  VkResult r;
  const char *step;
  const GpuLayout *l = gpu_layout_get(storage_buffers, uniform_buffers, push_constant_size,
                                      &r, &step);
  if (!l) return pipeline_failed(shown, step, gpu_result_name(r), r);

  /* The cache: the same code with the same layout is the same pipeline. */
  const uint32_t key[3] = { storage_buffers, uniform_buffers, push_constant_size };
  uint64_t hash = hash_bytes(0xcbf29ce484222325ull, key, sizeof(key));
  hash = hash_bytes(hash, spirv, spirv_size);
  GpuPipeline *e;
  for (e = g_pipelines; e; e = e->next) {
    if (e->hash == hash && e->layout == l && e->spirv_size == spirv_size &&
        memcmp(e->spirv, spirv, spirv_size) == 0) {
      break;
    }
  }

  gpu_core_pipeline *p = calloc(1, sizeof(*p));
  if (!p) {
    /* Not a pipeline that failed: the binding for mruby raises NoMemoryError
     * for it, also with error_out. */
    gpu_record(GPU_CORE_NO_MEMORY, (long)VK_ERROR_OUT_OF_HOST_MEMORY, "allocating the handle",
               "out of host memory",
               "gpu_rt_pipeline_create(%s): allocating the handle failed: out of host memory "
               "(VkResult %d)", shown, (int)VK_ERROR_OUT_OF_HOST_MEMORY);
    return NULL;
  }
  /* The label is only a name, so it may be lost when there is no memory. */
  if (label) {
    size_t len = strlen(label) + 1;
    p->label = malloc(len);
    if (p->label) memcpy(p->label, label, len);
  }

  if (e) {
    /* One with no handle left was waiting for the batch to be destroyed.
     * It is in use again, so the sweep must leave it. */
    if (e->refs == 0) g_pipelines_unused--;
    e->refs++;
    p->shared = e;
    return p;
  }

  /* The caller's bytes may sit at any address; the words must be aligned.
   * The copy is kept, to compare later creations against. */
  e = calloc(1, sizeof(*e));
  uint32_t *words = malloc(spirv_size);
  if (!e || !words) {
    free(e);
    free(words);
    handle_free(p);
    return pipeline_failed(shown, "copying the SPIR-V", "out of host memory",
                           VK_ERROR_OUT_OF_HOST_MEMORY);
  }
  memcpy(words, spirv, spirv_size);
  e->generation = g_ctx.generation;
  e->layout = l;
  e->spirv = words;
  e->spirv_size = spirv_size;
  e->hash = hash;
  e->refs = 1;

  r = gpu_create_pipeline(words, spirv_size, l, &e->pipeline);
  if (r != VK_SUCCESS) {
    free(words);
    free(e);
    handle_free(p);
    return pipeline_failed(shown, "creating the compute pipeline", gpu_result_name(r), r);
  }

  e->next = g_pipelines;
  if (g_pipelines) g_pipelines->prev = e;
  g_pipelines = e;
  g_pipelines_len++;
  p->shared = e;
  return p;
}

void gpu_core_pipeline_release(gpu_core_pipeline *p) {
  if (!p) return;
  GpuPipeline *e = p->shared;
  handle_free(p);
  if (--e->refs > 0) return;             /* other handles share it */
  if (e->generation != g_ctx.generation) {
    /* The device went first, and the rest with it (gpu_pipelines_shutdown).
     * Another device may run now, whose cache this was never in. */
    free(e);
    return;
  }
  if (g_ctx.batch_recording && e->epoch == g_ctx.epoch) {
    /* The command buffer being recorded binds this pipeline. Destroying it
     * now would make that command buffer invalid; gpu_flush sweeps it once
     * the batch has run. Until then it stays in the cache, and a creation
     * that asks for it again takes it back. */
    g_pipelines_unused++;
    return;
  }
  pipeline_destroy(e);
}

long gpu_core_pipeline_count(void) {
  return (long)(g_pipelines_len - g_pipelines_unused);
}

void gpu_pipelines_sweep(void) {
  if (g_pipelines_unused == 0) return;
  for (GpuPipeline *e = g_pipelines, *next; e; e = next) {
    next = e->next;
    if (e->refs == 0) pipeline_destroy(e);
  }
  g_pipelines_unused = 0;
}

void gpu_pipelines_shutdown(void) {
  for (GpuPipeline *e = g_pipelines, *next; e; e = next) {
    next = e->next;
    vkDestroyPipeline(g_ctx.device, e->pipeline, NULL);
    e->pipeline = VK_NULL_HANDLE;
    e->layout = NULL;
    e->prev = e->next = NULL;
    free(e->spirv);
    e->spirv = NULL;
    /* One with no handle left has no owner; the others are freed by their
     * last handle's release, which now only frees the structs. */
    if (e->refs == 0) free(e);
  }
  g_pipelines = NULL;
  g_pipelines_len = 0;
  g_pipelines_unused = 0;
}

/* ---- Dispatch ---- */

/* Check the buffers given for one kind of binding against the layout. `first`
 * is the binding number of buffers[0]. */
static long check_buffers(const char *label, const char *kind,
                          GpuBuffer **buffers, uint32_t count, uint32_t expected,
                          uint32_t first, uint32_t usage, const char *usage_name) {
  if (count != expected || (expected > 0 && !buffers)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_dispatch(%s): %lld %s given, and the pipeline's layout binds %lld",
      label, (long long)(buffers ? count : 0), kind, (long long)expected);
  }
  for (uint32_t i = 0; i < count; i++) {
    if (!buffers[i]) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_rt_dispatch(%s): binding %lld has no buffer",
                           label, (long long)(uint32_t)(first + i));
    }
    const char *gone = gpu_buffer_gone(buffers[i]);
    if (gone) {
      return gpu_core_fail(GPU_CORE_ERROR,
        "gpu_rt_dispatch(%s): the buffer at binding %lld is gone: %s",
        label, (long long)(uint32_t)(first + i), gone);
    }
    if (!(buffers[i]->usage & usage)) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_rt_dispatch(%s): the buffer at binding %lld was not created with %s",
        label, (long long)(uint32_t)(first + i), usage_name);
    }
  }
  return 0;
}

long gpu_core_dispatch(const gpu_core_dispatch_desc *d) {
  if (!d || !d->pipeline) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_rt_dispatch: no pipeline");
  gpu_core_pipeline *p = d->pipeline;
  GpuPipeline *e = p->shared;
  const char *label = d->label ? d->label : (p->label ? p->label : "unnamed");

  if (g_ctx.initialized && e->generation != g_ctx.generation) {
    return gpu_core_fail(GPU_CORE_ERROR,
      "gpu_rt_dispatch(%s): the pipeline is gone: " GPU_BEFORE_SHUTDOWN, label);
  }
  if (e->pipeline == VK_NULL_HANDLE || !g_ctx.initialized) {
    return gpu_core_fail(GPU_CORE_ERROR,
      "gpu_rt_dispatch(%s): the pipeline was released, or the device is gone", label);
  }
  const GpuLayout *l = e->layout;
  if (check_buffers(label, "buffers", d->buffers, d->buffer_count, l->storage_buffers,
                    0, GPU_CORE_BUFFER_STORAGE, "GPU_RT_BUFFER_STORAGE") != 0 ||
      check_buffers(label, "uniform buffers", d->uniform_buffers, d->uniform_buffer_count,
                    l->uniform_buffers, l->storage_buffers,
                    GPU_CORE_BUFFER_UNIFORM, "GPU_RT_BUFFER_UNIFORM") != 0) {
    return -1;
  }
  for (uint32_t i = 0; i < d->uniform_buffer_count; i++) {
    if (d->uniform_buffers[i]->bytes > g_ctx.max_uniform_buffer_size) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_rt_dispatch(%s): the uniform buffer at binding %lld has %lld bytes, and the most "
        "on this device is %lld",
        label, (long long)(uint32_t)(l->storage_buffers + i),
        (long long)d->uniform_buffers[i]->bytes, (long long)g_ctx.max_uniform_buffer_size);
    }
  }
  if (d->push_constant_size > l->push_constant_size ||
      (d->push_constant_size > 0 && !d->push_constants)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_dispatch(%s): %d bytes of push constants, and the pipeline's layout has %d",
      label, (int)d->push_constant_size, (int)l->push_constant_size);
  }
  if (d->push_constant_size % 4 != 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_rt_dispatch(%s): %d bytes of push constants, and the size must be a multiple of 4",
      label, (int)d->push_constant_size);
  }

  if (gpu_dispatch_pipeline(e->pipeline, l, d->buffers, d->uniform_buffers,
                            d->push_constants, d->push_constant_size,
                            d->groups[0],
                            d->groups[1] ? d->groups[1] : 1,
                            d->groups[2] ? d->groups[2] : 1,
                            label) != 0) {
    return -1;
  }
  /* Marked after the call: the core may flush inside it (an empty descriptor
   * pool before recording, :eager mode after), and what matters to a later
   * release is whether the batch being recorded now binds this pipeline. */
  e->epoch = g_ctx.batch_recording ? g_ctx.epoch : 0;
  return 0;
}

/* ---- Sync ---- */

long gpu_core_sync(void)      { return gpu_flush(GPU_FLUSH_SYNC); }
long gpu_core_pending(void)   { return (long)g_ctx.batch_dispatches; }
long gpu_core_sync_mode(void) { return g_ctx.eager ? 1 : 0; }

long gpu_core_set_sync_mode(long eager) {
  if (!eager) {
    g_ctx.eager = 0;
    return 0;
  }
  g_ctx.eager = 1;
  return gpu_flush(GPU_FLUSH_SYNC_MODE);   /* nothing may stay queued once the mode says nothing is */
}

/* ---- Memory (gpu_buffer.c, "Memory and the GC") ---- */

static int64_t clamp(VkDeviceSize n) {
  return n > (VkDeviceSize)INT64_MAX ? INT64_MAX : (int64_t)n;
}

int64_t gpu_core_memory(long stat) {
  switch (stat) {
    case GPU_CORE_MEMORY_BYTES:        return clamp(g_ctx.mem_bytes);
    case GPU_CORE_MEMORY_BUFFERS:      return clamp(g_ctx.mem_buffers);
    case GPU_CORE_MEMORY_PEAK_BYTES:   return clamp(g_ctx.mem_peak);
    case GPU_CORE_MEMORY_HEAP_BYTES:   return clamp(g_ctx.mem_heap);
    case GPU_CORE_MEMORY_GC_THRESHOLD: return clamp(g_ctx.mem_gc_step);
    case GPU_CORE_MEMORY_GC_RUNS:      return clamp(g_ctx.gc_runs);
    case GPU_CORE_MEMORY_GC_RETRIES:   return clamp(g_ctx.gc_retries);
    case GPU_CORE_MEMORY_LIMIT:        return clamp(g_ctx.mem_limit);
    case GPU_CORE_MEMORY_POOL_BYTES:   return clamp(g_ctx.pool.bytes);
    case GPU_CORE_MEMORY_POOL_BUFFERS: return clamp(g_ctx.pool.count);
    case GPU_CORE_MEMORY_POOL_LIMIT:   return clamp(g_ctx.pool.limit);
    case GPU_CORE_MEMORY_POOL_HITS:    return clamp(g_ctx.pool.hits);
    case GPU_CORE_MEMORY_POOL_MISSES:  return clamp(g_ctx.pool.misses);
    case GPU_CORE_MEMORY_GC_STRESS:    return g_ctx.gc_stress;
    default:                           return -1;
  }
}

void gpu_core_set_gc_threshold(int64_t bytes) {
  g_ctx.gc_threshold_set = bytes >= 0;
  g_ctx.gc_threshold = bytes >= 0 ? (VkDeviceSize)bytes : 0;
  if (g_ctx.initialized) gpu_memory_configure();
}

void gpu_core_set_memory_limit(int64_t bytes) {
  g_ctx.mem_limit = bytes > 0 ? (VkDeviceSize)bytes : 0;
  if (g_ctx.initialized) gpu_memory_pool_clear();
}

void gpu_core_set_pool_limit(int64_t bytes) {
  g_ctx.pool_limit_set = bytes >= 0;
  g_ctx.pool_limit = bytes >= 0 ? (VkDeviceSize)bytes : 0;
  if (g_ctx.initialized) gpu_memory_configure();
}
