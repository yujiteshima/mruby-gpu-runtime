/* gpu_vulkan.c -- Vulkan initialization, pipelines, and the deferred batch.
 *
 * Moved from mruby-gpu-narray (src/gpu_vulkan.c), which had it from
 * yujiteshima/mruby-gpu. The initialization and dispatch logic is unchanged.
 * What stayed behind in narray is its own table of built-in pipelines: the
 * runtime makes the layout a gem describes, and does not know which shaders
 * use it.
 *
 * Core code (gpu_core.h): a failure is recorded in the last-error record and
 * returned as -1 or NULL, never raised.
 */
#include "gpu_core_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

GpuCtx g_ctx = {0};

/* ---- The profiler's hooks (gpu_core_internal.h) ----
 *
 * With none registered, the core calls hooks that do nothing. The binding sets
 * gpu_profiling, and may set it with no hooks there (a state closed, another
 * binding): a profile then records nothing, and the core calls nothing
 * through NULL. Testing for NULL where the hooks are called instead would
 * cost every dispatch a test, also with no profile running. */

static void no_batch_begin(VkCommandBuffer cmd) { (void)cmd; }
static int  no_batch_full(void) { return 0; }
static void no_dispatch(VkCommandBuffer cmd, uint32_t index, const char *label,
                        uint32_t group_x, uint32_t group_y, uint32_t group_z,
                        GpuBuffer **bufs, uint32_t num_storage,
                        GpuBuffer **uniforms, uint32_t num_uniform,
                        uint64_t record_start) {
  (void)cmd; (void)index; (void)label; (void)group_x; (void)group_y; (void)group_z;
  (void)bufs; (void)num_storage; (void)uniforms; (void)num_uniform;
  (void)record_start;
}
static void no_batch_done(GpuFlushReason why, uint64_t start, uint64_t end, int ok) {
  (void)why; (void)start; (void)end; (void)ok;
}
static void no_transfer(VkDeviceSize bytes, uint64_t start, uint64_t end) {
  (void)bytes; (void)start; (void)end;
}
static void no_shutdown(void) {}

static const gpu_core_profiler no_profiler = {
  no_batch_begin, no_batch_full, no_dispatch, no_batch_done, no_transfer, no_shutdown,
};

const gpu_core_profiler *gpu_profiler = &gpu_profile_core_hooks;
int gpu_profiling = 0;

void gpu_core_set_profiler(const gpu_core_profiler *profiler) {
  if (!profiler) {
    gpu_profiler = &gpu_profile_core_hooks;
    return;
  }
  if (!profiler->batch_begin || !profiler->batch_full || !profiler->dispatch ||
      !profiler->batch_done || !profiler->transfer || !profiler->shutdown) {
    profiler = &no_profiler;
    gpu_profiling = 0;
  }
  gpu_profiler = profiler;
}

/* macOS counts CLOCK_MONOTONIC in whole microseconds, and its
 * CLOCK_MONOTONIC_RAW in nanoseconds. Linux counts both in nanoseconds, and
 * only CLOCK_MONOTONIC follows the same rate as the rest of the system. */
#ifdef __APPLE__
#define GPU_PROFILE_CLOCK CLOCK_MONOTONIC_RAW
#else
#define GPU_PROFILE_CLOCK CLOCK_MONOTONIC
#endif

uint64_t gpu_profile_now(void) {
  struct timespec ts;
  clock_gettime(GPU_PROFILE_CLOCK, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Portability (MoltenVK on macOS) support. Absent on the Raspberry Pi's native
 * V3D driver, so everything below is gated on runtime extension detection and
 * has no effect there. Provide fallback macros for older SDK headers. */
#ifndef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
#define VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME "VK_KHR_portability_enumeration"
#endif
#ifndef VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
#define VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR 0x00000001
#endif
#define GPU_PORTABILITY_SUBSET_EXT "VK_KHR_portability_subset"

/* An extension that cannot be enumerated is treated as absent: the caller only
 * uses these to opt into optional behaviour, so failing closed is correct and
 * lets the Pi's plain path keep working. */
static int has_instance_ext(const char *name) {
  uint32_t count = 0;
  if (vkEnumerateInstanceExtensionProperties(NULL, &count, NULL) != VK_SUCCESS) return 0;
  if (count == 0) return 0;
  VkExtensionProperties *props = malloc(sizeof(VkExtensionProperties) * count);
  if (!props) return 0;
  vkEnumerateInstanceExtensionProperties(NULL, &count, props);
  int found = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (strcmp(props[i].extensionName, name) == 0) { found = 1; break; }
  }
  free(props);
  return found;
}

static int has_device_ext(VkPhysicalDevice dev, const char *name) {
  uint32_t count = 0;
  if (vkEnumerateDeviceExtensionProperties(dev, NULL, &count, NULL) != VK_SUCCESS) return 0;
  if (count == 0) return 0;
  VkExtensionProperties *props = malloc(sizeof(VkExtensionProperties) * count);
  if (!props) return 0;
  vkEnumerateDeviceExtensionProperties(dev, NULL, &count, props);
  int found = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (strcmp(props[i].extensionName, name) == 0) { found = 1; break; }
  }
  free(props);
  return found;
}

/* ---- Layouts ----
 *
 * A description is three numbers, so a layout is found by comparing them.
 * Storage buffers take bindings 0 .. storage_buffers - 1 and uniform buffers
 * the bindings after them, all in set 0. */

/* Descriptors of one type the pool should hold when the widest layout binds
 * `per_set` of them. */
static uint32_t pool_want(uint32_t per_set) {
  uint64_t full_batch = (uint64_t)per_set * GPU_MAX_DESC_SETS;
  uint64_t few_sets   = (uint64_t)per_set * GPU_POOL_MIN_SETS;
  uint64_t n = full_batch <= GPU_POOL_DESCRIPTORS ? full_batch
             : few_sets   >  GPU_POOL_DESCRIPTORS ? few_sets
             : GPU_POOL_DESCRIPTORS;
  return n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
}

GpuLayout *gpu_layout_get(uint32_t storage_buffers, uint32_t uniform_buffers,
                          uint32_t push_constant_size,
                          VkResult *result, const char **step) {
  *result = VK_SUCCESS;
  *step = NULL;
  for (GpuLayout *l = g_ctx.layouts; l; l = l->next) {
    if (l->storage_buffers == storage_buffers && l->uniform_buffers == uniform_buffers &&
        l->push_constant_size == push_constant_size) {
      return l;
    }
  }

  /* 64-bit: the two counts are each within a device limit, and some devices
   * report limits near UINT32_MAX. */
  uint64_t count = (uint64_t)storage_buffers + uniform_buffers;
  *step = "allocating the layout";
  *result = VK_ERROR_OUT_OF_HOST_MEMORY;
  if (count > UINT32_MAX / sizeof(VkWriteDescriptorSet)) return NULL;

  /* The scratch arrays gpu_dispatch_pipeline fills for one set. Grown here so
   * that a dispatch never allocates. */
  if (count > g_ctx.set_cap) {
    VkDescriptorBufferInfo *infos = realloc(g_ctx.set_infos, count * sizeof(*infos));
    if (!infos) return NULL;
    g_ctx.set_infos = infos;
    VkWriteDescriptorSet *writes = realloc(g_ctx.set_writes, count * sizeof(*writes));
    if (!writes) return NULL;
    g_ctx.set_writes = writes;
    g_ctx.set_cap = (uint32_t)count;
  }

  if (push_constant_size > g_ctx.push_scratch_cap) {
    unsigned char *scratch = realloc(g_ctx.push_scratch, push_constant_size);
    if (!scratch) return NULL;
    g_ctx.push_scratch = scratch;
    g_ctx.push_scratch_cap = push_constant_size;
  }

  GpuLayout *l = calloc(1, sizeof(*l));
  VkDescriptorSetLayoutBinding *bindings = malloc((count ? count : 1) * sizeof(*bindings));
  if (!l || !bindings) {
    free(l);
    free(bindings);
    return NULL;
  }
  l->storage_buffers = storage_buffers;
  l->uniform_buffers = uniform_buffers;
  l->push_constant_size = push_constant_size;

  for (uint32_t i = 0; i < (uint32_t)count; i++) {
    bindings[i] = (VkDescriptorSetLayoutBinding){
      .binding = i,
      .descriptorType = i < storage_buffers ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                            : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
    };
  }
  VkDescriptorSetLayoutCreateInfo dl_info = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    .bindingCount = (uint32_t)count,
    .pBindings = bindings
  };
  *step = "creating the descriptor-set layout";
  *result = vkCreateDescriptorSetLayout(g_ctx.device, &dl_info, NULL, &l->desc_layout);
  free(bindings);
  if (*result != VK_SUCCESS) {
    free(l);
    return NULL;
  }

  /* The range is exactly what the description says. A shader whose
   * push-constant block is larger than that does not fit the layout. */
  VkPushConstantRange push_range = {
    .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    .offset = 0,
    .size = push_constant_size
  };
  VkPipelineLayoutCreateInfo pl_info = {
    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    .setLayoutCount = 1,
    .pSetLayouts = &l->desc_layout,
    .pushConstantRangeCount = push_constant_size ? 1 : 0,
    .pPushConstantRanges = push_constant_size ? &push_range : NULL
  };
  *step = "creating the pipeline layout";
  *result = vkCreatePipelineLayout(g_ctx.device, &pl_info, NULL, &l->pipe_layout);
  if (*result != VK_SUCCESS) {
    vkDestroyDescriptorSetLayout(g_ctx.device, l->desc_layout, NULL);
    free(l);
    return NULL;
  }

  /* The pool has to hold sets of this layout. It is replaced, if it is too
   * small, when the next set is allocated (alloc_desc_set), not here: that
   * needs a flush, and creating a pipeline should not run the batch. */
  uint32_t want = pool_want(storage_buffers);
  if (want > g_ctx.want_storage) g_ctx.want_storage = want;
  want = pool_want(uniform_buffers);
  if (want > g_ctx.want_uniform) g_ctx.want_uniform = want;

  l->next = g_ctx.layouts;
  g_ctx.layouts = l;
  *step = NULL;
  return l;
}

/* ---- Pipelines ----
 *
 * A pipeline is created against a layout, so the caller only brings the
 * SPIR-V. Failures are returned rather than raised: mruby-gpu-narray builds
 * all of its pipelines at once and reports a missing or rejected shader only
 * when an operation needs it. */
VkResult gpu_create_pipeline(const uint32_t *code, size_t size, const GpuLayout *layout,
                             VkPipeline *out) {
  *out = VK_NULL_HANDLE;
  if (!g_ctx.initialized) return VK_ERROR_INITIALIZATION_FAILED;
  if (!layout) return VK_ERROR_UNKNOWN;

  VkShaderModuleCreateInfo sm_info = {
    .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    .codeSize = size,
    .pCode = code
  };
  VkShaderModule shader;
  VkResult r = vkCreateShaderModule(g_ctx.device, &sm_info, NULL, &shader);
  if (r != VK_SUCCESS) return r;

  VkComputePipelineCreateInfo cp_info = {
    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = shader,
      .pName = "main"
    },
    .layout = layout->pipe_layout
  };
  r = vkCreateComputePipelines(g_ctx.device, VK_NULL_HANDLE, 1, &cp_info, NULL, out);
  vkDestroyShaderModule(g_ctx.device, shader, NULL);
  if (r != VK_SUCCESS) *out = VK_NULL_HANDLE;
  return r;
}

/* ---- Deferred submission ----
 *
 * A dispatch is no longer a round trip. It is recorded into one long-lived
 * command buffer, followed by a memory barrier so the next dispatch sees its
 * writes, and nothing is submitted until the host actually needs a result:
 * a host read or write of a buffer the batch touches (gpu_core_buffer_map), a
 * descriptor pool that has run dry, an explicit GPU.sync, or shutdown. Then
 * gpu_flush ends the command buffer, submits it once, waits once, and resets
 * the pool for the next batch.
 *
 * `a * 2 + 1 - 3 + 4` therefore costs four dispatches and one wait instead of
 * four waits; an FFT's log2(n) passes cost one wait instead of log2(n).
 * GPU.sync_mode = :eager flushes after every dispatch -- the pre-batching
 * behaviour, kept so the two can be measured against each other.
 *
 * A buffer remembers the epoch (batch number) it was last bound in. That is
 * how gpu_core_buffer_map knows whether a flush is due, and how the GC
 * finalizer (gpu_core_buffer_release) knows a buffer must outlive its Ruby
 * owner until the batch has run. */

static long batch_begin(const char *op) {
  if (g_ctx.batch_recording) return 0;
  VkCommandBufferBeginInfo begin = {
    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
  };
  /* The pool was created with RESET_COMMAND_BUFFER_BIT, so beginning a
   * command buffer that has already been submitted resets it implicitly. */
  VkResult r = vkBeginCommandBuffer(g_ctx.batch_cmd, &begin);
  if (r != VK_SUCCESS) return gpu_fail_vk(r, "vkBeginCommandBuffer", op);
  g_ctx.batch_recording = 1;
  if (gpu_profiling) gpu_profiler->batch_begin(g_ctx.batch_cmd);
  return 0;
}

/* A descriptor pool for GPU_MAX_DESC_SETS sets and the given number of
 * descriptors of each type. */
static VkResult create_desc_pool(uint32_t storage, uint32_t uniform, VkDescriptorPool *out) {
  VkDescriptorPoolSize sizes[2];
  uint32_t count = 0;
  if (storage) sizes[count++] = (VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storage};
  if (uniform) sizes[count++] = (VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, uniform};
  VkDescriptorPoolCreateInfo dp_info = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
    .maxSets = GPU_MAX_DESC_SETS,
    .poolSizeCount = count,
    .pPoolSizes = sizes
  };
  return vkCreateDescriptorPool(g_ctx.device, &dp_info, NULL, out);
}

/* One descriptor set from the pool. A full pool just means the batch is
 * flushed a little early: the sets it held are released by the reset. A pool
 * that is too small for the layouts created since it was made is replaced
 * first, which also needs the batch to have run. */
static long alloc_desc_set(const GpuLayout *layout, const char *op, VkDescriptorSet *out) {
  if (g_ctx.pool_storage < g_ctx.want_storage || g_ctx.pool_uniform < g_ctx.want_uniform) {
    /* The recorded dispatches use sets of the old pool. */
    if (gpu_flush(GPU_FLUSH_DESC_SETS) != 0) return -1;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult pr = create_desc_pool(g_ctx.want_storage, g_ctx.want_uniform, &pool);
    if (pr != VK_SUCCESS) return gpu_fail_vk(pr, "vkCreateDescriptorPool", op);
    vkDestroyDescriptorPool(g_ctx.device, g_ctx.desc_pool, NULL);
    g_ctx.desc_pool = pool;
    g_ctx.pool_storage = g_ctx.want_storage;
    g_ctx.pool_uniform = g_ctx.want_uniform;
  }
  if (g_ctx.batch_sets >= GPU_MAX_DESC_SETS ||
      layout->storage_buffers > g_ctx.pool_storage - g_ctx.batch_storage ||
      layout->uniform_buffers > g_ctx.pool_uniform - g_ctx.batch_uniform) {
    if (gpu_flush(GPU_FLUSH_DESC_SETS) != 0) return -1;
  }
  VkDescriptorSetAllocateInfo dsai = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    .descriptorPool = g_ctx.desc_pool,
    .descriptorSetCount = 1,
    .pSetLayouts = &layout->desc_layout
  };
  VkDescriptorSet set = VK_NULL_HANDLE;
  VkResult r = vkAllocateDescriptorSets(g_ctx.device, &dsai, &set);
  if (r == VK_ERROR_FRAGMENTED_POOL
#ifdef VK_ERROR_OUT_OF_POOL_MEMORY
      || r == VK_ERROR_OUT_OF_POOL_MEMORY
#endif
  ) {
    /* Our count and the driver's disagree; a flush resets the pool either way. */
    if (gpu_flush(GPU_FLUSH_DESC_SETS) != 0) return -1;
    r = vkAllocateDescriptorSets(g_ctx.device, &dsai, &set);
  }
  if (r != VK_SUCCESS) return gpu_fail_vk(r, "vkAllocateDescriptorSets", op);
  g_ctx.batch_sets++;
  g_ctx.batch_storage += layout->storage_buffers;
  g_ctx.batch_uniform += layout->uniform_buffers;
  *out = set;
  return 0;
}

long gpu_dispatch_pipeline(
    VkPipeline pipeline, const GpuLayout *layout,
    GpuBuffer **bufs, GpuBuffer **uniforms,
    const void *push_data, uint32_t push_size,
    uint32_t group_x, uint32_t group_y, uint32_t group_z,
    const char *label)
{
  /* When a GPU.profile block runs, the host time this dispatch takes to record. */
  const uint64_t record_start = gpu_profiling ? gpu_profile_now() : 0;

  /* Exceeding maxComputeWorkGroupCount is invalid usage, and what happens is
   * up to the driver: lavapipe runs the dispatch anyway and returns the right
   * answer, so the limit is easy to miss in testing, while a driver bounded by
   * a hardware register can clamp or fault instead. Reject it here rather than
   * let the answer depend on which GPU the code lands on. */
  if (group_x > g_ctx.max_workgroups) {
    /* Widened to 64 bits first: the element count overflows uint32_t on
     * devices that report a workgroup limit in the billions. */
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "array too large for one dispatch: %lld workgroups needed, device allows %lld "
      "(about %lld elements)",
      (long long)group_x, (long long)g_ctx.max_workgroups,
      (long long)g_ctx.max_workgroups * 256);
  }
  if (pipeline == VK_NULL_HANDLE) {
    return gpu_core_fail(GPU_CORE_ERROR, "dispatch of a pipeline that was never created");
  }
  const uint32_t num_storage = layout->storage_buffers;
  const uint32_t num_buffers = num_storage + layout->uniform_buffers;

  /* Keep the batch within its push-constant budget (GPU_BATCH_PUSH_BYTES).
   * A flush here is one more early sync point. */
  if (push_size > 0) {
    uint32_t block = push_size > g_ctx.batch_push_max ? push_size : g_ctx.batch_push_max;
    uint32_t first = g_ctx.batch_push_bytes ? g_ctx.batch_push_first : block;
    /* Where this block would end, counted as in the comment at the macro. */
    uint64_t end = (uint64_t)g_ctx.batch_push_bytes + block - first + block;
    if (end > GPU_BATCH_PUSH_BYTES && gpu_flush(GPU_FLUSH_PUSH_CONSTANTS) != 0) return -1;
  }
  /* And within the profiler's timestamp queries (GPU_PROFILE_QUERIES), which
   * the descriptor sets below always run out before. */
  if (gpu_profiling && gpu_profiler->batch_full() && gpu_flush(GPU_FLUSH_QUERIES) != 0) {
    return -1;
  }

  /* What a Vulkan failure below is reported under: the same prefix as the
   * checks in gpu_core_dispatch. */
  char op[96];
  snprintf(op, sizeof(op), "gpu_rt_dispatch(%s)", label ? label : "unnamed");

  VkDescriptorSet desc_set = VK_NULL_HANDLE;
  if (alloc_desc_set(layout, op, &desc_set) != 0) return -1;

  /* One write per binding: storage buffers first, then uniform buffers. The
   * arrays are as wide as the widest layout (gpu_layout_get). */
  VkDescriptorBufferInfo *buf_infos = g_ctx.set_infos;
  VkWriteDescriptorSet *writes = g_ctx.set_writes;
  for (uint32_t i = 0; i < num_buffers; i++) {
    GpuBuffer *b = i < num_storage ? bufs[i] : uniforms[i - num_storage];
    buf_infos[i] = (VkDescriptorBufferInfo){b->buffer, 0, b->bytes};
    writes[i] = (VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = desc_set,
      .dstBinding = i,
      .descriptorCount = 1,
      .descriptorType = i < num_storage ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                        : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &buf_infos[i]
    };
  }
  vkUpdateDescriptorSets(g_ctx.device, num_buffers, writes, 0, NULL);

  if (batch_begin(op) != 0) return -1;
  VkCommandBuffer cmd = g_ctx.batch_cmd;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
    layout->pipe_layout, 0, 1, &desc_set, 0, NULL);
  if (push_size > 0) {
    if (push_size > g_ctx.batch_push_max) {
      /* The first block of this size in the batch is pushed twice: first
       * with every bit inverted, then as it is. Mesa V3DV (25.2.8) ignores a
       * vkCmdPushConstants whose bytes equal what it already holds, and
       * forgets to note that the block grew. All zeroes at the start of a
       * command buffer, or a block whose start repeats a smaller one and
       * whose rest is zero, would then be only partly copied for a shader
       * that indexes its push constants, which reads stale bytes instead.
       * One of two blocks that differ in every byte cannot be ignored. */
      const unsigned char *src = (const unsigned char *)push_data;
      for (uint32_t i = 0; i < push_size; i++) g_ctx.push_scratch[i] = (unsigned char)~src[i];
      vkCmdPushConstants(cmd, layout->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
        0, push_size, g_ctx.push_scratch);
    }
    vkCmdPushConstants(cmd, layout->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
      0, push_size, push_data);
  }
  vkCmdDispatch(cmd, group_x, group_y, group_z);
  if (gpu_profiling) {
    gpu_profiler->dispatch(cmd, g_ctx.batch_dispatches, label, group_x, group_y, group_z,
                           bufs, num_storage, uniforms, layout->uniform_buffers,
                           record_start);
  }
  if (push_size > 0) {
    /* After a flush above, or in alloc_desc_set, both numbers are 0 again. */
    if (push_size > g_ctx.batch_push_max) g_ctx.batch_push_max = push_size;
    if (g_ctx.batch_push_bytes == 0) g_ctx.batch_push_first = g_ctx.batch_push_max;
    g_ctx.batch_push_bytes += g_ctx.batch_push_max;
  }

  /* Make this dispatch's writes visible to whatever is recorded next. One
   * global barrier per dispatch is coarser than tracking buffers one by one,
   * but it costs nothing next to the submit + fence wait it replaces. */
  VkMemoryBarrier barrier = {
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
  };
  vkCmdPipelineBarrier(cmd,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    0, 1, &barrier, 0, NULL, 0, NULL);

  for (uint32_t i = 0; i < num_storage; i++) bufs[i]->epoch = g_ctx.epoch;
  for (uint32_t i = num_storage; i < num_buffers; i++) uniforms[i - num_storage]->epoch = g_ctx.epoch;
  g_ctx.batch_dispatches++;

  if (g_ctx.eager) return gpu_flush(GPU_FLUSH_EAGER);
  return 0;
}

/* Free what the GC could not: buffers whose owners died while a batch still
 * referenced them. Only called once no work is pending. They go to the pool,
 * like any freed buffer, unless `reuse` is 0. */
static void bury_graveyard(int reuse) {
  for (size_t i = 0; i < g_ctx.graveyard_len; i++) {
    gpu_buffer_free_now(g_ctx.graveyard[i], reuse);
  }
  g_ctx.graveyard_len = 0;
  g_ctx.graveyard_bytes = 0;
}

long gpu_flush(GpuFlushReason why) {
  if (!g_ctx.initialized) return 0;
  VkResult r = VK_SUCCESS;
  const char *step = NULL;
  int gpu_done = 1;   /* the GPU is known to be done with the batch's buffers */

  if (g_ctx.batch_recording) {
    /* The wait GPU.profile shows: from the end of recording until the fence. */
    const uint64_t wait_start = gpu_profiling ? gpu_profile_now() : 0;
    step = "vkEndCommandBuffer";
    r = vkEndCommandBuffer(g_ctx.batch_cmd);
    if (r == VK_SUCCESS) {
      VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &g_ctx.batch_cmd
      };
      step = "vkQueueSubmit";
      r = vkQueueSubmit(g_ctx.queue, 1, &si, g_ctx.batch_fence);
    }
    if (r == VK_SUCCESS) {
      /* Without this check a lost device returns immediately and the caller
       * reads whatever is in the buffer as a valid result. */
      step = "vkWaitForFences";
      r = vkWaitForFences(g_ctx.device, 1, &g_ctx.batch_fence, VK_TRUE, UINT64_MAX);
      if (r == VK_SUCCESS) {
        vkResetFences(g_ctx.device, 1, &g_ctx.batch_fence);
      } else {
        /* The batch was submitted and the wait failed (the host or the
         * device out of memory, or the device lost), so the GPU may still
         * be at work on it. Wait for the queue instead. If that fails too,
         * the buffers of the batch must not be handed out again. */
        gpu_done = vkQueueWaitIdle(g_ctx.queue) == VK_SUCCESS;
        if (gpu_done) vkResetFences(g_ctx.device, 1, &g_ctx.batch_fence);
      }
    }
    if (gpu_profiling) gpu_profiler->batch_done(why, wait_start, gpu_profile_now(), r == VK_SUCCESS);
    /* Whatever happened, this command buffer is spent; the next batch_begin
     * resets it. */
    g_ctx.batch_recording = 0;
  }

  /* No work is pending from here on (either it completed or it never left
   * the host), so the sets and the graveyard can go. */
  g_ctx.batch_dispatches = 0;
  g_ctx.batch_push_bytes = 0;
  g_ctx.batch_push_max = 0;
  g_ctx.batch_push_first = 0;
  if (g_ctx.batch_sets > 0) {
    vkResetDescriptorPool(g_ctx.device, g_ctx.desc_pool, 0);
    g_ctx.batch_sets = 0;
    g_ctx.batch_storage = 0;
    g_ctx.batch_uniform = 0;
  }
  g_ctx.epoch++;
  bury_graveyard(gpu_done);
  gpu_pipelines_sweep();

  if (step && r != VK_SUCCESS) return gpu_fail_vk(r, step, "running the batch");
  return 0;
}

long gpu_sync_buffer(GpuBuffer *buf) {
  if (g_ctx.batch_recording && buf->epoch == g_ctx.epoch) return gpu_flush(GPU_FLUSH_BUFFER);
  return 0;
}

/* ---- Devices ----
 *
 * Which physical device the context runs on is decided once, when the device
 * starts (gpu_init), from the first of these that says something:
 *
 *   1. GPU.device = index or name, called before the first GPU operation;
 *   2. the environment variable MRUBY_GPU_DEVICE, an index or a name, so a
 *      script that makes no choice runs unchanged on another device;
 *   3. the first device that is not a CPU (a software rasterizer such as
 *      llvmpipe), or device 0 when every device is one.
 *
 * An index is the position in vkEnumeratePhysicalDevices' answer, which is
 * also the order of GPU.devices. A name matches a device whose name is equal
 * to it, ignoring case, and otherwise a device whose name contains it; with
 * several matches the lowest index wins. Listing and choosing need only the
 * instance, so neither starts the device.
 *
 * Once the device has started it cannot change: buffers and pipelines of
 * every GPU gem live on it. Choosing the device already in use is accepted,
 * and anything else fails. */

#define GPU_DEVICE_ENV "MRUBY_GPU_DEVICE"
#define GPU_GC_STRESS_ENV "GPU_CORE_GC_STRESS"   /* read in gpu_init */

static long instance_ensure(void) {
  if (g_ctx.instance_ready) return 0;
  VkApplicationInfo app_info = {
    .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    .pApplicationName = "mruby-gpu-runtime",
    .apiVersion = VK_API_VERSION_1_1
  };
  /* Opt into portability enumeration if the loader exposes it (macOS/MoltenVK).
   * On the Pi this extension is absent, so we take the plain path. */
  const char *inst_exts[1];
  uint32_t inst_ext_count = 0;
  VkInstanceCreateFlags inst_flags = 0;
  if (has_instance_ext(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    inst_exts[inst_ext_count++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  VkInstanceCreateInfo inst_info = {
    .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    .pApplicationInfo = &app_info,
    .flags = inst_flags,
    .enabledExtensionCount = inst_ext_count,
    .ppEnabledExtensionNames = inst_ext_count ? inst_exts : NULL
  };
  VkResult r = vkCreateInstance(&inst_info, NULL, &g_ctx.instance);
  if (r != VK_SUCCESS) return gpu_fail_vk(r, "vkCreateInstance", "starting Vulkan");
  g_ctx.instance_ready = 1;
  return 0;
}

/* The instance's physical devices, in a malloc'ed array the caller frees,
 * or NULL. */
static VkPhysicalDevice *physical_devices(uint32_t *count) {
  if (instance_ensure() != 0) return NULL;
  uint32_t dev_count = 0;
  VkResult count_r = vkEnumeratePhysicalDevices(g_ctx.instance, &dev_count, NULL);
  if (count_r != VK_SUCCESS) {
    gpu_fail_vk(count_r, "vkEnumeratePhysicalDevices", "listing the Vulkan devices");
    return NULL;
  }
  if (dev_count == 0) {
    gpu_core_fail(GPU_CORE_DEVICE,
      "no Vulkan physical device found (is a Vulkan driver installed?)");
    return NULL;
  }
  VkPhysicalDevice *devs = malloc(sizeof(VkPhysicalDevice) * dev_count);
  if (!devs) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "out of memory enumerating devices");
    return NULL;
  }
  VkResult dev_r = vkEnumeratePhysicalDevices(g_ctx.instance, &dev_count, devs);
  /* VK_INCOMPLETE means a device appeared between the two calls; the ones
   * returned are valid. */
  if ((dev_r != VK_SUCCESS && dev_r != VK_INCOMPLETE) || dev_count == 0) {
    free(devs);
    gpu_fail_vk(dev_r == VK_SUCCESS ? VK_ERROR_INITIALIZATION_FAILED : dev_r,
                "vkEnumeratePhysicalDevices", "listing the Vulkan devices");
    return NULL;
  }
  *count = dev_count;
  return devs;
}

GpuDeviceEntry *gpu_devices_list(uint32_t *count) {
  VkPhysicalDevice *devs = physical_devices(count);
  if (!devs) return NULL;
  GpuDeviceEntry *entries = malloc(sizeof(GpuDeviceEntry) * *count);
  if (!entries) {
    free(devs);
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "out of memory enumerating devices");
    return NULL;
  }
  for (uint32_t i = 0; i < *count; i++) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    memcpy(entries[i].name, p.deviceName, sizeof(entries[i].name));
    entries[i].name[sizeof(entries[i].name) - 1] = '\0';
    entries[i].type = p.deviceType;
  }
  free(devs);
  return entries;
}

const char *gpu_device_type_name(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "cpu";
    default:                                     return "other";
  }
}

static char lower(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c; }

/* Whether `hay` contains `needle`, ignoring ASCII case; with `whole`, whether
 * they are equal. */
static int name_matches(const char *hay, const char *needle, int whole) {
  size_t hn = strlen(hay), nn = strlen(needle);
  if (nn == 0 || nn > hn || (whole && nn != hn)) return 0;
  for (size_t at = 0; at + nn <= hn; at++) {
    size_t i = 0;
    while (i < nn && lower(hay[at + i]) == lower(needle[i])) i++;
    if (i == nn) return 1;
    if (whole) break;
  }
  return 0;
}

/* The index of the device `name` means, or -1. */
static int device_by_name(const GpuDeviceEntry *entries, uint32_t count, const char *name) {
  for (int whole = 1; whole >= 0; whole--) {
    for (uint32_t i = 0; i < count; i++) {
      if (name_matches(entries[i].name, name, whole)) return (int)i;
    }
  }
  return -1;
}

/* Add to a message that is cut at `size` bytes. */
static void cat(char *buf, size_t size, size_t *at, const char *format, ...) GPU_CORE_PRINTF(4, 5);
static void cat(char *buf, size_t size, size_t *at, const char *format, ...) {
  if (*at + 1 >= size) return;
  va_list ap;
  va_start(ap, format);
  int n = vsnprintf(buf + *at, size - *at, format, ap);
  va_end(ap);
  if (n < 0) return;
  *at = (size_t)n < size - *at ? *at + (size_t)n : size - 1;
}

/* Free `entries` and record a failure of `kind` with `what` followed by the
 * list of devices, so the message shows what could have been chosen.
 * Returns -1. */
static long fail_with_devices(long kind, const char *what,
                              GpuDeviceEntry *entries, uint32_t count) {
  char msg[GPU_CORE_MESSAGE_SIZE];
  size_t at = 0;
  msg[0] = '\0';
  cat(msg, sizeof(msg), &at, "%s The devices are:", what);
  for (uint32_t i = 0; i < count; i++) {
    cat(msg, sizeof(msg), &at, "%s %u: \"%s\" (%s)", i ? "," : "", (unsigned)i,
        entries[i].name, gpu_device_type_name(entries[i].type));
  }
  free(entries);
  return gpu_core_fail(kind, "%s", msg);
}

/* The device used when GPU.device= has said nothing: MRUBY_GPU_DEVICE, or
 * the first device that is not a CPU, in *chosen. Fails, after freeing
 * `entries`, when the variable matches no device. */
static long default_device(GpuDeviceEntry *entries, uint32_t count, uint32_t *chosen) {
  const char *env = getenv(GPU_DEVICE_ENV);
  if (env && env[0] != '\0') {
    int found = -1;
    if (strspn(env, "0123456789") == strlen(env)) {
      unsigned long n = strtoul(env, NULL, 10);
      if (strlen(env) <= 9 && n < count) found = (int)n;
    } else {
      found = device_by_name(entries, count, env);
    }
    if (found < 0) {
      char what[256];
      snprintf(what, sizeof(what),
        "no Vulkan device matches the environment variable " GPU_DEVICE_ENV "=%.100s.", env);
      return fail_with_devices(GPU_CORE_DEVICE, what, entries, count);
    }
    *chosen = (uint32_t)found;
    return 0;
  }
  /* Prefer a real GPU over a software rasterizer. The Pi exposes both V3D
   * (hardware) and llvmpipe (CPU); pick the first non-CPU device so compute
   * actually runs on the GPU. Falls back to the first device if every device
   * is CPU-type. */
  *chosen = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (entries[i].type != VK_PHYSICAL_DEVICE_TYPE_CPU) {
      *chosen = i;
      break;
    }
  }
  return 0;
}

long gpu_device_choose(int by_index, int64_t index, const char *name) {
  uint32_t count = 0;
  GpuDeviceEntry *entries = gpu_devices_list(&count);
  if (!entries) return -1;
  uint32_t chosen;
  char what[320];   /* the longest message below is 259 bytes */

  if (by_index) {
    if (index < 0 || (uint64_t)index >= count) {
      snprintf(what, sizeof(what), "GPU.device = %lld: no Vulkan device has this index.",
               (long long)index);
      return fail_with_devices(GPU_CORE_ARGUMENT, what, entries, count);
    }
    chosen = (uint32_t)index;
  } else if (name) {
    int found = device_by_name(entries, count, name);
    if (found < 0) {
      snprintf(what, sizeof(what), "GPU.device = \"%.100s\": no Vulkan device has this name.",
               name);
      return fail_with_devices(GPU_CORE_ARGUMENT, what, entries, count);
    }
    chosen = (uint32_t)found;
  } else {
    /* nil forgets an earlier choice even when the default then turns out to
     * be an MRUBY_GPU_DEVICE that matches nothing: the start reports that. */
    if (!g_ctx.initialized) g_ctx.choice_set = 0;
    if (default_device(entries, count, &chosen) != 0) return -1;
  }

  if (g_ctx.initialized && chosen != g_ctx.device_index) {
    snprintf(what, sizeof(what),
      "GPU.device=: the device has already started on %u: \"%.100s\", and cannot change to "
      "%u. Choose before the first GPU operation, or set " GPU_DEVICE_ENV ".",
      (unsigned)g_ctx.device_index,
      g_ctx.device_index < count ? entries[g_ctx.device_index].name : "?", (unsigned)chosen);
    return fail_with_devices(GPU_CORE_ERROR, what, entries, count);
  }
  free(entries);
  g_ctx.choice_set = (by_index || name) ? 1 : 0;
  g_ctx.choice_index = chosen;
  return 0;
}

/* ---- Features ----
 *
 * What gpu_core_has_feature (gpu_rt_context_has_feature) and GPU.info[:features]
 * answer. Two of the
 * four need nothing turned on, and the other two are turned on at device
 * creation whenever the device has them, so that a gem can rely on a "yes":
 *
 *   storage_8bit     VK_KHR_8bit_storage with storageBuffer8BitAccess; the
 *                    extension and the feature are enabled. (A Vulkan 1.2
 *                    device has the feature in core, but the instance asks
 *                    for 1.1, where it is reached through the extension.)
 *   timestamp_query  the compute queue family has timestampValidBits, and
 *                    timestampPeriod is positive. Nothing to enable.
 *   subgroups        VkPhysicalDeviceSubgroupProperties: the compute stage
 *                    with at least the basic operations. Nothing to enable.
 *   memory_budget    VK_EXT_memory_budget; the extension is enabled.
 *
 * Fallback names for SDK headers that predate an extension, as above. */
#define GPU_8BIT_STORAGE_EXT  "VK_KHR_8bit_storage"
#define GPU_MEMORY_BUDGET_EXT "VK_EXT_memory_budget"

/* ---- Init ---- */
long gpu_init(void) {
  if (g_ctx.initialized) return 0;
  /* A half-built context cannot be reused, and retrying would leak everything
   * the failed attempt created -- once per operation, since initialization is
   * lazy. One attempt per process; fix the environment and restart. */
  if (g_ctx.init_failed) {
    return gpu_core_fail(GPU_CORE_DEVICE,
      "GPU initialization already failed in this process and is not retried");
  }

  /* Instance and physical device. Nothing here leaves anything half-built
   * (the instance is kept and reused), so a failure up to the device's
   * creation can be retried, for example after choosing another device. */
  uint32_t dev_count = 0;
  GpuDeviceEntry *entries = gpu_devices_list(&dev_count);
  if (!entries) return -1;
  uint32_t dev_index = g_ctx.choice_index;
  if (!g_ctx.choice_set && default_device(entries, dev_count, &dev_index) != 0) return -1;
  free(entries);
  VkPhysicalDevice *devs = physical_devices(&dev_count);
  if (!devs) return -1;
  if (dev_index >= dev_count) {
    free(devs);
    return gpu_core_fail(GPU_CORE_DEVICE,
      "the chosen Vulkan device %d is gone; %d devices are left", (int)dev_index, (int)dev_count);
  }
  g_ctx.physical_device = devs[dev_index];
  g_ctx.device_index = dev_index;
  free(devs);

  /* Remember the dispatch limit, so an oversized array is reported rather
   * than silently truncated (see gpu_dispatch_pipeline). */
  VkPhysicalDeviceProperties dev_props;
  vkGetPhysicalDeviceProperties(g_ctx.physical_device, &dev_props);
  g_ctx.max_workgroups = dev_props.limits.maxComputeWorkGroupCount[0];
  g_ctx.device_type = dev_props.deviceType;

  /* What one layout may bind (gpu_core_pipeline_create checks a description
   * against these). All of a layout's bindings are in one set and one stage,
   * so the smaller of the per-set and the per-stage limit counts. */
  const VkPhysicalDeviceLimits *lim = &dev_props.limits;
  g_ctx.max_bindings = lim->maxPerStageResources;
  g_ctx.max_storage_buffers = lim->maxPerStageDescriptorStorageBuffers;
  if (lim->maxDescriptorSetStorageBuffers < g_ctx.max_storage_buffers) {
    g_ctx.max_storage_buffers = lim->maxDescriptorSetStorageBuffers;
  }
  if (g_ctx.max_bindings < g_ctx.max_storage_buffers) g_ctx.max_storage_buffers = g_ctx.max_bindings;
  g_ctx.max_uniform_buffers = lim->maxPerStageDescriptorUniformBuffers;
  if (lim->maxDescriptorSetUniformBuffers < g_ctx.max_uniform_buffers) {
    g_ctx.max_uniform_buffers = lim->maxDescriptorSetUniformBuffers;
  }
  if (g_ctx.max_bindings < g_ctx.max_uniform_buffers) g_ctx.max_uniform_buffers = g_ctx.max_bindings;
  g_ctx.max_push_constant_size = lim->maxPushConstantsSize & ~3u;   /* a range is whole words */
  g_ctx.max_uniform_buffer_size = lim->maxUniformBufferRange;
  /* A storage buffer is bound whole, so this bounds a buffer's size, and
   * gpu_buffer_create_bytes checks it (gpu_storage_buffer_max). */
  g_ctx.max_storage_buffer_size = lim->maxStorageBufferRange;

  /* Queue Family (compute) */
  uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.physical_device, &qf_count, NULL);
  VkQueueFamilyProperties *qf_props = malloc(sizeof(VkQueueFamilyProperties) * qf_count);
  if (!qf_props) {
    return gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "out of memory enumerating queue families");
  }
  vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.physical_device, &qf_count, qf_props);
  int have_compute = 0;
  uint32_t timestamp_valid_bits = 0;
  g_ctx.queue_family = 0;
  for (uint32_t i = 0; i < qf_count; i++) {
    if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      g_ctx.queue_family = i;
      timestamp_valid_bits = qf_props[i].timestampValidBits;
      have_compute = 1;
      break;
    }
  }
  free(qf_props);
  if (!have_compute) {
    return gpu_core_fail(GPU_CORE_DEVICE,
      "device '%s' has no compute-capable queue family", dev_props.deviceName);
  }

  /* Features (see "Features" above). The structs chained below need a
   * device that speaks Vulkan 1.1; an older one reports none of them. */
  int features[GPU_CORE_FEATURE_COUNT] = {0};
  uint32_t subgroup_size = 0;
  int have_8bit = 0, have_budget = 0;
  features[GPU_CORE_FEATURE_TIMESTAMP_QUERY] =
    timestamp_valid_bits != 0 && dev_props.limits.timestampPeriod > 0.0f;
  if (dev_props.apiVersion >= VK_API_VERSION_1_1) {
    VkPhysicalDeviceSubgroupProperties subgroup = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
    };
    VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &subgroup
    };
    vkGetPhysicalDeviceProperties2(g_ctx.physical_device, &props2);
    if ((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) &&
        subgroup.subgroupSize > 0) {
      features[GPU_CORE_FEATURE_SUBGROUPS] = 1;
      subgroup_size = subgroup.subgroupSize;
    }
#ifdef VK_KHR_8bit_storage
    if (has_device_ext(g_ctx.physical_device, GPU_8BIT_STORAGE_EXT)) {
      VkPhysicalDevice8BitStorageFeaturesKHR f8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR
      };
      VkPhysicalDeviceFeatures2 feats2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f8
      };
      vkGetPhysicalDeviceFeatures2(g_ctx.physical_device, &feats2);
      have_8bit = f8.storageBuffer8BitAccess == VK_TRUE;
    }
#endif
    have_budget = has_device_ext(g_ctx.physical_device, GPU_MEMORY_BUDGET_EXT);
  }
  features[GPU_CORE_FEATURE_STORAGE_8BIT] = have_8bit;
  features[GPU_CORE_FEATURE_MEMORY_BUDGET] = have_budget;

  /* The heap that buffers come from, for the early GC (gpu_buffer.c, "Memory
   * and the GC"): the heap of the first memory type a buffer can use, which
   * is the one gpu_buffer_create_bytes picks unless a buffer's requirements
   * rule it out. Where the device reports a budget (VK_EXT_memory_budget),
   * and it is smaller than the heap, the budget counts: it is what this
   * process can expect to get. It is read once, here. */
  VkDeviceSize mem_heap = 0;
  {
    VkPhysicalDeviceMemoryProperties2 mem2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
    };
#ifdef VK_EXT_memory_budget
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
    };
    if (have_budget) mem2.pNext = &budget;
#endif
    if (dev_props.apiVersion >= VK_API_VERSION_1_1) {
      vkGetPhysicalDeviceMemoryProperties2(g_ctx.physical_device, &mem2);
    } else {
      vkGetPhysicalDeviceMemoryProperties(g_ctx.physical_device, &mem2.memoryProperties);
    }
    const VkPhysicalDeviceMemoryProperties *mp = &mem2.memoryProperties;
    const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      if ((mp->memoryTypes[i].propertyFlags & want) != want) continue;
      uint32_t heap = mp->memoryTypes[i].heapIndex;
      mem_heap = mp->memoryHeaps[heap].size;
#ifdef VK_EXT_memory_budget
      if (have_budget && budget.heapBudget[heap] > 0 && budget.heapBudget[heap] < mem_heap) {
        mem_heap = budget.heapBudget[heap];
      }
#endif
      break;
    }
  }

  /* From here a failure leaves a device or its objects behind. */
  g_ctx.init_failed = 1;   /* cleared only on the success path at the end */

  /* Device + Queue */
  float priority = 1.0f;
  VkDeviceQueueCreateInfo q_info = {
    .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    .queueFamilyIndex = g_ctx.queue_family,
    .queueCount = 1,
    .pQueuePriorities = &priority
  };
  /* If the device advertises VK_KHR_portability_subset it MUST be enabled
   * (Vulkan spec). Present on MoltenVK, absent on the Pi's V3D. */
  const char *dev_exts[3];
  uint32_t dev_ext_count = 0;
  if (has_device_ext(g_ctx.physical_device, GPU_PORTABILITY_SUBSET_EXT)) {
    dev_exts[dev_ext_count++] = GPU_PORTABILITY_SUBSET_EXT;
  }
  /* Turn on what the device has of the optional features, so that a "yes"
   * from gpu_core_has_feature means a gem may use it. */
  const void *dev_next = NULL;
#ifdef VK_KHR_8bit_storage
  VkPhysicalDevice8BitStorageFeaturesKHR enable_8bit = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR,
    .storageBuffer8BitAccess = VK_TRUE
  };
  if (have_8bit) {
    dev_exts[dev_ext_count++] = GPU_8BIT_STORAGE_EXT;
    dev_next = &enable_8bit;
  }
#endif
  if (have_budget) dev_exts[dev_ext_count++] = GPU_MEMORY_BUDGET_EXT;
  VkDeviceCreateInfo dev_info = {
    .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    .pNext = dev_next,
    .queueCreateInfoCount = 1,
    .pQueueCreateInfos = &q_info,
    .enabledExtensionCount = dev_ext_count,
    .ppEnabledExtensionNames = dev_ext_count ? dev_exts : NULL
  };
  if (VK_CHECK(vkCreateDevice(g_ctx.physical_device, &dev_info, NULL, &g_ctx.device)) != 0) {
    return -1;
  }
  vkGetDeviceQueue(g_ctx.device, g_ctx.queue_family, 0, &g_ctx.queue);
  memcpy(g_ctx.features, features, sizeof(g_ctx.features));
  /* The name is copied once: a caller may keep the pointer, and there is
   * one device per process. */
  memcpy(g_ctx.device_name, dev_props.deviceName, sizeof(g_ctx.device_name));
  g_ctx.device_name[sizeof(g_ctx.device_name) - 1] = '\0';
  g_ctx.api_version = dev_props.apiVersion;
  g_ctx.timestamp_period = dev_props.limits.timestampPeriod;
  g_ctx.timestamp_valid_bits = timestamp_valid_bits;
  g_ctx.subgroup_size = subgroup_size;

  /* Command Pool */
  VkCommandPoolCreateInfo pool_info = {
    .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    .queueFamilyIndex = g_ctx.queue_family
  };
  if (VK_CHECK(vkCreateCommandPool(g_ctx.device, &pool_info, NULL, &g_ctx.cmd_pool)) != 0) {
    return -1;
  }

  /* The one command buffer every dispatch is recorded into, and the fence
   * each flush waits on. Both live as long as the context. */
  VkCommandBufferAllocateInfo cbai = {
    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    .commandPool = g_ctx.cmd_pool,
    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    .commandBufferCount = 1
  };
  if (VK_CHECK(vkAllocateCommandBuffers(g_ctx.device, &cbai, &g_ctx.batch_cmd)) != 0) return -1;
  VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (VK_CHECK(vkCreateFence(g_ctx.device, &fi, NULL, &g_ctx.batch_fence)) != 0) return -1;
  g_ctx.batch_recording = 0;
  g_ctx.batch_dispatches = 0;
  g_ctx.batch_sets = 0;
  g_ctx.batch_push_bytes = 0;
  g_ctx.batch_push_max = 0;
  g_ctx.batch_push_first = 0;
  g_ctx.epoch = 1;   /* a fresh buffer carries epoch 0, which never matches */

  /* Descriptor Pool. Layouts are created when pipelines ask for them
   * (gpu_layout_get). Until one asks for more, the pool holds what a full
   * batch of three-buffer sets needs, and no uniform-buffer descriptors. */
  g_ctx.layouts = NULL;
  g_ctx.want_storage = g_ctx.pool_storage = 3 * GPU_MAX_DESC_SETS;
  g_ctx.want_uniform = g_ctx.pool_uniform = 0;
  g_ctx.batch_storage = g_ctx.batch_uniform = 0;
  if (gpu_check(create_desc_pool(g_ctx.pool_storage, g_ctx.pool_uniform, &g_ctx.desc_pool),
                "vkCreateDescriptorPool") != 0) {
    return -1;
  }

  g_ctx.mem_bytes = g_ctx.mem_peak = g_ctx.mem_gc_base = 0;
  g_ctx.mem_buffers = 0;
  g_ctx.gc_runs = g_ctx.gc_retries = 0;
  /* The stress switch (gpu_buffer.c, "Memory and the GC"). */
  const char *stress = getenv(GPU_GC_STRESS_ENV);
  g_ctx.gc_stress = stress && stress[0] != '\0' && strcmp(stress, "0") != 0;
  g_ctx.mem_heap = mem_heap;
  gpu_pool_init(&g_ctx.pool, g_ctx.device);
  gpu_memory_configure();

  g_ctx.generation++;   /* no buffer and no pipeline of an earlier device has this number */
  g_ctx.initialized = 1;
  g_ctx.init_failed = 0;
  return 0;
}

long gpu_core_start(void) {
  return g_ctx.initialized ? 0 : gpu_init();
}

long gpu_core_ready(void) {
  return g_ctx.initialized ? 1 : 0;
}

/* ---- Shutdown ----
 *
 * Runs from the gem's final. mruby calls the finals of dependent gems first,
 * so by now they have destroyed the pipelines they created. Buffers are freed
 * later, with the objects that own them, and another mrb_state may still hold
 * both. So the Vulkan objects of every buffer and every pipeline are
 * destroyed here, and the handles outlive them (gpu_core_internal.h, "Handles
 * that outlive their device"). */
void gpu_shutdown(void) {
  /* A choice belongs to the mruby that made it, not to the next one. */
  g_ctx.choice_set = 0;
  g_ctx.gc_threshold_set = 0;
  g_ctx.pool_limit_set = 0;
  g_ctx.mem_limit = 0;
  g_ctx.storage_buffer_limit = 0;
  if (!g_ctx.initialized) {
    /* GPU.devices or GPU.device= made the instance, and nothing started the
     * device. After a failed start the instance may still carry a device,
     * so it is left alone. */
    if (g_ctx.instance_ready && !g_ctx.init_failed) {
      vkDestroyInstance(g_ctx.instance, NULL);
      g_ctx.instance_ready = 0;
    }
    return;
  }
  /* Whatever is still recorded was never submitted and nobody can observe it
   * now, so it is dropped rather than run. Nothing is in flight: every submit
   * is waited on before gpu_flush returns. */
  g_ctx.batch_recording = 0;
  bury_graveyard(1);
  gpu_buffers_shutdown();
  gpu_buffer_stress_records_free();
  gpu_memory_pool_clear();
  gpu_pipelines_shutdown();
  gpu_profiler->shutdown();
  free(g_ctx.graveyard);
  g_ctx.graveyard = NULL;
  g_ctx.graveyard_cap = 0;
  vkDestroyFence(g_ctx.device, g_ctx.batch_fence, NULL);
  vkDestroyDescriptorPool(g_ctx.device, g_ctx.desc_pool, NULL);
  for (GpuLayout *l = g_ctx.layouts, *next; l; l = next) {
    next = l->next;
    vkDestroyPipelineLayout(g_ctx.device, l->pipe_layout, NULL);
    vkDestroyDescriptorSetLayout(g_ctx.device, l->desc_layout, NULL);
    free(l);
  }
  g_ctx.layouts = NULL;
  free(g_ctx.set_infos);
  free(g_ctx.set_writes);
  g_ctx.set_infos = NULL;
  g_ctx.set_writes = NULL;
  g_ctx.set_cap = 0;
  free(g_ctx.push_scratch);
  g_ctx.push_scratch = NULL;
  g_ctx.push_scratch_cap = 0;
  vkDestroyCommandPool(g_ctx.device, g_ctx.cmd_pool, NULL);
  vkDestroyDevice(g_ctx.device, NULL);
  vkDestroyInstance(g_ctx.instance, NULL);
  g_ctx.instance_ready = 0;
  g_ctx.generation++;   /* no buffer and no pipeline is of a running device now */
  g_ctx.initialized = 0;
}

void gpu_core_shutdown(void) {
  gpu_shutdown();
}
