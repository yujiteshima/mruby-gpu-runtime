/* gpu_buffer.c -- GpuBuffer lifetime + host mapping.
 *
 * Moved from mruby-gpu-narray (src/gpu_buffer.c), which had it from
 * yujiteshima/mruby-gpu. The host-visible + host-coherent allocation strategy
 * and the GC finalizer are unchanged; on Raspberry Pi 5 the GPU memory is
 * unified, so a mapped pointer is a cheap view of the same bytes the shader
 * reads/writes.
 *
 * Each buffer gets a VkDeviceMemory of its own, and VMA is not bundled. A
 * buffer that is freed waits in a pool (gpu_pool.c) for the next buffer of
 * its size; see "The pool" below. The allocation stays inside these two
 * files and behind the opaque gpu_rt_buffer handle, so it can change without
 * changing the gems that create buffers.
 *
 * Every buffer ends up owned by a Ruby object and freed by the GC finalizer.
 * Callers wrap as soon as gpu_rt_buffer_create returns, before anything that
 * can raise, so a Vulkan failure unwinds without stranding GPU memory.
 * destroy_buffer is the finalizer itself, and gpu_rt_buffer_release for a
 * buffer that was never wrapped. "Freed" below means that the struct is
 * gone and the device buffer is in the pool, or back with the device.
 *
 * With deferred submission a buffer can be referenced by a command buffer that
 * has not run yet. Two rules keep that safe:
 *   - map_buffer flushes the batch first if it touches this buffer, so the
 *     host never reads a result that is still queued, and never overwrites an
 *     input that a queued dispatch has yet to read.
 *   - destroy_buffer parks such a buffer in the graveyard instead of freeing
 *     it; gpu_flush frees the graveyard once the batch has completed.
 */
#include "gpu_internal.h"
#include <stdio.h>
#include <stdlib.h>

/* ---- GC finalizer for wrapped buffers ---- */
static void gpu_buffer_free(mrb_state *mrb, void *p) {
  destroy_buffer(mrb, (GpuBuffer *)p);
}

const struct mrb_data_type gpu_buffer_type = {"GPU::NArray", gpu_buffer_free};

/* ---- Memory and the GC ----
 *
 * A buffer's memory is freed when the GC collects the Ruby object that owns
 * it. mruby's GC counts objects, not device memory: an array of a million
 * floats is one small object to it, so it runs rarely, and buffers that
 * nothing reaches any more pile up until the device has no memory left. The
 * runtime therefore starts the GC itself, in two places, both in
 * gpu_buffer_create_bytes:
 *
 *   - Early. mem_bytes is the device memory the buffers hold. When creating a
 *     buffer would make it grow by more than a step since mem_gc_base, a full
 *     GC runs first. mem_gc_base is what the buffers held after the last GC
 *     the runtime started, lowered whenever they hold less than that. So
 *     nothing needs to tell the runtime that mruby ran a GC of its own: the
 *     finalizers of the buffers it freed lower mem_bytes, and with it the
 *     base. Unreachable buffers never hold much more than one step.
 *
 *     The step is mem_gc_step, or four times the new buffer if that is more
 *     (memory_step). Without that, arrays larger than half of mem_gc_step
 *     would start a full GC at every creation.
 *
 *   - On failure. When the device (or the host, or GPU.memory_limit) has no
 *     memory for a buffer, a full GC runs and the allocation is tried once
 *     more. Only when that fails too is GPU::OutOfMemoryError raised. This
 *     covers what the early GC does not see: memory that other programs
 *     hold, and what a buffer costs the device beyond its size.
 *
 * A buffer that a recorded dispatch still uses is not freed by its finalizer
 * but parked in the graveyard, until the batch has run. So after a GC the
 * batch may have to run (a wait with the reason :memory in GPU.profile)
 * before the memory is really back. After a failure it runs whenever the
 * graveyard holds anything. After an early GC it runs only when the
 * graveyard holds a step's worth: the temporaries of the expression being
 * evaluated are usually in it, and running the batch for those few would cut
 * every batch short. What stays parked is freed by the next sync point, and
 * still counts in mem_bytes until then.
 *
 * mrb_full_gc does nothing while the GC is disabled (GC.disable) or objects
 * are being iterated (ObjectSpace.each_object). The runtime then starts no
 * GC and counts none; after a failure it still runs the batch for what
 * waits in the graveyard, and tries once more.
 *
 * What the GC may free here: only objects that nothing reaches. The objects
 * a C function has made since it was called are in mruby's GC arena, its
 * arguments and `self` are on the VM stack, and a buffer that is not wrapped
 * yet is no GC object at all, so a caller's own buffers are safe as long as
 * it follows the rule it already had to (gpu_runtime.h, gpu_rt_buffer_get):
 * keep the object of a buffer in use reachable. An object that only a C
 * local knows, after the function restored the GC arena or took it out of
 * an Array, is not reachable. The GC runs between two allocations and never
 * during one: no half-built buffer exists when the finalizers run. This is
 * no new kind of event for callers either: mrb_malloc already runs a full
 * GC when the host is out of memory, and gpu_rt_buffer_wrap allocates an
 * object, which can run GC steps.
 *
 * ---- The pool ----
 *
 * Creating a device buffer and freeing one are calls into the kernel: about
 * 0.1 ms each on a Raspberry Pi 5. A program that makes a new buffer for
 * every result pays that for each of them, and a GC that frees some hundreds
 * of buffers at once holds the program up for tens of milliseconds. So a
 * freed buffer is not given back to the device while the pool (gpu_pool.c)
 * has room for it. It waits there, with its memory bound, and the next
 * buffer of the same rounded size and usage takes it: no call into the
 * kernel on either side. A buffer taken from the pool has the bytes its
 * last owner left; the contents of a new buffer were undefined before, too.
 *
 * How this fits the two rules above:
 *
 *   - mem_bytes counts the buffers in use, and the pool counts what waits in
 *     it (pool.bytes). The device has given the runtime the sum of the two.
 *     Taking a buffer from the pool makes mem_bytes grow like creating one,
 *     so the early GC starts exactly when it did without the pool. Counting
 *     the pool in mem_bytes would not do: buffers would move between garbage
 *     and the pool without mem_bytes ever growing, and no GC would start.
 *
 *   - The pool is bounded: by pool.limit, against which each buffer counts
 *     its memory and at least a page, and by GPU_POOL_MAX_BUFFERS. The
 *     default limit is the step of the early GC, so the pool has room for
 *     what the buffers may grow by between two GCs. A buffer that does not
 *     fit is given back to the device at once, in the finalizer, as every
 *     buffer was before the pool.
 *
 *   - Each creation calls gpu_pool_trim, which gives back at most
 *     GPU_POOL_TRIM_PER_CREATE buffers that have waited through
 *     GPU_POOL_MAX_ROUNDS GCs of the runtime, or through GPU_POOL_MAX_AGE
 *     creations, without being taken: sizes that the program has stopped
 *     asking for. Those calls into the kernel are spread over the creations.
 *
 *   - When an allocation fails for lack of memory, the pool is emptied
 *     first and the allocation tried again; that needs no GC. Only when it
 *     fails with an empty pool does the GC run, as before. The buffers that
 *     GC frees go to the pool, so the attempt after it takes one of them,
 *     or fails, empties the pool and tries again.
 *
 *   - GPU.memory_limit stands in for the device, so it counts both:
 *     mem_bytes + pool.bytes may not pass it. Setting it empties the pool.
 *
 * A buffer that a recorded dispatch still uses never enters the pool: it
 * waits in the graveyard, and goes to the pool after the batch has run and
 * the host has seen its fence. */

/* Buffers that one creation may give back to the device because they have
 * grown old in the pool. */
#define GPU_POOL_TRIM_PER_CREATE 2

#define GPU_MIB ((VkDeviceSize)1 << 20)

/* The default step: an eighth of the heap, and at most 256 MiB. A Raspberry
 * Pi 5 with 2 GB reports a heap of 987 MiB, so 123 MiB there. */
#define GPU_GC_HEAP_SHARE 8
#define GPU_GC_STEP_MAX (256 * GPU_MIB)
#define GPU_GC_STEP_MIN GPU_MIB

void gpu_memory_configure(void) {
  VkDeviceSize step = g_ctx.mem_heap / GPU_GC_HEAP_SHARE;
  if (step > GPU_GC_STEP_MAX) step = GPU_GC_STEP_MAX;
  if (step < GPU_GC_STEP_MIN) step = GPU_GC_STEP_MIN;
  g_ctx.mem_gc_step = g_ctx.gc_threshold_set ? g_ctx.gc_threshold : step;

  /* The pool has room for what the buffers may grow by between two GCs:
   * the step in force, or the default one when the early GC is off. What a
   * pool holds beyond a new limit is given back now. */
  VkDeviceSize limit = g_ctx.mem_gc_step ? g_ctx.mem_gc_step : step;
  if (g_ctx.pool_limit_set) limit = g_ctx.pool_limit;
  gpu_pool_set_limit(&g_ctx.pool, limit);
}

void gpu_memory_pool_clear(void) {
  gpu_pool_clear(&g_ctx.pool);
}

/* The step that counts when a buffer of `bytes` is created: mem_gc_step, or
 * four times the buffer if that is more, so that at most one creation in
 * four starts a GC. The larger step stops at half the heap (unless
 * mem_gc_step itself is more): beyond that the device would run out before
 * the step is reached. 0 when the early GC is off. */
#define GPU_GC_BUFFERS_PER_STEP 4

static VkDeviceSize memory_step(VkDeviceSize bytes) {
  VkDeviceSize step = g_ctx.mem_gc_step;
  if (step == 0) return 0;
  VkDeviceSize scaled = bytes > UINT64_MAX / GPU_GC_BUFFERS_PER_STEP
                          ? UINT64_MAX : bytes * GPU_GC_BUFFERS_PER_STEP;
  if (scaled <= step) return step;
  VkDeviceSize most = g_ctx.mem_heap / 2;
  if (most < step) most = step;
  return scaled < most ? scaled : most;
}

/* Run a full GC, and then the batch if enough freed buffers wait for it:
 * any at all after a failed allocation (`retry`), a `step`'s worth after an
 * early GC. May raise, when the batch fails. */
static void memory_collect(mrb_state *mrb, int retry, VkDeviceSize step) {
  /* mrb_full_gc returns at once in these two states, and a GC that did not
   * run is not counted. */
  if (!mrb->gc.disabled && !mrb->gc.iterating) {
    g_ctx.gc_runs++;
    if (retry) g_ctx.gc_retries++;
    gpu_pool_next_round(&g_ctx.pool);
    mrb_full_gc(mrb);
  }
  if (g_ctx.graveyard_len > 0 && (retry || g_ctx.graveyard_bytes >= step)) {
    gpu_flush(mrb, GPU_FLUSH_MEMORY);
  }
  g_ctx.mem_gc_base = g_ctx.mem_bytes;
}

/* Whether creating `bytes` more would take the buffers past `step`. Only
 * when something was allocated since the base: a GC then has something to
 * look for. */
static int memory_step_passed(VkDeviceSize bytes, VkDeviceSize step) {
  if (step == 0 || g_ctx.mem_bytes <= g_ctx.mem_gc_base) return 0;
  VkDeviceSize grown = g_ctx.mem_bytes - g_ctx.mem_gc_base;
  return bytes > step || grown > step - bytes;
}

/* What buffer_allocate names as the call when GPU.memory_limit refused. */
static const char over_limit[] = "GPU.memory_limit";

/* Create the Vulkan buffer and its memory for `buf`, whose `bytes` is set.
 * Returns the VkResult and leaves nothing behind when it is not VK_SUCCESS;
 * *call then names the Vulkan call. Two failures are not Vulkan's: *call is
 * NULL when no memory type fits, and `over_limit` when the limit says no
 * (the result is then VK_ERROR_OUT_OF_DEVICE_MEMORY). */
static VkResult buffer_allocate(GpuBuffer *buf, VkBufferUsageFlags vk_usage, const char **call) {
  VkBufferCreateInfo bi = {
    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    .size = buf->bytes,
    .usage = vk_usage,
    .sharingMode = VK_SHARING_MODE_EXCLUSIVE
  };
  *call = "vkCreateBuffer";
  VkResult r = vkCreateBuffer(g_ctx.device, &bi, NULL, &buf->buffer);
  if (r != VK_SUCCESS) return r;

  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(g_ctx.device, buf->buffer, &req);

  /* The mapped pointer is how every host read and write reaches this buffer,
   * so a memory type that is not both host-visible and host-coherent is no
   * use. Defaulting to index 0 when none matches would allocate from an
   * arbitrary heap and turn every later map_buffer into a NULL dereference. */
  VkPhysicalDeviceMemoryProperties mem_props;
  vkGetPhysicalDeviceMemoryProperties(g_ctx.physical_device, &mem_props);
  const VkMemoryPropertyFlags want =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  uint32_t mem_idx = UINT32_MAX;
  for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
    if ((req.memoryTypeBits & (1u << i)) &&
        (mem_props.memoryTypes[i].propertyFlags & want) == want) {
      mem_idx = i;
      break;
    }
  }
  if (mem_idx == UINT32_MAX) {
    vkDestroyBuffer(g_ctx.device, buf->buffer, NULL);
    *call = NULL;
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  /* GPU.memory_limit: beyond it the runtime behaves as a device that has no
   * memory left, without asking the device. What waits in the pool is
   * memory of the device too. */
  const VkDeviceSize held = g_ctx.mem_bytes + g_ctx.pool.bytes;
  if (g_ctx.mem_limit != 0 &&
      (held > g_ctx.mem_limit || req.size > g_ctx.mem_limit - held)) {
    vkDestroyBuffer(g_ctx.device, buf->buffer, NULL);
    *call = over_limit;
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }

  VkMemoryAllocateInfo ai = {
    .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    .allocationSize = req.size,
    .memoryTypeIndex = mem_idx
  };
  *call = "vkAllocateMemory";
  r = vkAllocateMemory(g_ctx.device, &ai, NULL, &buf->memory);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(g_ctx.device, buf->buffer, NULL);
    return r;
  }

  *call = "vkBindBufferMemory";
  r = vkBindBufferMemory(g_ctx.device, buf->buffer, buf->memory, 0);
  if (r != VK_SUCCESS) {
    vkFreeMemory(g_ctx.device, buf->memory, NULL);
    vkDestroyBuffer(g_ctx.device, buf->buffer, NULL);
    return r;
  }

  buf->allocated = req.size;
  g_ctx.mem_bytes += req.size;
  g_ctx.mem_buffers++;
  if (held + req.size > g_ctx.mem_peak) g_ctx.mem_peak = held + req.size;
  g_ctx.pool.misses++;   /* a buffer that the device created */
  return VK_SUCCESS;
}

/* ---- Create a host-visible buffer of `size` bytes ----
 *
 * Raises rather than returning a half-built buffer. A raise unwinds out of
 * this function, so whatever exists is released before anything that can
 * raise: the GC, the batch it may run, and the report of a failure. */
GpuBuffer *gpu_buffer_create_bytes(mrb_state *mrb, VkDeviceSize size, uint32_t usage) {
  /* Rounding up below must not wrap: a size within 3 bytes of 2^64 would
   * get 4 bytes of memory and keep its size. */
  if (size > UINT64_MAX - 3) {
    mrb_raise(mrb, E_ARGUMENT_ERROR,
              "gpu_rt_buffer_create: the size is more bytes than a buffer can have");
  }
  /* Whole 32-bit words, so that a shader can read a uint8 or uint16 buffer as
   * uint[] on a device without 8-bit or 16-bit storage access. */
  VkDeviceSize bytes = (size + 3) & ~(VkDeviceSize)3;
  if (bytes == 0) bytes = sizeof(float); /* avoid zero-size allocation */

  VkBufferUsageFlags vk_usage = 0;
  if (usage & GPU_RT_BUFFER_STORAGE) vk_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (usage & GPU_RT_BUFFER_UNIFORM) vk_usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

  /* The early GC (see "Memory and the GC" above). */
  int collected = 0;
  const VkDeviceSize step = memory_step(bytes);
  if (memory_step_passed(bytes, step)) {
    memory_collect(mrb, 0, step);
    collected = 1;
  }

  for (;;) {
    GpuBuffer *buf = mrb_malloc(mrb, sizeof(GpuBuffer));
    buf->size = size;
    buf->usage = usage;
    buf->buffer = VK_NULL_HANDLE;
    buf->memory = VK_NULL_HANDLE;
    buf->bytes = bytes;
    buf->allocated = 0;
    buf->vk_usage = vk_usage;
    buf->mapped = 0;
    buf->epoch = 0;   /* never bound; no batch can be waiting on it */
    buf->profile_mapped = 0;
    buf->dtype = GPU_RT_DTYPE_FLOAT32;
    buf->ndim = 1;
    buf->count = (size_t)(size / sizeof(float));
    buf->shape[0] = (uint32_t)buf->count;
    for (int i = 1; i < GPU_RT_MAX_DIMS; i++) buf->shape[i] = 0;

    /* A buffer of this size that waits in the pool, or else a new one. */
    gpu_pool_item item;
    if (gpu_pool_take(&g_ctx.pool, bytes, vk_usage, &item)) {
      buf->buffer = item.buffer;
      buf->memory = item.memory;
      buf->allocated = item.allocated;
      g_ctx.mem_bytes += item.allocated;
      g_ctx.mem_buffers++;
      gpu_pool_trim(&g_ctx.pool, GPU_POOL_TRIM_PER_CREATE);
      return buf;
    }
    const char *call;
    VkResult r = buffer_allocate(buf, vk_usage, &call);
    if (r == VK_SUCCESS) {
      gpu_pool_trim(&g_ctx.pool, GPU_POOL_TRIM_PER_CREATE);
      return buf;
    }
    mrb_free(mrb, buf);

    if (call && gpu_result_kind(r) == GPU_RT_ERROR_OUT_OF_MEMORY) {
      /* Out of memory. First give the device what waits in the pool, which
       * costs no GC, and try again. */
      if (g_ctx.pool.count > 0) {
        gpu_pool_clear(&g_ctx.pool);
        continue;
      }
      /* Then free what nothing reaches, and try once more. A GC that ran
       * just above has already done that. The buffers it frees go to the
       * pool, so the next attempt takes one of them, or comes back here
       * and empties the pool. */
      if (!collected) {
        memory_collect(mrb, 1, 0);
        collected = 1;
        continue;
      }
      /* The early GC above leaves freed buffers with their batch when they
       * hold less than a step. Before giving up, run it for them. This
       * ends: the run empties the graveyard, and only a GC fills it. */
      if (g_ctx.graveyard_len > 0) {
        gpu_flush(mrb, GPU_FLUSH_MEMORY);
        continue;
      }
    }

    char op[64];   /* the operation, for the message */
    snprintf(op, sizeof(op), "creating a buffer of %llu bytes", (unsigned long long)size);
    if (!call) {
      GPU_RAISE(mrb, GPU_RT_ERROR_UNSUPPORTED,
        "no host-visible, host-coherent memory type is available for a buffer");
    }
    if (call == over_limit) {
      char msg[192];
      snprintf(msg, sizeof(msg),
        "%s: GPU.memory_limit is %llu bytes, and %llu bytes are in use by %u buffers",
        op, (unsigned long long)g_ctx.mem_limit, (unsigned long long)g_ctx.mem_bytes,
        (unsigned)g_ctx.mem_buffers);
      mrb_raise(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_OUT_OF_MEMORY), msg);
    }
    gpu_fail(mrb, r, call, op);
  }
}

/* ---- Free the struct; the device buffer goes to the pool, or to the device ----
 *
 * `reuse` is 0 for a buffer that must not be handed out again. */
void gpu_buffer_free_now(mrb_state *mrb, GpuBuffer *buf, int reuse) {
  /* Left mapped by a caller that raised before it could unmap. Freeing the
   * memory used to unmap it; the next owner must be able to map it. */
  if (buf->mapped) vkUnmapMemory(g_ctx.device, buf->memory);
  const gpu_pool_item item = {
    .buffer = buf->buffer, .memory = buf->memory,
    .bytes = buf->bytes, .allocated = buf->allocated, .usage = buf->vk_usage
  };
  if (!reuse || !gpu_pool_put(&g_ctx.pool, &item)) gpu_pool_item_destroy(g_ctx.device, &item);
  g_ctx.mem_bytes -= buf->allocated;
  g_ctx.mem_buffers--;
  /* Whatever freed it, the runtime's GC or mruby's own: the early GC counts
   * from the least the buffers have held. */
  if (g_ctx.mem_bytes < g_ctx.mem_gc_base) g_ctx.mem_gc_base = g_ctx.mem_bytes;
  mrb_free(mrb, buf);
}

/* Runs as the GC finalizer, so it must not raise and must not block: a buffer
 * the pending batch still references is parked in the graveyard and freed by
 * the next gpu_flush, after the GPU is done with it. */
void destroy_buffer(mrb_state *mrb, GpuBuffer *buf) {
  if (!buf) return;
  if (!g_ctx.initialized) {   /* the device went first, and the memory with it */
    mrb_free(mrb, buf);
    return;
  }
  if (g_ctx.batch_recording && buf->epoch == g_ctx.epoch) {
    if (g_ctx.graveyard_len == g_ctx.graveyard_cap) {
      size_t cap = g_ctx.graveyard_cap ? g_ctx.graveyard_cap * 2 : 64;
      GpuBuffer **g = realloc(g_ctx.graveyard, cap * sizeof(GpuBuffer *));
      if (!g) {
        /* Cannot park it and must not free it under the GPU's feet. Leaking
         * one buffer is the least bad outcome inside a finalizer. */
        fprintf(stderr, "mruby-gpu-runtime: out of memory deferring a buffer free; leaking it\n");
        return;
      }
      g_ctx.graveyard = g;
      g_ctx.graveyard_cap = cap;
    }
    g_ctx.graveyard[g_ctx.graveyard_len++] = buf;
    g_ctx.graveyard_bytes += buf->allocated;
    return;
  }
  gpu_buffer_free_now(mrb, buf, 1);
}

/* ---- Wrap a buffer in a Ruby object of the given class ---- */
mrb_value wrap_buffer(mrb_state *mrb, struct RClass *klass, GpuBuffer *buf) {
  struct RData *data = mrb_data_object_alloc(mrb, klass, buf, &gpu_buffer_type);
  return mrb_obj_value(data);
}

/* ---- Host mapping helpers (coherent memory, no flush needed) ----
 *
 * Never returns NULL: every caller writes through the pointer immediately, so
 * an unreported map failure would be a NULL dereference inside the VM.
 *
 * This is the sync point of the whole library: the host is about to look at
 * (or change) the bytes, so any queued dispatch that reads or writes this
 * buffer has to run first. A buffer the batch never touched maps at once.
 *
 * Inside GPU.profile, a mapping is one host transfer of the buffer's size,
 * timed from map to unmap. The time starts after the wait above, which the
 * profiler shows as a wait of its own. */
void *map_buffer(mrb_state *mrb, GpuBuffer *buf) {
  gpu_sync_buffer(mrb, buf);
  const uint64_t start = gpu_profiling ? gpu_profile_now() : 0;
  void *mapped = NULL;
  VkResult r = vkMapMemory(g_ctx.device, buf->memory, 0, buf->bytes, 0, &mapped);
  if (r != VK_SUCCESS) gpu_fail(mrb, r, "vkMapMemory", "mapping a buffer");
  if (!mapped) {
    GPU_RAISE(mrb, GPU_RT_ERROR_GENERIC, "mapping a buffer: vkMapMemory returned no pointer");
  }
  buf->profile_mapped = start;
  buf->mapped = 1;
  return mapped;
}

void unmap_buffer(GpuBuffer *buf) {
  vkUnmapMemory(g_ctx.device, buf->memory);
  buf->mapped = 0;
  if (buf->profile_mapped) {
    /* A profile that ended while the buffer was mapped no longer records. */
    if (gpu_profiling) gpu_profile_transfer(buf->size, buf->profile_mapped, gpu_profile_now());
    buf->profile_mapped = 0;
  }
}
