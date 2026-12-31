/* gpu_buffer.c -- GpuBuffer lifetime + host mapping.
 *
 * Moved from mruby-gpu-narray (src/gpu_buffer.c), which had it from
 * yujiteshima/mruby-gpu. The host-visible + host-coherent allocation strategy
 * is unchanged; on Raspberry Pi 5 the GPU memory is unified, so a mapped
 * pointer is a cheap view of the same bytes the shader reads/writes.
 *
 * Each buffer gets a VkDeviceMemory of its own, and VMA is not bundled. A
 * buffer that is freed waits in a pool (gpu_pool.c) for the next buffer of
 * its size; see "The pool" below. The allocation stays inside these two
 * files and behind the opaque buffer handle, so it can change without
 * changing the gems that create buffers.
 *
 * Every buffer ends up owned by a Ruby object and freed by its finalizer
 * (the free function of its RData in mruby, ObjectSpace.define_finalizer in
 * Spinel). A binding wraps a buffer as soon as gpu_core_buffer_create
 * returns, before anything that can raise, so a failure unwinds without
 * stranding GPU memory. gpu_core_buffer_release is what the finalizer calls,
 * and what a caller calls for a buffer that was never wrapped. "Freed" below
 * means that the struct is gone and the device buffer is in the pool, or
 * back with the device.
 *
 * With deferred submission a buffer can be referenced by a command buffer that
 * has not run yet. Two rules keep that safe:
 *   - gpu_core_buffer_map flushes the batch first if it touches this buffer,
 *     so the host never reads a result that is still queued, and never
 *     overwrites an input that a queued dispatch has yet to read.
 *   - gpu_core_buffer_release parks such a buffer in the graveyard instead of
 *     freeing it; gpu_flush frees the graveyard once the batch has completed.
 *
 * Core code (gpu_core.h): no mruby header, and no raise.
 */
#include "gpu_core_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Memory and the GC ----
 *
 * A buffer's memory is freed when the GC collects the Ruby object that owns
 * it. mruby's GC counts objects, not device memory: an array of a million
 * floats is one small object to it, so it runs rarely, and buffers that
 * nothing reaches any more pile up until the device has no memory left.
 * Spinel's collector is no different. The core therefore starts the GC
 * itself, in two places, both in gpu_buffer_create_bytes. It decides when;
 * the binding says how, with the collect hook (gpu_core_set_collect), which
 * runs a full GC of its form:
 *
 *   - Early. mem_bytes is the device memory the buffers hold. When creating a
 *     buffer would make it grow by more than a step since mem_gc_base, a full
 *     GC runs first. mem_gc_base is what the buffers held after the last GC
 *     the core started, lowered whenever they hold less than that. So
 *     nothing needs to tell the core that the GC ran by itself: the
 *     finalizers of the buffers it freed lower mem_bytes, and with it the
 *     base. Unreachable buffers never hold much more than one step.
 *
 *     The step is mem_gc_step, or four times the new buffer if that is more
 *     (memory_step). Without that, arrays larger than half of mem_gc_step
 *     would start a full GC at every creation.
 *
 *   - On failure. When the device (or the host, or GPU.memory_limit) has no
 *     memory for a buffer, a full GC runs and the allocation is tried once
 *     more. Only when that fails too does the creation fail, with
 *     GPU_CORE_OUT_OF_MEMORY (GPU::OutOfMemoryError). This
 *     covers what the early GC does not see: memory that other programs
 *     hold, and what a buffer costs the device beyond its size.
 *
 * mruby master (after 4.1.1) can also be told of memory outside its heap
 * (mrb_gc_adjust_memory_usage), and then starts a GC of its own by it. The
 * memory-adjust hook (gpu_core_set_memory_adjust) tells it: +size before the
 * memory for a buffer is asked for, and -size when the buffer is released.
 * The two GCs above stay as they are, behind it. What mruby's GC frees lowers
 * mem_bytes, and with it the base, so the early GC starts only for what
 * mruby has left: garbage of its old generation, freed buffers that wait for
 * their batch (see below), or all of it when the program has turned mruby's
 * part off (GC.malloc_threshold = 0). The rules of the report:
 *
 *   - It is `size` for every buffer, whether the memory comes from the
 *     device or from the pool. A new object owns the bytes in both cases,
 *     and only by freeing that object can a GC give them back. So mruby
 *     counts what its objects own: not what waits in the pool or for the
 *     batch, which no object owns any more.
 *   - The buffer keeps what was reported for it (gc_reported_bytes), and its
 *     release takes that back, once: also when the device went before it.
 *   - It comes after the stress switch's collection: what that one frees
 *     must not reach the pool (see below), and what a GC of mruby's own
 *     frees does. And it comes before the early GC, which then sees what
 *     mruby has left.
 *   - A creation that fails takes it back. So does a creation that is about
 *     to run the GC and try again, until that GC is done, as mruby's guide
 *     asks (doc/guides/capi.md): the GC takes what is alive as the measure
 *     for its next runs, and this buffer is not alive yet.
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
 * mruby's GC does not run while it is disabled (GC.disable) or objects are
 * being iterated (ObjectSpace.each_object), and the hook of the binding for
 * mruby then returns 0. The core counts no GC then; after a failure it
 * still runs the batch for what waits in the graveyard, and tries once more.
 * Without a hook the core starts no GC at all, and only the pool and the
 * graveyard are left to it.
 *
 * What the GC may free here: only objects that nothing reaches. In mruby,
 * the objects a C function has made since it was called are in mruby's GC
 * arena, its arguments and `self` are on the VM stack, and a buffer that is
 * not wrapped yet is no GC object at all, so a caller's own buffers are safe
 * as long as it follows the rule it already had to (gpu_runtime.h,
 * gpu_rt_buffer_get): keep the object of a buffer in use reachable. An
 * object that only a C local knows, after the function restored the GC
 * arena or took it out of an Array, is not reachable. In Spinel the rule is
 * the same in Ruby: an object whose buffer is passed to a core function is
 * held in a local variable, in `self` or in an argument until the call
 * returns. The GC runs between two allocations and never during one: no
 * half-built buffer exists when the finalizers run. This is no new kind of
 * event for callers either: mrb_malloc runs a full GC when the host is out
 * of memory, and gpu_rt_buffer_wrap allocates an object, which can run GC
 * steps.
 *
 * The stress switch finds callers that break that rule (docs/spinel.md,
 * section 5). With GPU_CORE_GC_STRESS set to anything but "" or "0" when the
 * core starts, the hook also runs before every creation, so a buffer that a
 * caller leaves unreachable while it uses it is freed at once, and the
 * caller's tests fail every time instead of once in many runs. Two more
 * rules keep such a buffer from coming straight back under its old handle,
 * where the caller would read the next buffer and notice nothing:
 *
 *   - What this collection frees goes back to the device, not to the pool,
 *     so the creation that started it cannot take the device buffer it has
 *     just freed. (One that the pending batch still uses waits for the
 *     batch first, as always, and then goes to the device too.) What the
 *     program frees itself, with a GC of its own or by releasing a buffer,
 *     goes to the pool as it does without the switch.
 *   - Until the core shuts down, every struct it frees is filled with a
 *     fixed pattern and kept (buffer_struct_free below): a handle used after
 *     its buffer was freed reads that pattern, never a newer buffer. The
 *     pattern is the generation of no device, so a map with it, or a dispatch
 *     that binds it, fails and says that the buffer has been freed. A second
 *     release of it ends the program.
 *
 * This collection is not one of the core's: it counts in no statistic,
 * starts no round of the pool and runs no batch, and the two GCs above still
 * run when they would without it. It frees buffers sooner, though, and what
 * it frees never reaches the pool, so a test that counts the core's GCs or
 * the pool's hits cannot expect the same numbers.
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

static gpu_core_collect_fn g_collect = NULL;

/* Set while the stress switch's collection runs: gpu_core_buffer_release
 * marks what it frees then (see "Memory and the GC" above). */
static int stress_collecting = 0;

void gpu_core_set_collect(gpu_core_collect_fn fn) {
  g_collect = fn;
}

static gpu_core_memory_adjust_fn g_memory_adjust = NULL;

void gpu_core_set_memory_adjust(gpu_core_memory_adjust_fn fn) {
  g_memory_adjust = fn;
}

/* Tell the binding's GC of a buffer of `size` bytes that is about to be
 * created. It may run now, as in g_collect(). Returns what was reported: 0
 * without a hook, for no bytes, and for more than its count (a ptrdiff_t)
 * can take. */
static size_t memory_report(VkDeviceSize size) {
  if (!g_memory_adjust || size == 0 || size > (VkDeviceSize)PTRDIFF_MAX) return 0;
  g_memory_adjust((int64_t)size);
  return (size_t)size;
}

/* Take back what memory_report returned. Runs no GC. */
static void memory_unreport(size_t reported) {
  if (g_memory_adjust && reported > 0) g_memory_adjust(-(int64_t)reported);
}

/* Run a full GC, and then the batch if enough freed buffers wait for it:
 * any at all after a failed allocation (`retry`), a `step`'s worth after an
 * early GC. -1 when the batch fails. */
static long memory_collect(int retry, VkDeviceSize step) {
  if (g_collect) {
    /* The round starts before the GC, so that the buffers it frees enter the
     * pool in the new round. A GC that did not run is not counted, and gives
     * the round back: nothing entered the pool in it. */
    const uint64_t bytes_before = (uint64_t)g_ctx.mem_bytes;
    const uint32_t bufs_before = g_ctx.mem_buffers;
    const uint64_t t0 = gpu_profiling ? gpu_profile_now() : 0;
    gpu_pool_next_round(&g_ctx.pool);
    if (g_collect()) {
      const uint64_t t1 = gpu_profiling ? gpu_profile_now() : 0;
      g_ctx.gc_runs++;
      if (retry) g_ctx.gc_retries++;
      if (gpu_profiling) {
        gpu_profile_core_gc(retry, t0, t1, bytes_before, (uint64_t)g_ctx.mem_bytes,
                            (uint64_t)g_ctx.graveyard_bytes, bufs_before, g_ctx.mem_buffers);
      }
    } else {
      g_ctx.pool.round--;
    }
  }
  if (g_ctx.graveyard_len > 0 && (retry || g_ctx.graveyard_bytes >= step)) {
    if (gpu_flush(GPU_FLUSH_MEMORY) != 0) return -1;
  }
  g_ctx.mem_gc_base = g_ctx.mem_bytes;
  return 0;
}

/* Whether creating `bytes` more would take the buffers past `step`. Only
 * when something was allocated since the base: a GC then has something to
 * look for. */
static int memory_step_passed(VkDeviceSize bytes, VkDeviceSize step) {
  if (step == 0 || g_ctx.mem_bytes <= g_ctx.mem_gc_base) return 0;
  VkDeviceSize grown = g_ctx.mem_bytes - g_ctx.mem_gc_base;
  return bytes > step || grown > step - bytes;
}

/* ---- The buffers in use ----
 *
 * Every buffer that holds device memory, from its creation until it is freed,
 * the graveyard's included: what mem_bytes and mem_buffers count. (What waits
 * in the pool is the pool's.) The list is for gpu_buffers_shutdown: the
 * memory of a buffer that its owner still has must go before the device
 * does, or it is lost with it. */
static GpuBuffer *in_use = NULL;

static void in_use_add(GpuBuffer *buf) {
  buf->prev = NULL;
  buf->next = in_use;
  if (in_use) in_use->prev = buf;
  in_use = buf;
  g_ctx.mem_bytes += buf->allocated;
  g_ctx.mem_buffers++;
}

static void in_use_remove(GpuBuffer *buf) {
  if (buf->prev) buf->prev->next = buf->next; else in_use = buf->next;
  if (buf->next) buf->next->prev = buf->prev;
  buf->prev = buf->next = NULL;
  g_ctx.mem_bytes -= buf->allocated;
  g_ctx.mem_buffers--;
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
   * arbitrary heap and turn every later mapping into a NULL dereference. */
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
  in_use_add(buf);
  if (held + req.size > g_ctx.mem_peak) g_ctx.mem_peak = held + req.size;
  g_ctx.pool.misses++;   /* a buffer that the device created */
  return VK_SUCCESS;
}

/* ---- The largest storage buffer ----
 *
 * A dispatch binds each storage buffer whole, its `bytes` (gpu_dispatch_pipeline),
 * and Vulkan lets one storage binding cover at most maxStorageBufferRange
 * bytes. It guarantees only 2^27 (128 MiB): lavapipe has that, V3DV on a
 * Raspberry Pi 5 1 GiB, MoltenVK on an Apple M6 4 GiB - 1. Past it the result
 * of a dispatch is undefined, and no device reports anything, so a larger
 * storage buffer is refused when it is created: here, where the buffers of
 * every gem and of both forms are made. The check comes before anything is
 * collected or allocated for the buffer.
 *
 * A test lowers the limit with gpu_core_test_limit_storage_buffers, to see
 * what a device with a smaller one refuses. */
VkDeviceSize gpu_storage_buffer_max(void) {
  const VkDeviceSize device = g_ctx.max_storage_buffer_size;
  const VkDeviceSize lowered = g_ctx.storage_buffer_limit;
  return lowered != 0 && lowered < device ? lowered : device;
}

/* ---- Create a host-visible buffer of `size` bytes ----
 *
 * Fails rather than returning a half-built buffer. Whatever exists is
 * released before anything that can fail or free buffers: the GC, the batch
 * it may run, and the report of a failure. */
static uint64_t g_next_buf_id = 1;

static GpuBuffer *buffer_create(VkDeviceSize size, VkDeviceSize bytes, uint32_t usage,
                                VkBufferUsageFlags vk_usage, size_t *reported);

GpuBuffer *gpu_buffer_create_bytes(VkDeviceSize size, uint32_t usage) {
  /* Rounding up below must not wrap: a size within 3 bytes of 2^64 would
   * get 4 bytes of memory and keep its size. */
  if (size > UINT64_MAX - 3) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
                  "gpu_rt_buffer_create: the size is more bytes than a buffer can have");
    return NULL;
  }
  /* Whole 32-bit words, so that a shader can read a uint8 or uint16 buffer as
   * uint[] on a device without 8-bit or 16-bit storage access. */
  VkDeviceSize bytes = (size + 3) & ~(VkDeviceSize)3;
  if (bytes == 0) bytes = sizeof(float); /* avoid zero-size allocation */

  /* See "The largest storage buffer" above. The memory is what the binding
   * covers, so where the limit is not a multiple of 4 (MoltenVK's), the
   * limit itself and sizes up to 2 bytes below it are refused too, and the
   * message says why. */
  if (usage & GPU_CORE_BUFFER_STORAGE) {
    const VkDeviceSize most = gpu_storage_buffer_max();
    if (bytes > most) {
      const char *whose = most < g_ctx.max_storage_buffer_size
                            ? "gpu_core_test_limit_storage_buffers" : "maxStorageBufferRange";
      if (size <= most) {
        gpu_core_fail(GPU_CORE_ARGUMENT,
          "gpu_rt_buffer_create: a storage buffer of %llu bytes takes %llu in whole 32-bit words, "
          "and the most on this device is %llu (%s)",
          (unsigned long long)size, (unsigned long long)bytes, (unsigned long long)most, whose);
      } else {
        gpu_core_fail(GPU_CORE_ARGUMENT,
          "gpu_rt_buffer_create: a storage buffer of %llu bytes, and the most on this device is "
          "%llu (%s)",
          (unsigned long long)size, (unsigned long long)most, whose);
      }
      return NULL;
    }
  }

  VkBufferUsageFlags vk_usage = 0;
  if (usage & GPU_CORE_BUFFER_STORAGE) vk_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (usage & GPU_CORE_BUFFER_UNIFORM) vk_usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

  /* The stress switch, then the report to the binding's GC, then the early
   * GC (see "Memory and the GC" above). */
  if (g_ctx.gc_stress && g_collect) {
    const int outer = stress_collecting;
    stress_collecting = 1;
    g_collect();
    stress_collecting = outer;
  }
  size_t reported = memory_report(size);
  GpuBuffer *buf = buffer_create(size, bytes, usage, vk_usage, &reported);
  if (!buf) {
    memory_unreport(reported);
    return NULL;
  }
  buf->gc_reported_bytes = reported;
  return buf;
}

/* The early GC, and then the buffer: from the pool, or else a new one, with
 * the GC and another try when the memory runs out. `bytes` is `size` in whole
 * 32-bit words. *reported is what the binding's GC has been told for this
 * buffer, and still is when this returns. NULL on failure. */
static GpuBuffer *buffer_create(VkDeviceSize size, VkDeviceSize bytes, uint32_t usage,
                                VkBufferUsageFlags vk_usage, size_t *reported) {
  int collected = 0;
  const VkDeviceSize step = memory_step(bytes);
  if (memory_step_passed(bytes, step)) {
    if (memory_collect(0, step) != 0) return NULL;
    collected = 1;
  }

  char op[64];   /* the operation, for a message */
  for (;;) {
    GpuBuffer *buf = malloc(sizeof(GpuBuffer));
    if (!buf) {
      snprintf(op, sizeof(op), "creating a buffer of %llu bytes", (unsigned long long)size);
      gpu_core_fail(GPU_CORE_NO_MEMORY, "%s: out of host memory", op);
      return NULL;
    }
    buf->size = size;
    buf->usage = usage;
    buf->buffer = VK_NULL_HANDLE;
    buf->memory = VK_NULL_HANDLE;
    buf->generation = g_ctx.generation;
    buf->bytes = bytes;
    buf->allocated = 0;
    buf->vk_usage = vk_usage;
    buf->mapped = 0;
    buf->stress_freed = 0;
    buf->gc_reported_bytes = 0;   /* gpu_buffer_create_bytes sets it */
    buf->epoch = 0;   /* never bound; no batch can be waiting on it */
    buf->profile_mapped = 0;
    buf->dtype = GPU_CORE_DTYPE_FLOAT32;
    buf->ndim = 1;
    buf->count = (size_t)(size / sizeof(float));
    buf->shape[0] = (uint32_t)buf->count;
    for (int i = 1; i < GPU_CORE_MAX_DIMS; i++) buf->shape[i] = 0;
    buf->tag = 0;
    buf->id = g_next_buf_id++;

    /* A buffer of this size that waits in the pool, or else a new one. */
    gpu_pool_item item;
    if (gpu_pool_take(&g_ctx.pool, bytes, vk_usage, &item)) {
      buf->buffer = item.buffer;
      buf->memory = item.memory;
      buf->allocated = item.allocated;
      in_use_add(buf);
      gpu_pool_trim(&g_ctx.pool, GPU_POOL_TRIM_PER_CREATE);
      if (gpu_profiling) {
        gpu_profile_core_alloc((uint64_t)size, (uint64_t)item.allocated, 1,
                               (uint64_t)g_ctx.mem_bytes, (uint64_t)g_ctx.pool.bytes);
      }
      return buf;
    }
    const char *call;
    VkResult r = buffer_allocate(buf, vk_usage, &call);
    if (r == VK_SUCCESS) {
      gpu_pool_trim(&g_ctx.pool, GPU_POOL_TRIM_PER_CREATE);
      if (gpu_profiling) {
        gpu_profile_core_alloc((uint64_t)size, (uint64_t)buf->allocated, 0,
                               (uint64_t)g_ctx.mem_bytes, (uint64_t)g_ctx.pool.bytes);
      }
      return buf;
    }
    free(buf);

    if (call && gpu_result_kind(r) == GPU_CORE_OUT_OF_MEMORY) {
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
        memory_unreport(*reported);
        *reported = 0;
        if (memory_collect(1, 0) != 0) return NULL;
        *reported = memory_report(size);
        collected = 1;
        continue;
      }
      /* The early GC above leaves freed buffers with their batch when they
       * hold less than a step. Before giving up, run it for them. This
       * ends: the run empties the graveyard, and only a GC fills it. */
      if (g_ctx.graveyard_len > 0) {
        if (gpu_flush(GPU_FLUSH_MEMORY) != 0) return NULL;
        continue;
      }
    }

    snprintf(op, sizeof(op), "creating a buffer of %llu bytes", (unsigned long long)size);
    if (!call) {
      gpu_core_fail(GPU_CORE_UNSUPPORTED,
        "no host-visible, host-coherent memory type is available for a buffer");
      return NULL;
    }
    if (call == over_limit) {
      char msg[192];
      snprintf(msg, sizeof(msg),
        "%s: GPU.memory_limit is %llu bytes, and %llu bytes are in use by %u buffers",
        op, (unsigned long long)g_ctx.mem_limit, (unsigned long long)g_ctx.mem_bytes,
        (unsigned)g_ctx.mem_buffers);
      gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "%s", msg);
      return NULL;
    }
    gpu_fail_vk(r, call, op);
    return NULL;
  }
}

/* ---- The structs that the stress switch keeps ----
 *
 * With the switch on, a freed struct is not given back to malloc, where the
 * next buffer would get it. It is filled with GPU_STRESS_PATTERN and kept
 * until gpu_shutdown: sizes, extents and a dtype that no buffer has, and
 * GENERATION_FREED, the generation of no device. The cost is the struct (160
 * bytes on a 64-bit host) and a pointer to it, for every buffer freed while
 * the switch is on. */
#define GPU_STRESS_PATTERN 0xA5
#define GENERATION_FREED (UINT64_MAX / 0xFF * GPU_STRESS_PATTERN)   /* the pattern in each byte */
static GpuBuffer **stress_records;
static size_t stress_records_len, stress_records_cap;

static void buffer_struct_free(GpuBuffer *buf) {
  if (g_ctx.gc_stress) {
    if (stress_records_len == stress_records_cap) {
      size_t cap = stress_records_cap ? stress_records_cap * 2 : 1024;
      GpuBuffer **r = realloc(stress_records, cap * sizeof(*r));
      if (r) {
        stress_records = r;
        stress_records_cap = cap;
      }
    }
    if (stress_records_len < stress_records_cap) {
      memset(buf, GPU_STRESS_PATTERN, sizeof(*buf));
      stress_records[stress_records_len++] = buf;
      return;
    }
    /* No host memory to keep it: freed as without the switch. */
  }
  free(buf);
}

void gpu_buffer_stress_records_free(void) {
  for (size_t i = 0; i < stress_records_len; i++) free(stress_records[i]);
  free(stress_records);
  stress_records = NULL;
  stress_records_len = stress_records_cap = 0;
}

/* ---- Give up the device buffer: to the pool, or to the device ----
 *
 * The struct stays. `reuse` is 0 for a buffer that must not be handed out
 * again. */
static void buffer_device_free(GpuBuffer *buf, int reuse) {
  /* Left mapped by a caller that raised before it could unmap. Freeing the
   * memory used to unmap it; the next owner must be able to map it. */
  if (buf->mapped) vkUnmapMemory(g_ctx.device, buf->memory);
  const gpu_pool_item item = {
    .buffer = buf->buffer, .memory = buf->memory,
    .bytes = buf->bytes, .allocated = buf->allocated, .usage = buf->vk_usage
  };
  if (buf->stress_freed) reuse = 0;   /* see "Memory and the GC" */
  int put_in_pool = reuse && gpu_pool_put(&g_ctx.pool, &item);
  if (!put_in_pool) gpu_pool_item_destroy(g_ctx.device, &item);
  in_use_remove(buf);
  /* Whatever freed it, the runtime's GC or mruby's own: the early GC counts
   * from the least the buffers have held. */
  if (g_ctx.mem_bytes < g_ctx.mem_gc_base) g_ctx.mem_gc_base = g_ctx.mem_bytes;
  if (gpu_profiling) {
    gpu_profile_core_free((uint64_t)buf->allocated, put_in_pool,
                          (uint64_t)g_ctx.mem_bytes, (uint64_t)g_ctx.pool.bytes);
  }
}

void gpu_buffer_free_now(GpuBuffer *buf, int reuse) {
  buffer_device_free(buf, reuse);
  buffer_struct_free(buf);
}

/* ---- Buffers and the shutdown ----
 *
 * See "Handles that outlive their device" in gpu_core_internal.h. */
void gpu_buffers_shutdown(void) {
  while (in_use) {
    GpuBuffer *buf = in_use;
    buffer_device_free(buf, 0);
    buf->buffer = VK_NULL_HANDLE;
    buf->memory = VK_NULL_HANDLE;
    buf->allocated = 0;
    buf->mapped = 0;
  }
}

const char *gpu_buffer_gone(const GpuBuffer *buf) {
  if (buf->generation == g_ctx.generation) return NULL;
  return buf->generation == GENERATION_FREED ? "it has already been freed" : GPU_BEFORE_SHUTDOWN;
}

/* 0 when `buf` is on the device that runs. Else a failure of the operation
 * `op`, and -1. The caller has checked that a device runs. */
static long buffer_check(const GpuBuffer *buf, const char *op) {
  const char *gone = gpu_buffer_gone(buf);
  return gone ? gpu_core_fail(GPU_CORE_ERROR, "%s: the buffer is gone: %s", op, gone) : 0;
}

/* Runs as the GC finalizer, so it must not fail and must not block: a buffer
 * the pending batch still references is parked in the graveyard and freed by
 * the next gpu_flush, after the GPU is done with it. */
void gpu_core_buffer_release(GpuBuffer *buf) {
  if (!buf) return;
  if (buf->generation == GENERATION_FREED) {
    /* Freed twice, which only the stress switch shows. The struct is kept
     * already; kept again, it would be freed twice at the shutdown. */
    fprintf(stderr, "mruby-gpu-runtime: a buffer was released twice\n");
    abort();
  }
  /* Its owner gives it up here, whatever becomes of its memory below. */
  const size_t reported = buf->gc_reported_bytes;
  buf->gc_reported_bytes = 0;
  memory_unreport(reported);
  if (!g_ctx.initialized) {   /* the device went first, and the memory with it */
    free(buf);
    return;
  }
  if (buf->generation != g_ctx.generation) {
    /* Its device went first, and another one runs now. The checks below would
     * take the buffer for one of this device: its epoch may even be the
     * number of the batch being recorded. */
    buffer_struct_free(buf);
    return;
  }
  if (stress_collecting) buf->stress_freed = 1;
  if (g_ctx.batch_recording && buf->epoch == g_ctx.epoch) {
    if (g_ctx.graveyard_len == g_ctx.graveyard_cap) {
      size_t cap = g_ctx.graveyard_cap ? g_ctx.graveyard_cap * 2 : 64;
      GpuBuffer **g = realloc(g_ctx.graveyard, cap * sizeof(GpuBuffer *));
      if (!g) {
        /* Cannot park it and must not free it under the GPU's feet. Leaking
         * one buffer is the least bad outcome inside a finalizer. (The
         * shutdown still gives its memory back to the device.) */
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
  gpu_buffer_free_now(buf, 1);
}

/* ---- Host mapping helpers (coherent memory, no flush needed) ----
 *
 * Returns NULL only with the failure recorded, which the binding raises:
 * every caller writes through the pointer immediately, so an unreported map
 * failure would be a NULL dereference inside the VM.
 *
 * This is the sync point of the whole library: the host is about to look at
 * (or change) the bytes, so any queued dispatch that reads or writes this
 * buffer has to run first. A buffer the batch never touched maps at once.
 *
 * Inside GPU.profile, a mapping is one host transfer of the buffer's size,
 * timed from map to unmap. The time starts after the wait above, which the
 * profiler shows as a wait of its own. */
void *gpu_core_buffer_map(GpuBuffer *buf) {
  if (!g_ctx.initialized) {
    gpu_core_fail(GPU_CORE_ERROR, "mapping a buffer: the device is gone");
    return NULL;
  }
  if (buffer_check(buf, "mapping a buffer") != 0) return NULL;
  if (gpu_sync_buffer(buf) != 0) return NULL;
  const uint64_t start = gpu_profiling ? gpu_profile_now() : 0;
  void *mapped = NULL;
  VkResult r = vkMapMemory(g_ctx.device, buf->memory, 0, buf->bytes, 0, &mapped);
  if (r != VK_SUCCESS) {
    gpu_fail_vk(r, "vkMapMemory", "mapping a buffer");
    return NULL;
  }
  if (!mapped) {
    gpu_core_fail(GPU_CORE_ERROR, "mapping a buffer: vkMapMemory returned no pointer");
    return NULL;
  }
  buf->profile_mapped = start;
  buf->mapped = 1;
  return mapped;
}

void gpu_core_buffer_unmap(GpuBuffer *buf) {
  if (!g_ctx.initialized) return;   /* the device went first, and the mapping with it */
  if (buffer_check(buf, "unmapping a buffer") != 0) return;
  vkUnmapMemory(g_ctx.device, buf->memory);
  buf->mapped = 0;
  if (buf->profile_mapped) {
    /* A profile that ended while the buffer was mapped no longer records. */
    if (gpu_profiling) gpu_profiler->transfer(buf->size, buf->profile_mapped, gpu_profile_now());
    buf->profile_mapped = 0;
  }
}

long gpu_core_buffer_sync(GpuBuffer *buf) {
  if (!g_ctx.initialized) return 0;   /* what was recorded went with the device */
  if (buffer_check(buf, "syncing a buffer") != 0) return -1;
  return gpu_sync_buffer(buf);
}
