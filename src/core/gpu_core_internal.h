/* gpu_core_internal.h -- what the core's own sources share: the context
 * (g_ctx), the structs behind the handles, and the functions between them.
 *
 * Not for other gems: they include gpu_core.h, which shows none of this.
 * The binding for mruby includes it for GPU.profile, which still reads the
 * context and runs the batch itself until the profiler is split into the
 * core's records and the bindings' objects (docs/spinel.md, step 7).
 *
 * Plain C and Vulkan, like the rest of the core: no mruby header.
 */
#ifndef GPU_CORE_INTERNAL_H
#define GPU_CORE_INTERNAL_H

#include "gpu_core.h"
#include "gpu_pool.h"
#include <vulkan/vulkan.h>

/* ---- Layouts ----
 *
 * What a pipeline binds, as the public gpu_rt_layout describes it: storage
 * buffers at bindings 0.., then uniform buffers, all in set 0, and one
 * push-constant range. The descriptor-set layout and the pipeline layout of
 * each distinct description are created the first time a pipeline asks for
 * it and kept until shutdown: there are few of them, and pipelines and
 * recorded dispatches point at them. */
typedef struct GpuLayout {
  uint32_t storage_buffers;
  uint32_t uniform_buffers;
  uint32_t push_constant_size;
  VkDescriptorSetLayout desc_layout;
  VkPipelineLayout pipe_layout;
  struct GpuLayout *next;
} GpuLayout;

/* ---- Handles that outlive their device ----
 *
 * gpu_core_shutdown() destroys the device, and the next function that needs
 * one starts another: closing one mrb_state shuts the device down for the
 * states that are still open, and their next GPU operation starts it again.
 * A buffer or a pipeline made before the shutdown is still its owner's then,
 * who may use it, and releases it whenever its GC runs.
 *
 * g_ctx.generation tells the devices apart. It grows by one when a device
 * starts and by one when it goes, so it names one device while the core runs
 * and none while it is down. Every GpuBuffer and GpuPipeline records it when
 * it is created, and one with another number is not of the device that runs.
 * Its Vulkan objects went with its own device (gpu_buffers_shutdown,
 * gpu_pipelines_shutdown), so a release frees its host memory and touches
 * nothing else: not the pool, not the batch, no count. What a buffer was
 * created with, and its tag, are host memory too, and can still be asked for.
 * Whatever needs the device refuses the handle with GPU_CORE_ERROR, and says
 * this: */
#define GPU_BEFORE_SHUTDOWN "it was created before the last gpu_core_shutdown()"

/* ---- GPU Buffer ----
 *
 * The struct behind the buffer handle (gpu_core_buffer, which the gpu_rt_
 * API calls gpu_rt_buffer). */
typedef struct gpu_rt_buffer {
  VkBuffer buffer;     /* this and `memory` are VK_NULL_HANDLE once the device is gone */
  VkDeviceMemory memory;
  uint64_t generation; /* the device that `buffer` and `memory` are on; see above */
  VkDeviceSize bytes;  /* bytes allocated and bound: size rounded up to 4, or 4 when size is 0 */
  uint32_t epoch;      /* batch this buffer was last bound in (0 = never); see gpu_dispatch_pipeline */
  VkDeviceSize size;   /* bytes the creator asked for */
  uint32_t usage;      /* GPU_CORE_BUFFER_* bits */
  gpu_core_dtype dtype;  /* element type */
  uint32_t ndim;       /* 1 .. GPU_CORE_MAX_DIMS */
  uint32_t shape[GPU_CORE_MAX_DIMS];  /* extents; 0 past ndim */
  size_t count;        /* elements: the product of the extents, size / element size */
  uint32_t tag;        /* gpu_core_buffer_set_tag; the core does not read it */
  uint64_t profile_mapped;  /* host ns when a GPU.profile block mapped it; 0 = not */
  VkDeviceSize allocated;   /* bytes of device memory asked for: what GPU.memory counts */
  VkBufferUsageFlags vk_usage;  /* what `buffer` was created with; with `bytes`, its key in the pool */
  int mapped;               /* between gpu_core_buffer_map and gpu_core_buffer_unmap */
  int stress_freed;         /* the stress switch's collection released it: its device buffer
                             * goes back to the device, not to the pool (gpu_buffer.c) */
  size_t gc_reported_bytes; /* what the memory-adjust hook was told for this buffer when it was
                             * created, and is told back when it is released; 0 = nothing */
  uint64_t id;              /* unique per creation, for profiler dependency tracking */
  struct gpu_rt_buffer *prev, *next;  /* the buffers in use (gpu_buffer.c) */
} GpuBuffer;

/* Descriptor sets the pool holds. A batch that needs more is flushed early,
 * which is just an earlier sync point, not an error. */
#define GPU_MAX_DESC_SETS 256

/* How many descriptors of each type the pool holds follows from the layouts
 * created so far (see pool_want in gpu_vulkan.c): a full batch of the widest
 * layout while that stays under GPU_POOL_DESCRIPTORS, and for wider layouts
 * that many, or GPU_POOL_MIN_SETS sets if that is more. */
#define GPU_POOL_DESCRIPTORS 16384
#define GPU_POOL_MIN_SETS 8

/* Bytes of push constants one batch may carry. A batch that needs more is
 * flushed early, like one that needs more descriptor sets.
 *
 * This is a limit of Mesa V3DV (seen in 25.2.8, and unchanged on Mesa main in
 * November 2026), kept on every device so that a batch behaves the same
 * everywhere. When a shader reads its push constants with an index that is
 * not constant, V3DV copies every dispatch's block into one 4096-byte buffer
 * per command buffer (check_push_constants_ubo in v3dv_uniforms.c). Its check
 * for a full buffer is off by one block, and the buffer it then adds is
 * written at the old offset, so the block that crosses 4096 bytes and every
 * one after it lands outside the buffer: first a dispatch that silently does
 * nothing, then a crash.
 *
 * The runtime counts the way V3DV places the blocks. Each block has the
 * largest size pushed so far in the command buffer (batch_push_max), and
 * V3DV moves on by that size *before* it writes, so the last block ends at
 * the sum of all blocks, minus the first one, plus the current largest size.
 * gpu_dispatch_pipeline keeps that end within the budget.
 *
 * The 256 sets of a batch times the 16 bytes that were the most a layout
 * could have are exactly 4096, which is why this never showed before layouts
 * became general. */
#define GPU_BATCH_PUSH_BYTES 4096

/* ---- GPU Context (singleton) ---- */
typedef struct {
  VkInstance instance;
  VkPhysicalDevice physical_device;
  VkDevice device;
  VkQueue queue;
  uint32_t queue_family;
  VkCommandPool cmd_pool;
  VkDescriptorPool desc_pool;
  uint32_t max_workgroups;  /* maxComputeWorkGroupCount[0] */

  /* ---- Layouts and what the device allows in one (see gpu_layout_get) ---- */
  GpuLayout *layouts;                /* every layout created, until shutdown */
  uint32_t max_storage_buffers;      /* in one layout */
  uint32_t max_uniform_buffers;      /* in one layout */
  uint32_t max_bindings;             /* storage and uniform buffers together */
  uint32_t max_push_constant_size;   /* bytes */
  uint32_t max_uniform_buffer_size;  /* bytes one uniform binding may cover */
  uint32_t max_storage_buffer_size;  /* bytes one storage binding may cover (maxStorageBufferRange) */
  VkDeviceSize storage_buffer_limit; /* gpu_core_test_limit_storage_buffers; 0 = none */

  /* ---- The descriptor pool's budget, per descriptor type ---- */
  uint32_t pool_storage, pool_uniform;    /* descriptors the pool was created with */
  uint32_t want_storage, want_uniform;    /* what the layouts so far ask for; the pool
                                           * is replaced before the next set if it holds less */
  uint32_t batch_storage, batch_uniform;  /* taken since the last pool reset */
  VkDescriptorBufferInfo *set_infos;      /* scratch for one set's update, as wide */
  VkWriteDescriptorSet   *set_writes;     /* as the widest layout */
  uint32_t set_cap;
  unsigned char *push_scratch;            /* as large as the largest push-constant block; */
  uint32_t push_scratch_cap;              /* see the second push in gpu_dispatch_pipeline */
  int initialized;
  int init_failed;          /* a previous gpu_init failed; do not retry */
  uint64_t generation;      /* which device runs; see "Handles that outlive their device" */

  /* ---- Deferred submission (see gpu_dispatch_pipeline / gpu_flush) ----
   *
   * Dispatches are recorded into one long-lived command buffer and submitted
   * together the first time the host needs a result. */
  VkCommandBuffer batch_cmd;     /* allocated at init, reset by every begin */
  VkFence         batch_fence;   /* reused across flushes */
  int      batch_recording;      /* batch_cmd is between vkBegin and vkEnd */
  uint32_t batch_dispatches;     /* recorded since the last flush (GPU.pending) */
  uint32_t batch_sets;           /* descriptor sets taken since the last pool reset */
  uint32_t batch_push_bytes;     /* push constants recorded since the last flush, each block */
  uint32_t batch_push_max;       /* counted at the largest size so far in the batch, */
  uint32_t batch_push_first;     /* and the first block's size; see GPU_BATCH_PUSH_BYTES */
  uint32_t epoch;                /* batch number; bumped by every flush, never 0 */
  int      eager;                /* GPU.sync_mode = :eager -> flush after every dispatch */
  GpuBuffer **graveyard;         /* buffers released while a batch still referenced them */
  size_t graveyard_len;
  size_t graveyard_cap;
  VkDeviceSize graveyard_bytes;  /* device memory those buffers hold */

  /* ---- Device choice and features (see "Devices" in gpu_vulkan.c) ---- */
  int      instance_ready;       /* `instance` exists; it can before the device does */
  int      choice_set;           /* GPU.device= named a device, and it wins over the default */
  uint32_t choice_index;         /* its index, when choice_set */
  uint32_t device_index;         /* index of physical_device among the instance's devices */
  VkPhysicalDeviceType device_type;
  uint32_t api_version;          /* what the device reports (VkPhysicalDeviceProperties) */
  char     device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  int      features[GPU_CORE_FEATURE_COUNT];  /* the device has it and gpu_init turned it on */
  float    timestamp_period;     /* nanoseconds per timestamp tick (for the profiler) */
  uint32_t timestamp_valid_bits; /* of the compute queue family; 0 = no timestamps */
  uint32_t subgroup_size;        /* 0 when subgroups are not usable in compute shaders */

  /* ---- Buffer memory and the GC (see "Memory and the GC" in gpu_buffer.c) ---- */
  VkDeviceSize mem_bytes;        /* device memory the buffers in use hold, the graveyard's
                                  * included; what waits in the pool is pool.bytes */
  VkDeviceSize mem_peak;         /* the most mem_bytes + pool.bytes has been */
  uint32_t     mem_buffers;      /* buffers that hold mem_bytes */
  VkDeviceSize mem_heap;         /* the heap buffers come from: its size, or its budget if smaller */
  VkDeviceSize mem_gc_step;      /* mem_bytes may grow by this much before the core asks for a collection */
  VkDeviceSize mem_gc_base;      /* the least mem_bytes has been since the last collection the core asked for */
  uint32_t     gc_runs;          /* collections the core asked for, and that ran */
  uint32_t     gc_retries;       /* of those, after an allocation failed */
  int          gc_stress;        /* GPU_CORE_GC_STRESS: a collection before every creation, too */
  int          gc_threshold_set; /* GPU.gc_threshold= named a step, and it wins over the default */
  VkDeviceSize gc_threshold;     /* that step, when gc_threshold_set; 0 = never collect early */
  VkDeviceSize mem_limit;        /* GPU.memory_limit=; 0 = none */
  gpu_pool     pool;             /* buffers that wait to be used again (gpu_pool.h) */
  int          pool_limit_set;   /* GPU.pool_limit= named a limit, and it wins over the default */
  VkDeviceSize pool_limit;       /* that limit, when pool_limit_set; 0 = no pool */
} GpuCtx;

extern GpuCtx g_ctx;

/* ---- Error handling (gpu_error.c) ----
 *
 * Every Vulkan call that returns a VkResult is checked. Unchecked, a failed
 * call leaves an unusable handle behind and the next call either crashes or
 * -- worse -- returns whatever happened to be in the buffer as if it were a
 * result. A failure is recorded in the last-error record and reported up as
 * -1 or NULL, so whatever the caller allocated must be released on the way. */
const char *gpu_result_name(VkResult r);

/* The kind a VkResult stands for (the table in README.md, "Errors").
 * GPU_CORE_ERROR for a result the table does not list. */
long gpu_result_kind(VkResult r);

/* Record a failed Vulkan call made on behalf of a named operation, as the
 * kind of `r` with "<operation>: <call> failed: <reason> (VkResult <n>)",
 * and return -1. `operation` may be NULL. Before the context has started,
 * GPU_CORE_ERROR becomes GPU_CORE_DEVICE and the operation defaults to
 * "starting the GPU": whatever fails then leaves the process without a
 * device. */
long gpu_fail_vk(VkResult r, const char *call, const char *operation);

/* 0 when `r` is VK_SUCCESS; else gpu_fail_vk with no operation, and -1. */
long gpu_check(VkResult r, const char *call);
#define VK_CHECK(expr) gpu_check((expr), #expr)

/* gpu_core_fail with every field of the record: the VkResult (0 for none),
 * and the static operation and reason that gpu_core_last_error_operation()
 * and _reason() return (NULL for none). Returns -1. */
long gpu_record(long kind, long vk_result, const char *operation, const char *reason,
                const char *format, ...) GPU_CORE_PRINTF(5, 6);

/* ---- gpu_vulkan.c ---- */

/* Create the instance, device, queue, command pool and descriptor pool.
 * 0 or -1, and is attempted once per process. */
long gpu_init(void);

/* ---- Devices ----
 *
 * The instance can exist before the device: listing and choosing devices need
 * only the instance, and neither starts the device. */

/* What GPU.devices reports about one physical device. */
typedef struct {
  char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  VkPhysicalDeviceType type;
} GpuDeviceEntry;

/* The instance's devices in index order, in a malloc'ed array the caller
 * frees. Creates the instance when needed. NULL when Vulkan fails or there
 * is no device. */
GpuDeviceEntry *gpu_devices_list(uint32_t *count);

/* The name GPU.devices and GPU.info use for a device type: "integrated",
 * "discrete", "virtual", "cpu" or "other". */
const char *gpu_device_type_name(VkPhysicalDeviceType type);

/* gpu_core_device_choose. */
long gpu_device_choose(int by_index, int64_t index, const char *name);

/* Tear everything down. Whatever is still recorded is dropped, not run.
 * Called from the gem's final, after the gems that depend on this one have
 * released their own Vulkan objects. */
void gpu_shutdown(void);

/* The layout for a description, created on first use. The caller has
 * checked the description against the device's limits. Returns NULL and sets
 * *result, and *step then names what failed; the record is not touched, so
 * that the caller can report the failure its own way. */
GpuLayout *gpu_layout_get(uint32_t storage_buffers, uint32_t uniform_buffers,
                          uint32_t push_constant_size,
                          VkResult *result, const char **step);

/* Create a compute pipeline from SPIR-V (`size` bytes of `code`) against a
 * layout. Returns the VkResult and does not touch the record. On failure
 * *out is VK_NULL_HANDLE. */
VkResult gpu_create_pipeline(const uint32_t *code, size_t size, const GpuLayout *layout,
                             VkPipeline *out);

/* Why a batch is run. GPU.profile reports it for each wait. */
typedef enum {
  GPU_FLUSH_SYNC = 0,        /* GPU.sync, gpu_rt_sync */
  GPU_FLUSH_BUFFER,          /* a buffer the batch uses is mapped or synced (gpu_sync_buffer) */
  GPU_FLUSH_DESC_SETS,       /* the descriptor pool is full, or too small for a new layout */
  GPU_FLUSH_PUSH_CONSTANTS,  /* the batch's push-constant budget (GPU_BATCH_PUSH_BYTES) */
  GPU_FLUSH_EAGER,           /* GPU.sync_mode is :eager: after every dispatch */
  GPU_FLUSH_SYNC_MODE,       /* GPU.sync_mode = :eager was set */
  GPU_FLUSH_PROFILE,         /* a GPU.profile block starts or ends */
  GPU_FLUSH_QUERIES,         /* the profiler's timestamp queries are used up */
  GPU_FLUSH_MEMORY,          /* a collection the core asked for freed buffers that the batch uses */
  GPU_FLUSH_REASON_COUNT
} GpuFlushReason;

/* Record one compute dispatch of `pipeline` (created against `layout`) over
 * the layout's storage buffers `bufs` and uniform buffers `uniforms`, each in
 * binding order. Nothing is submitted here unless GPU.sync_mode is :eager;
 * see gpu_flush. `label` names the operation in the message of a Vulkan
 * failure, and may be NULL. 0 or -1. */
long gpu_dispatch_pipeline(VkPipeline pipeline, const GpuLayout *layout,
                           GpuBuffer **bufs, GpuBuffer **uniforms,
                           const void *push_data, uint32_t push_size,
                           uint32_t group_x, uint32_t group_y, uint32_t group_z,
                           const char *label);

/* Submit everything recorded so far, wait for it, and reset for the next batch.
 * Also frees buffers parked in the graveyard. Safe to call with nothing
 * pending. `why` is what GPU.profile reports for the wait. 0, or -1 when the
 * batch failed; the batch is reset either way. */
long gpu_flush(GpuFlushReason why);

/* Flush only if the pending batch references `buf`. Every host-side read or
 * write of a buffer goes through this (gpu_core_buffer_map calls it). */
long gpu_sync_buffer(GpuBuffer *buf);

/* ---- gpu_buffer.c ---- */

/* The memory-adjust hook: it tells the collector of the binding how many
 * bytes of buffers its objects own, for a collector that schedules itself by
 * memory outside its heap too (mruby master, after 4.1.1, with
 * mrb_gc_adjust_memory_usage). See "Memory and the GC" in gpu_buffer.c.
 *
 * `delta` is +n before the core asks for the memory of a buffer of n bytes,
 * and -n when that buffer is released, or when its creation fails. Every +n
 * is followed by exactly one -n.
 *
 *   - With +n the hook may run a collection before it returns, like the
 *     collect hook (gpu_core_set_collect). The finalizers then release
 *     buffers, which calls the hook again, with their -n.
 *   - With -n it must not run one, must not call the core and must not raise:
 *     that call comes from finalizers too.
 *
 * With no hook (NULL, the default, and always in Spinel) nothing is reported.
 *
 * It is declared here and not in gpu_core.h, because only the runtime's own
 * binding registers it. The buffers of every gem are created and released in
 * gpu_buffer.c, so no other gem has to know of it. */
typedef void (*gpu_core_memory_adjust_fn)(int64_t delta);
void gpu_core_set_memory_adjust(gpu_core_memory_adjust_fn fn);

/* Create a buffer of `size` bytes: float32, one dimension of size / 4
 * elements. gpu_core_buffer_create sets another dtype and shape afterwards.
 * NULL on failure. */
GpuBuffer *gpu_buffer_create_bytes(VkDeviceSize size, uint32_t usage);

/* The most bytes of memory a storage buffer may have: maxStorageBufferRange,
 * or the lower limit of gpu_core_test_limit_storage_buffers. */
VkDeviceSize gpu_storage_buffer_max(void);

/* Free the struct now, and put the buffer's memory in the pool, or give it
 * back to the device if the pool does not take it, or if `reuse` is 0, or if
 * the stress switch's collection released the buffer. The caller knows that
 * no recorded dispatch uses the buffer; when it cannot know that the GPU is
 * done with it, it passes 0 for `reuse`. With the stress switch on, the
 * struct is filled with a fixed pattern and kept instead of freed
 * (gpu_buffer.c). */
void       gpu_buffer_free_now(GpuBuffer *buf, int reuse);

/* NULL when `buf` is on the device that runs, else why it is not, to end a
 * message with: it is of an earlier device, or it has been freed, which only
 * the stress switch shows. */
const char *gpu_buffer_gone(const GpuBuffer *buf);

/* Give the memory of every buffer in use back to the device. Called by
 * gpu_shutdown before the device goes. The structs stay: their owners still
 * have the handles, and a release then frees them. */
void       gpu_buffers_shutdown(void);

/* Free the structs that the stress switch kept. gpu_shutdown calls it after
 * it has freed the graveyard; a buffer released after the shutdown frees its
 * struct at once (gpu_core_buffer_release). */
void       gpu_buffer_stress_records_free(void);

/* The step of the early collection and the limit of the pool that follow
 * from mem_heap, GPU.gc_threshold= and GPU.pool_limit=. Called when one of
 * them changes. */
void       gpu_memory_configure(void);

/* Give every buffer that waits in the pool back to the device. */
void       gpu_memory_pool_clear(void);

/* ---- Pipelines made through gpu_core_pipeline_create (gpu_core.c) ----
 *
 * The cache. A GpuPipeline is one VkPipeline, shared by every
 * gpu_core_pipeline_create call that gave the same SPIR-V and the same
 * layout, and counted by `refs`. It is found again by `hash` and then a full
 * compare of the kept copy of the code, and is destroyed when its last handle
 * is released -- after the batch has run, if a recorded dispatch binds it.
 *
 * The core owns the VkPipeline, which is why every live GpuPipeline is on
 * one list: shutdown destroys the Vulkan objects of pipelines nobody
 * released, and a release that comes later only frees the structs. */
typedef struct GpuPipeline {
  VkPipeline pipeline;       /* VK_NULL_HANDLE once the device is gone */
  const GpuLayout *layout;   /* NULL once the device is gone */
  uint64_t   generation;     /* the device that both are on */
  uint32_t  *spirv;          /* the code this was created from, for the compare */
  size_t     spirv_size;     /* bytes */
  uint64_t   hash;           /* of the code and the layout */
  uint32_t   refs;           /* handles not yet released; 0 = waiting for the batch */
  uint32_t   epoch;          /* batch this pipeline was last dispatched in (0 = never) */
  struct GpuPipeline *prev, *next;
} GpuPipeline;

/* The handle (gpu_core_pipeline, which the gpu_rt_ API calls
 * gpu_rt_pipeline): one per gpu_core_pipeline_create call, so each caller
 * has a label of its own and releases only its own reference. */
struct gpu_rt_pipeline {
  GpuPipeline *shared;
  char        *label;        /* malloc'ed copy, or NULL */
};

/* Destroy the pipelines that were released while the batch used them. Called
 * by gpu_flush once nothing is pending. */
void gpu_pipelines_sweep(void);

/* Destroy every pipeline's Vulkan object. Called by gpu_shutdown before the
 * device goes. */
void gpu_pipelines_shutdown(void);

/* ---- The profiler ----
 *
 * GPU.profile { ... } records what the batch does while the block runs. The
 * profiler belongs to the binding for mruby (src/gpu_profile.c) until it is
 * split (docs/spinel.md, step 7), so the core reaches it through these
 * hooks, which the binding registers with gpu_core_set_profiler(). The core
 * calls them only while gpu_profiling is set: with no profile running the
 * profiler costs a test of that int at each place below, no clock is read,
 * nothing is allocated and no Vulkan command is added. A core with no hooks
 * (the binding for Spinel) has no profiler. */
typedef struct gpu_core_profiler {
  /* A batch starts recording into `cmd`: reset the queries and write the
   * first timestamp. */
  void (*batch_begin)(VkCommandBuffer cmd);

  /* The batch being recorded has no timestamp query left for one more
   * dispatch, so it must run first. */
  int  (*batch_full)(void);

  /* A dispatch was just recorded into `cmd`, as dispatch `index` of the
   * batch (0 for the first). `bufs` and `uniforms` are the bound buffers for
   * the dispatch. `record_start` is when the host started to record it. */
  void (*dispatch)(VkCommandBuffer cmd, uint32_t index, const char *label,
                   uint32_t group_x, uint32_t group_y, uint32_t group_z,
                   GpuBuffer **bufs, uint32_t num_storage,
                   GpuBuffer **uniforms, uint32_t num_uniform,
                   uint64_t record_start);

  /* The batch has run (or failed to, when `ok` is 0): the host waited for
   * it from `start` to `end`. */
  void (*batch_done)(GpuFlushReason why, uint64_t start, uint64_t end, int ok);

  /* A host transfer: a buffer of `bytes` bytes was mapped from `start` to
   * `end`. */
  void (*transfer)(VkDeviceSize bytes, uint64_t start, uint64_t end);

  /* The device goes: destroy what the profiler holds on it. Called by
   * gpu_shutdown whether a profile runs or not. */
  void (*shutdown)(void);
} gpu_core_profiler;

/* Register the hooks, or restore the core profiler with NULL. */
void gpu_core_set_profiler(const gpu_core_profiler *profiler);

/* The built-in core profiler hooks (gpu_profile_core.c), active by default
 * for mruby, Spinel, and plain-C callers alike. */
extern const gpu_core_profiler gpu_profile_core_hooks;

/* The hooks registered: never NULL, so the core never calls through NULL,
 * whatever gpu_profiling says. */
extern const gpu_core_profiler *gpu_profiler;
extern int gpu_profiling;                       /* a profile runs; set by the profiler */

/* Timestamp queries in the profiler's pool: one at the start of a batch and
 * one after each dispatch. A batch holds at most GPU_MAX_DESC_SETS
 * dispatches, because each takes a descriptor set, so a full batch needs one
 * query more than that. One more again makes the descriptor sets always run
 * out first: the batch_full hook is a guard for a future change of either
 * number, and does not end a batch today. */
#define GPU_PROFILE_QUERIES (GPU_MAX_DESC_SETS + 2)

/* The host clock the profiler uses, in nanoseconds (CLOCK_MONOTONIC). */
uint64_t gpu_profile_now(void);

/* Memory and GC diagnostic hooks implemented in gpu_profile_core.c.
 * Called by gpu_buffer.c only while gpu_profiling is set. */
void gpu_profile_core_alloc(uint64_t size, uint64_t allocated, int from_pool,
                            uint64_t live_bytes, uint64_t pool_bytes);
void gpu_profile_core_free(uint64_t allocated, int to_pool,
                           uint64_t live_bytes, uint64_t pool_bytes);
void gpu_profile_core_gc(int retry, uint64_t start_ns, uint64_t end_ns,
                         uint64_t bytes_before, uint64_t bytes_after,
                         uint64_t graveyard_bytes,
                         uint32_t buffers_before, uint32_t buffers_after);

#endif
