/* gpu_pool.h -- the pool of device buffers that wait to be used again.
 *
 * Core code: plain C and Vulkan, with no mruby header. Nothing here raises;
 * a function that could not do what it was asked says so in its result.
 * gpu_buffer.c is the only caller, and its "Memory and the GC" says when
 * each function is called.
 *
 * A buffer that its owner gave up is put here, with its device memory still
 * bound, and the next buffer of the same size and usage takes it. Creating
 * a buffer and freeing one are calls into the kernel on a Raspberry Pi 5
 * (about 0.1 ms each); putting and taking are a few list operations on the
 * host.
 */
#ifndef GPU_POOL_H
#define GPU_POOL_H

#include <stdint.h>
#include <vulkan/vulkan.h>

/* A buffer as the pool sees it: the Vulkan buffer and the memory bound to
 * it. `bytes` and `usage` are what the buffer was created with, and a buffer
 * is reused only for a request with the same two. Such a request also gets
 * the same memory type from the device, so the memory type needs no field of
 * its own. `allocated` is the device memory, which the pool counts. */
typedef struct {
  VkBuffer           buffer;
  VkDeviceMemory     memory;
  VkDeviceSize       bytes;
  VkDeviceSize       allocated;
  VkBufferUsageFlags usage;
} gpu_pool_item;

typedef struct gpu_pool_entry gpu_pool_entry;

#define GPU_POOL_BUCKETS 256

/* A buffer that has waited through this many rounds (gpu_pool_next_round)
 * without being taken is given back to the device by gpu_pool_trim. */
#define GPU_POOL_ROUNDS 2

typedef struct {
  VkDevice        device;
  gpu_pool_entry *buckets[GPU_POOL_BUCKETS];  /* by size and usage; the newest first */
  gpu_pool_entry *oldest, *newest;            /* every entry, in the order they were put */
  VkDeviceSize    bytes;    /* device memory the waiting buffers hold */
  uint32_t        count;    /* how many buffers wait */
  VkDeviceSize    limit;    /* the most `bytes` should be; 0 = the pool takes nothing */
  uint32_t        round;
  uint64_t        hits;     /* gpu_pool_take found a buffer */
  uint64_t        misses;   /* and did not */
} gpu_pool;

/* An empty pool on `device`, with a limit of 0. */
void gpu_pool_init(gpu_pool *pool, VkDevice device);

/* Keep `item` for the next request of its size and usage. Returns 1 when
 * the pool took it, and 0 when it did not: the limit is 0, the buffer alone
 * is larger than the limit, or the host has no memory for the entry. The
 * caller then still owns the buffer (gpu_pool_item_destroy).
 *
 * This never frees anything, also when it takes the pool past its limit: it
 * is called from GC finalizers, hundreds of times in one GC. gpu_pool_trim
 * brings the pool back within the limit, a few buffers at a time. */
int gpu_pool_put(gpu_pool *pool, const gpu_pool_item *item);

/* Take a waiting buffer of exactly `bytes` and `usage`, the one put last.
 * Returns 1 and fills *item, or 0 when none waits. Its contents are whatever
 * its last owner left. */
int gpu_pool_take(gpu_pool *pool, VkDeviceSize bytes, VkBufferUsageFlags usage,
                  gpu_pool_item *item);

/* Give back to the device at most `most` buffers that the pool should not
 * keep, the oldest first: while the pool holds more than its limit, and
 * buffers that have waited GPU_POOL_ROUNDS rounds. Returns how many. */
uint32_t gpu_pool_trim(gpu_pool *pool, uint32_t most);

/* Give every waiting buffer back to the device. Returns how many. */
uint32_t gpu_pool_clear(gpu_pool *pool);

/* A round has passed. The caller decides what a round is; for the runtime it
 * is a GC that it started. */
void gpu_pool_next_round(gpu_pool *pool);

/* Destroy a buffer that is not in the pool, and free its memory. */
void gpu_pool_item_destroy(VkDevice device, const gpu_pool_item *item);

#endif
