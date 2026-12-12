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
 *
 * The pool is bounded twice: by the memory its buffers hold (`limit`) and by
 * their number (GPU_POOL_MAX_BUFFERS). A buffer that does not fit is not
 * taken, and its owner gives it back to the device.
 */
#ifndef GPU_POOL_H
#define GPU_POOL_H

#include <stdint.h>
#include <vulkan/vulkan.h>

/* A buffer as the pool sees it: the Vulkan buffer and the memory bound to
 * it. `bytes` and `usage` are what the buffer was created with, and a buffer
 * is reused only for a request with the same two. Such a request also gets
 * the same memory type from the device, so the memory type needs no field of
 * its own. `allocated` is the device memory that was asked for. */
typedef struct {
  VkBuffer           buffer;
  VkDeviceMemory     memory;
  VkDeviceSize       bytes;
  VkDeviceSize       allocated;
  VkBufferUsageFlags usage;
} gpu_pool_item;

typedef struct gpu_pool_entry gpu_pool_entry;
typedef struct gpu_pool_class gpu_pool_class;

#define GPU_POOL_BUCKETS 256

/* The most buffers the pool keeps, whatever they hold. Many small buffers
 * cost the device and the kernel more than their bytes say, and the pool
 * must not keep tens of thousands of them. */
#define GPU_POOL_MAX_BUFFERS 4096

/* What a buffer counts against the limit: its device memory, and at least
 * this much. A device gives a buffer whole pages, also one of 4 bytes. */
#define GPU_POOL_MIN_COST 4096

/* A waiting buffer is given back to the device by gpu_pool_trim when it has
 * waited through this many rounds (gpu_pool_next_round), or through this
 * many calls of gpu_pool_trim, which is called once for each buffer that is
 * created. The second number is past the creations that can empty a full
 * pool, so a buffer that is still waiting then has a size that is no longer
 * asked for. */
#define GPU_POOL_MAX_ROUNDS 2
#define GPU_POOL_MAX_AGE (2 * GPU_POOL_MAX_BUFFERS)

typedef struct {
  VkDevice        device;
  gpu_pool_class *buckets[GPU_POOL_BUCKETS];  /* the sizes that have a waiting buffer */
  gpu_pool_entry *oldest, *newest;            /* every entry, in the order they were put */
  VkDeviceSize    bytes;    /* device memory the waiting buffers hold (their `allocated`) */
  VkDeviceSize    cost;     /* the same with GPU_POOL_MIN_COST for each: what the limit bounds */
  uint32_t        count;    /* how many buffers wait */
  VkDeviceSize    limit;    /* the most `cost` may be; 0 = the pool takes nothing */
  uint32_t        round;
  uint64_t        clock;    /* calls of gpu_pool_trim */
  uint64_t        hits;     /* gpu_pool_take found a buffer */
  uint64_t        misses;   /* for the caller: buffers that the device created instead */
} gpu_pool;

/* An empty pool on `device`, with a limit of 0. */
void gpu_pool_init(gpu_pool *pool, VkDevice device);

/* Set the limit. If the pool holds more, the oldest buffers are given back
 * to the device now, until it fits. Returns how many. */
uint32_t gpu_pool_set_limit(gpu_pool *pool, VkDeviceSize limit);

/* Keep `item` for the next request of its size and usage. Returns 1 when
 * the pool took it, and 0 when it did not: with it the pool would hold more
 * than its limit or more than GPU_POOL_MAX_BUFFERS buffers, or the host has
 * no memory for the entry. The caller then still owns the buffer
 * (gpu_pool_item_destroy). Never calls the device. */
int gpu_pool_put(gpu_pool *pool, const gpu_pool_item *item);

/* Take a waiting buffer of exactly `bytes` and `usage`, the one put last.
 * Returns 1 and fills *item, or 0 when none waits. Its contents are whatever
 * its last owner left. The time does not depend on how many buffers wait. */
int gpu_pool_take(gpu_pool *pool, VkDeviceSize bytes, VkBufferUsageFlags usage,
                  gpu_pool_item *item);

/* Call once for each buffer that is created, from the pool or by the
 * device. Gives back to the device at most `most` buffers that have waited
 * too long (GPU_POOL_MAX_ROUNDS, GPU_POOL_MAX_AGE), the oldest first.
 * Returns how many. */
uint32_t gpu_pool_trim(gpu_pool *pool, uint32_t most);

/* Give every waiting buffer back to the device. Returns how many. */
uint32_t gpu_pool_clear(gpu_pool *pool);

/* A round has passed. The caller decides what a round is; for the runtime it
 * is a GC that it started. */
void gpu_pool_next_round(gpu_pool *pool);

/* Destroy a buffer that is not in the pool, and free its memory. */
void gpu_pool_item_destroy(VkDevice device, const gpu_pool_item *item);

#endif
