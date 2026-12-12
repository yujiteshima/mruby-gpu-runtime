/* gpu_pool.c -- the pool of device buffers that wait to be used again.
 *
 * See gpu_pool.h. No mruby header is included here, on purpose.
 *
 * Every entry is on two lists. Its bucket's list finds a buffer of a size
 * and usage; a new entry goes to the front, so the buffer taken is the one
 * put last, and buffers of a size that is no longer asked for sink to the
 * back and grow old. The other list has every entry in the order they were
 * put, which is the order gpu_pool_trim frees them in.
 */
#include "gpu_pool.h"
#include <stdlib.h>

struct gpu_pool_entry {
  gpu_pool_item   item;
  uint32_t        round;                    /* the pool's round when it was put */
  gpu_pool_entry *bucket_prev, *bucket_next;
  gpu_pool_entry *older, *newer;
};

static uint32_t bucket_of(VkDeviceSize bytes, VkBufferUsageFlags usage) {
  uint64_t h = (uint64_t)bytes * 0x9E3779B97F4A7C15ull;
  h ^= (uint64_t)usage * 0xC2B2AE3D27D4EB4Full;
  return (uint32_t)(h >> 40) % GPU_POOL_BUCKETS;
}

void gpu_pool_item_destroy(VkDevice device, const gpu_pool_item *item) {
  vkDestroyBuffer(device, item->buffer, NULL);
  vkFreeMemory(device, item->memory, NULL);
}

void gpu_pool_init(gpu_pool *pool, VkDevice device) {
  for (uint32_t i = 0; i < GPU_POOL_BUCKETS; i++) pool->buckets[i] = NULL;
  pool->device = device;
  pool->oldest = pool->newest = NULL;
  pool->bytes = 0;
  pool->count = 0;
  pool->limit = 0;
  pool->round = 0;
  pool->hits = pool->misses = 0;
}

/* Take `e` off both lists. The entry itself stays. */
static void unlink_entry(gpu_pool *pool, gpu_pool_entry *e) {
  if (e->bucket_prev) {
    e->bucket_prev->bucket_next = e->bucket_next;
  } else {
    pool->buckets[bucket_of(e->item.bytes, e->item.usage)] = e->bucket_next;
  }
  if (e->bucket_next) e->bucket_next->bucket_prev = e->bucket_prev;

  if (e->older) e->older->newer = e->newer; else pool->oldest = e->newer;
  if (e->newer) e->newer->older = e->older; else pool->newest = e->older;

  pool->bytes -= e->item.allocated;
  pool->count--;
}

int gpu_pool_put(gpu_pool *pool, const gpu_pool_item *item) {
  if (pool->limit == 0 || item->allocated > pool->limit) return 0;
  gpu_pool_entry *e = malloc(sizeof(*e));
  if (!e) return 0;
  e->item = *item;
  e->round = pool->round;

  gpu_pool_entry **head = &pool->buckets[bucket_of(item->bytes, item->usage)];
  e->bucket_prev = NULL;
  e->bucket_next = *head;
  if (*head) (*head)->bucket_prev = e;
  *head = e;

  e->newer = NULL;
  e->older = pool->newest;
  if (pool->newest) pool->newest->newer = e; else pool->oldest = e;
  pool->newest = e;

  pool->bytes += item->allocated;
  pool->count++;
  return 1;
}

int gpu_pool_take(gpu_pool *pool, VkDeviceSize bytes, VkBufferUsageFlags usage,
                  gpu_pool_item *item) {
  for (gpu_pool_entry *e = pool->buckets[bucket_of(bytes, usage)]; e; e = e->bucket_next) {
    if (e->item.bytes == bytes && e->item.usage == usage) {
      unlink_entry(pool, e);
      *item = e->item;
      free(e);
      pool->hits++;
      return 1;
    }
  }
  pool->misses++;
  return 0;
}

uint32_t gpu_pool_trim(gpu_pool *pool, uint32_t most) {
  uint32_t freed = 0;
  while (freed < most && pool->oldest &&
         (pool->bytes > pool->limit ||
          pool->round - pool->oldest->round >= GPU_POOL_ROUNDS)) {
    gpu_pool_entry *e = pool->oldest;
    unlink_entry(pool, e);
    gpu_pool_item_destroy(pool->device, &e->item);
    free(e);
    freed++;
  }
  return freed;
}

uint32_t gpu_pool_clear(gpu_pool *pool) {
  uint32_t freed = 0;
  while (pool->oldest) {
    gpu_pool_entry *e = pool->oldest;
    unlink_entry(pool, e);
    gpu_pool_item_destroy(pool->device, &e->item);
    free(e);
    freed++;
  }
  return freed;
}

void gpu_pool_next_round(gpu_pool *pool) {
  pool->round++;
}
