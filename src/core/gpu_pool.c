/* gpu_pool.c -- the pool of device buffers that wait to be used again.
 *
 * See gpu_pool.h. No mruby header is included here, on purpose.
 *
 * The waiting buffers of one size and usage are a class: a list with the
 * buffer put last at its front, which is the one taken. Buffers of a size
 * that is no longer asked for therefore stay at the back and grow old. The
 * classes are in a hash table, and a class exists only while a buffer waits
 * in it, so finding a buffer, or finding that there is none, walks the few
 * classes of one bucket and never the buffers.
 *
 * Every entry is also on one list in the order they were put, which is the
 * order they are given back to the device in.
 */
#include "gpu_pool.h"
#include <stdlib.h>

struct gpu_pool_class {
  VkDeviceSize       bytes;
  VkBufferUsageFlags usage;
  gpu_pool_entry    *front;        /* the buffer put last; never NULL */
  gpu_pool_class    *next;         /* in the bucket */
};

struct gpu_pool_entry {
  gpu_pool_item   item;
  uint32_t        round;           /* the pool's round when it was put */
  uint64_t        clock;           /* and its clock */
  gpu_pool_class *cls;
  gpu_pool_entry *class_prev, *class_next;   /* towards the front, and the back */
  gpu_pool_entry *older, *newer;
};

static uint32_t bucket_of(VkDeviceSize bytes, VkBufferUsageFlags usage) {
  uint64_t h = (uint64_t)bytes * 0x9E3779B97F4A7C15ull;
  h ^= (uint64_t)usage * 0xC2B2AE3D27D4EB4Full;
  return (uint32_t)(h >> 40) % GPU_POOL_BUCKETS;
}

static VkDeviceSize cost_of(const gpu_pool_item *item) {
  return item->allocated < GPU_POOL_MIN_COST ? GPU_POOL_MIN_COST : item->allocated;
}

/* Where the bucket points at the class of this size and usage, or at the
 * NULL that ends the bucket when there is none. */
static gpu_pool_class **find_class(gpu_pool *pool, VkDeviceSize bytes, VkBufferUsageFlags usage) {
  gpu_pool_class **at = &pool->buckets[bucket_of(bytes, usage)];
  while (*at && ((*at)->bytes != bytes || (*at)->usage != usage)) at = &(*at)->next;
  return at;
}

void gpu_pool_item_destroy(VkDevice device, const gpu_pool_item *item) {
  vkDestroyBuffer(device, item->buffer, NULL);
  vkFreeMemory(device, item->memory, NULL);
}

void gpu_pool_init(gpu_pool *pool, VkDevice device) {
  for (uint32_t i = 0; i < GPU_POOL_BUCKETS; i++) pool->buckets[i] = NULL;
  pool->device = device;
  pool->oldest = pool->newest = NULL;
  pool->bytes = pool->cost = 0;
  pool->count = 0;
  pool->limit = 0;
  pool->round = 0;
  pool->clock = 0;
  pool->hits = pool->misses = 0;
}

/* Take `e` out of the pool: off both lists, and its class with it when it
 * was the last one there. The entry itself stays. */
static void unlink_entry(gpu_pool *pool, gpu_pool_entry *e) {
  gpu_pool_class *cls = e->cls;
  if (e->class_prev) e->class_prev->class_next = e->class_next; else cls->front = e->class_next;
  if (e->class_next) e->class_next->class_prev = e->class_prev;
  if (!cls->front) {
    gpu_pool_class **at = find_class(pool, cls->bytes, cls->usage);
    *at = cls->next;
    free(cls);
  }

  if (e->older) e->older->newer = e->newer; else pool->oldest = e->newer;
  if (e->newer) e->newer->older = e->older; else pool->newest = e->older;

  pool->bytes -= e->item.allocated;
  pool->cost -= cost_of(&e->item);
  pool->count--;
}

/* Give the oldest entry back to the device. */
static void destroy_oldest(gpu_pool *pool) {
  gpu_pool_entry *e = pool->oldest;
  unlink_entry(pool, e);
  gpu_pool_item_destroy(pool->device, &e->item);
  free(e);
}

int gpu_pool_put(gpu_pool *pool, const gpu_pool_item *item) {
  const VkDeviceSize cost = cost_of(item);
  if (pool->count >= GPU_POOL_MAX_BUFFERS) return 0;
  if (pool->cost > pool->limit || cost > pool->limit - pool->cost) return 0;

  gpu_pool_entry *e = malloc(sizeof(*e));
  if (!e) return 0;
  gpu_pool_class **at = find_class(pool, item->bytes, item->usage);
  gpu_pool_class *cls = *at;
  if (!cls) {
    cls = malloc(sizeof(*cls));
    if (!cls) {
      free(e);
      return 0;
    }
    cls->bytes = item->bytes;
    cls->usage = item->usage;
    cls->front = NULL;
    cls->next = NULL;
    *at = cls;
  }
  e->item = *item;
  e->round = pool->round;
  e->clock = pool->clock;
  e->cls = cls;

  e->class_prev = NULL;
  e->class_next = cls->front;
  if (cls->front) cls->front->class_prev = e;
  cls->front = e;

  e->newer = NULL;
  e->older = pool->newest;
  if (pool->newest) pool->newest->newer = e; else pool->oldest = e;
  pool->newest = e;

  pool->bytes += item->allocated;
  pool->cost += cost;
  pool->count++;
  return 1;
}

int gpu_pool_take(gpu_pool *pool, VkDeviceSize bytes, VkBufferUsageFlags usage,
                  gpu_pool_item *item) {
  gpu_pool_class *cls = *find_class(pool, bytes, usage);
  if (!cls) return 0;
  gpu_pool_entry *e = cls->front;
  *item = e->item;
  unlink_entry(pool, e);
  free(e);
  pool->hits++;
  return 1;
}

uint32_t gpu_pool_trim(gpu_pool *pool, uint32_t most) {
  uint32_t freed = 0;
  pool->clock++;
  while (freed < most && pool->oldest &&
         (pool->round - pool->oldest->round >= GPU_POOL_MAX_ROUNDS ||
          pool->clock - pool->oldest->clock >= GPU_POOL_MAX_AGE)) {
    destroy_oldest(pool);
    freed++;
  }
  return freed;
}

uint32_t gpu_pool_set_limit(gpu_pool *pool, VkDeviceSize limit) {
  uint32_t freed = 0;
  pool->limit = limit;
  while (pool->oldest && pool->cost > limit) {
    destroy_oldest(pool);
    freed++;
  }
  return freed;
}

uint32_t gpu_pool_clear(gpu_pool *pool) {
  uint32_t freed = 0;
  while (pool->oldest) {
    destroy_oldest(pool);
    freed++;
  }
  return freed;
}

void gpu_pool_next_round(gpu_pool *pool) {
  pool->round++;
}
