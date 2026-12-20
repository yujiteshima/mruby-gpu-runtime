/* gpu_profile_core.c -- plain-C profiler core for mruby, Spinel, and C callers.
 *
 * Implements timestamp-query dispatch timing, wait and host-transfer
 * recording, element-wise fusion suggestions, memory/GC spike diagnostics,
 * automatic roofline classification, device copy bandwidth probing,
 * VK_KHR_performance_query inspection, benchmarking, text table formatting,
 * and Chrome trace JSON export without any mruby or Spinel dependency.
 *
 * Core rules (gpu_core.h):
 *  - No mruby header, no Spinel header, no <math.h> (-lm is not linked).
 *  - Errors are recorded via gpu_core_fail() / gpu_fail_vk() and returned
 *    as -1 or NULL.
 */
#include "gpu_profile_internal.h"
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NOT_RUN PROF_NOT_RUN
#define LABEL_MAX PROF_LABEL_MAX

/* ---- Math helpers without <math.h> (no -lm link requirement) ---- */

int gpu_prof_isfinite(double x) {
  uint64_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ffu) != 0x7ffu;
}

static double prof_sqrt(double x) {
  if (!(x > 0.0) || !gpu_prof_isfinite(x)) return 0.0;
  uint64_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  bits = (bits >> 1) + (UINT64_C(0x3ff0000000000000) >> 1);
  double g = 0.0;
  memcpy(&g, &bits, sizeof(g));
  for (int i = 0; i < 8; i++) {
    g = 0.5 * (g + x / g);
  }
  return g;
}

/* ---- Dynamic string builder ---- */

void gpu_prof_sb_init(ProfStrBuf *sb, size_t initial_cap) {
  memset(sb, 0, sizeof(*sb));
  if (initial_cap < 64) initial_cap = 64;
  sb->data = malloc(initial_cap);
  if (!sb->data) {
    sb->oom = 1;
    return;
  }
  sb->cap = initial_cap;
  sb->data[0] = '\0';
}

static int sb_reserve(ProfStrBuf *sb, size_t extra) {
  if (sb->oom) return 0;
  if (extra > SIZE_MAX - sb->len - 1) {
    sb->oom = 1;
    return 0;
  }
  size_t need = sb->len + extra + 1;
  if (need <= sb->cap) return 1;
  size_t ncap = sb->cap ? sb->cap : 64;
  while (ncap < need) {
    if (ncap > SIZE_MAX / 2) { ncap = need; break; }
    ncap *= 2;
  }
  char *p = realloc(sb->data, ncap);
  if (!p) {
    sb->oom = 1;
    return 0;
  }
  sb->data = p;
  sb->cap = ncap;
  return 1;
}

void gpu_prof_sb_cat(ProfStrBuf *sb, const char *s, size_t n) {
  if (n == 0 || !sb_reserve(sb, n)) return;
  memcpy(sb->data + sb->len, s, n);
  sb->len += n;
  sb->data[sb->len] = '\0';
}

void gpu_prof_sb_cat_cstr(ProfStrBuf *sb, const char *s) {
  if (!s) return;
  gpu_prof_sb_cat(sb, s, strlen(s));
}

void gpu_prof_sb_catf(ProfStrBuf *sb, const char *fmt, ...) {
  if (sb->oom) return;
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  int n = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (n < 0) {
    va_end(ap2);
    return;
  }
  if (!sb_reserve(sb, (size_t)n)) {
    va_end(ap2);
    return;
  }
  vsnprintf(sb->data + sb->len, (size_t)n + 1, fmt, ap2);
  va_end(ap2);
  sb->len += (size_t)n;
}

char *gpu_prof_sb_finish(ProfStrBuf *sb) {
  if (sb->oom) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
    return NULL;
  }
  char *out = sb->data;
  sb->data = NULL;
  sb->len = sb->cap = 0;
  return out;
}

#define sb_init     gpu_prof_sb_init
#define sb_cat      gpu_prof_sb_cat
#define sb_cat_cstr gpu_prof_sb_cat_cstr
#define sb_catf     gpu_prof_sb_catf
#define sb_finish   gpu_prof_sb_finish

/* ---- Global profiler state ---- */

typedef struct {
  uint32_t d0, b0, t0, m0, g0;
  uint64_t start;
  uint64_t start_live;
  uint64_t start_pool;
} ProfMark;

typedef struct {
  int      ok;
  uint64_t bytes;
  uint64_t transferred;
  uint32_t iterations;
  double   median_ns;
  double   bw_gb_s;
  int      bw_ok;
  int      used_gpu;
} BandwidthResult;

typedef struct {
  uint32_t samples;
  double   mean_us;
  double   stddev_us;
  double   min_us;
  double   median_us;
  double   max_us;
  double  *times_us;
} BenchStats;

struct gpu_core_bench {
  uint32_t   n;
  uint32_t   warmup;
  char       device[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  int        has_gpu;
  BenchStats cpu;
  BenchStats gpu;
  char      *text;
};

static struct {
  ProfMark *marks;
  uint32_t  depth;
  uint32_t  marks_cap;

  int asked;
  int timestamps;
  int batch_queries;
  uint32_t batch_first;
  uint64_t gpu_end;
  VkQueryPool pool;

  ProfDispatch *d; uint32_t nd, cd;
  ProfBatch    *b; uint32_t nb, cb;
  ProfTransfer *t; uint32_t nt, ct;
  ProfMemEvent *m; uint32_t nm, cm;
  ProfGcEvent  *g; uint32_t ng, cg;
  char        **l; uint32_t nl, cl;
  char       **src; uint32_t nsrc, csrc;
  uint64_t lost;
  uint64_t ts[GPU_PROFILE_QUERIES];

  /* Cached device copy bandwidth from GPU.measure_bandwidth. */
  int             bw_valid;
  double          bw_gb_s;
  int             bw_gpu;
  uint64_t        bw_bytes;
  BandwidthResult bw_last;

  /* Cached VK_KHR_performance_query availability and counter metadata. */
  int              counters_queried;
  int              counters_supported;
  char            *counters_reason;
  ProfCounterInfo *counters;
  uint32_t         ncounters;

  /* Active GPU.benchmark session. */
  int       bench_active;
  uint32_t  bench_n;
  uint32_t  bench_warmup;
  int       bench_want_ts;
  int       bench_use_ts;
  uint64_t *bench_cpu_ns;
  uint64_t *bench_gpu_ns;
  uint32_t  bench_gpu_count;
  uint64_t  bench_t0;
} P;

static gpu_core_profile_source_fn g_source_fn = NULL;

void gpu_core_profile_set_source_fn(gpu_core_profile_source_fn fn) {
  g_source_fn = fn;
}

/* For test/capi only. */
static struct {
  int      active;
  uint32_t count;
  uint32_t valid_bits;
  float    period;
  uint64_t ts[GPU_PROFILE_QUERIES];
} P_test;

int gpu_profile_test_set_timestamps(const uint64_t *ts, uint32_t count,
                                    float period, uint32_t valid_bits) {
  if (!ts || count == 0) {
    P_test.active = 0;
    P_test.count = 0;
    return 1;
  }
  if (count > GPU_PROFILE_QUERIES) return 0;
  memcpy(P_test.ts, ts, count * sizeof(uint64_t));
  P_test.count = count;
  P_test.period = period;
  P_test.valid_bits = valid_bits;
  P_test.active = 1;
  return 1;
}

/* ---- Helpers ---- */

static char *dup_cstr(const char *s) {
  if (!s) return NULL;
  size_t n = strlen(s) + 1;
  char *copy = malloc(n);
  if (copy) memcpy(copy, s, n);
  return copy;
}

static char *dup_cstr_bounded(const char *s, size_t max_len) {
  if (!s) return dup_cstr("");
  size_t n = 0;
  while (n < max_len && s[n] != '\0') n++;
  char *copy = malloc(n + 1);
  if (!copy) return NULL;
  if (n) memcpy(copy, s, n);
  copy[n] = '\0';
  return copy;
}

static void counters_free_list(ProfCounterInfo *list, uint32_t count) {
  if (!list) return;
  for (uint32_t i = 0; i < count; i++) {
    free(list[i].name);
    free(list[i].category);
    free(list[i].description);
  }
  free(list);
}

static void counters_cache_clear(void) {
  free(P.counters_reason);
  P.counters_reason = NULL;
  counters_free_list(P.counters, P.ncounters);
  P.counters = NULL;
  P.ncounters = 0;
  P.counters_supported = 0;
  P.counters_queried = 0;
}

static ProfCounterInfo *counters_copy(const ProfCounterInfo *src, uint32_t count) {
  if (count == 0) return NULL;
  ProfCounterInfo *dst = calloc(count, sizeof(*dst));
  if (!dst) return NULL;
  for (uint32_t i = 0; i < count; i++) {
    dst[i].index = src[i].index;
    dst[i].name = dup_cstr(src[i].name ? src[i].name : "");
    dst[i].category = dup_cstr(src[i].category ? src[i].category : "");
    dst[i].description = dup_cstr(src[i].description ? src[i].description : "");
    dst[i].unit = src[i].unit;
    dst[i].scope = src[i].scope;
    dst[i].storage = src[i].storage;
    if (!dst[i].name || !dst[i].category || !dst[i].description) {
      counters_free_list(dst, i + 1);
      return NULL;
    }
  }
  return dst;
}

static int grow(void **p, uint32_t *cap, size_t elem) {
  uint64_t n = *cap ? (uint64_t)*cap * 2 : 64;
  if (n > UINT32_MAX || n > SIZE_MAX / elem) return 0;
  void *q = realloc(*p, (size_t)n * elem);
  if (!q) return 0;
  *p = q;
  *cap = (uint32_t)n;
  return 1;
}
#define ROOM(arr, len, cap) ((len) < (cap) || grow((void **)&(arr), &(cap), sizeof(*(arr))))

static void log_clear(void) {
  for (uint32_t i = 0; i < P.nl; i++) free(P.l[i]);
  for (uint32_t i = 0; i < P.nsrc; i++) free(P.src[i]);
  free(P.d); free(P.b); free(P.t); free(P.m); free(P.g); free(P.l); free(P.src);
  P.d = NULL; P.b = NULL; P.t = NULL; P.m = NULL; P.g = NULL; P.l = NULL; P.src = NULL;
  P.nd = P.cd = P.nb = P.cb = P.nt = P.ct = P.nm = P.cm = P.ng = P.cg = 0;
  P.nl = P.cl = P.nsrc = P.csrc = 0;
  P.lost = 0;
  P.batch_first = 0;
  P.batch_queries = 0;
  P.gpu_end = 0;
}

static uint32_t intern_str(char ***arr, uint32_t *len, uint32_t *cap, const char *s) {
  if (!s) return NOT_RUN;
  for (uint32_t i = 0; i < *len; i++) {
    if (strcmp((*arr)[i], s) == 0) return i;
  }
  if (!ROOM(*arr, *len, *cap)) return NOT_RUN;
  char *copy = dup_cstr(s);
  if (!copy) return NOT_RUN;
  (*arr)[*len] = copy;
  return (*len)++;
}

static uint32_t intern_label(const char *s) {
  return intern_str(&P.l, &P.nl, &P.cl, s ? s : "unnamed");
}

static uint32_t capture_source(void) {
  if (!g_source_fn) return NOT_RUN;
  char buf[1024];
  buf[0] = '\0';
  if (!g_source_fn(buf, sizeof(buf)) || buf[0] == '\0') return NOT_RUN;
  return intern_str(&P.src, &P.nsrc, &P.csrc, buf);
}

static int64_t clamp_i64(uint64_t v) {
  return v > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)v;
}

static uint64_t add_sat_u64(uint64_t a, uint64_t b) {
  return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

/* ---- Element-wise fusion heuristic ---- */

static int elemwise_label(const char *label) {
  if (!label || !label[0]) return 0;
  static const char *const skip[] = {
    "fuse", "sum", "sum_int", "dot", "reduce", "cmag",
    "matmul", "conv", "transpose", "sort", "scan", "hist", "histogram",
  };
  for (size_t i = 0; i < sizeof(skip) / sizeof(skip[0]); i++) {
    if (strcmp(label, skip[i]) == 0) return 0;
  }
  if (strncmp(label, "fft_", 4) == 0 ||
      strncmp(label, "sum_", 4) == 0 ||
      strncmp(label, "reduce_", 7) == 0) {
    return 0;
  }
  return 1;
}

static int buf_seen(GpuBuffer **bufs, uint32_t count, const GpuBuffer *target) {
  for (uint32_t i = 0; i < count; i++) {
    if (bufs[i] == target) return 1;
    if (target->id != 0 && bufs[i]->id == target->id) return 1;
  }
  return 0;
}

/* ---- Timestamp math ---- */

static int ticks_ns(uint64_t ticks, float period, uint64_t *out) {
  const double two64 = 18446744073709551616.0;
  const double ns = (double)ticks * (double)period + 0.5;
  if (!(period > 0.0f) || !gpu_prof_isfinite(ns) || !(ns >= 0.0) || ns >= two64) return 0;
  *out = (uint64_t)ns;
  return 1;
}

/* ---- Hardware performance counters (VK_KHR_performance_query) ---- */

static int has_device_ext_local(VkPhysicalDevice dev, const char *name) {
  uint32_t count = 0;
  if (vkEnumerateDeviceExtensionProperties(dev, NULL, &count, NULL) != VK_SUCCESS || count == 0) {
    return 0;
  }
  VkExtensionProperties *props = malloc(sizeof(*props) * count);
  if (!props) return 0;
  VkResult r = vkEnumerateDeviceExtensionProperties(dev, NULL, &count, props);
  int found = 0;
  if (r == VK_SUCCESS || r == VK_INCOMPLETE) {
    for (uint32_t i = 0; i < count; i++) {
      if (strcmp(props[i].extensionName, name) == 0) { found = 1; break; }
    }
  }
  free(props);
  return found;
}

#ifdef VK_KHR_performance_query
static const char *counter_unit_name(VkPerformanceCounterUnitKHR u) {
  switch (u) {
    case VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR:          return "generic";
    case VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR:       return "percentage";
    case VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR:      return "nanoseconds";
    case VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR:            return "bytes";
    case VK_PERFORMANCE_COUNTER_UNIT_BYTES_PER_SECOND_KHR: return "bytes_per_second";
    case VK_PERFORMANCE_COUNTER_UNIT_KELVIN_KHR:           return "kelvin";
    case VK_PERFORMANCE_COUNTER_UNIT_WATTS_KHR:            return "watts";
    case VK_PERFORMANCE_COUNTER_UNIT_VOLTS_KHR:            return "volts";
    case VK_PERFORMANCE_COUNTER_UNIT_AMPS_KHR:             return "amps";
    case VK_PERFORMANCE_COUNTER_UNIT_HERTZ_KHR:            return "hertz";
    case VK_PERFORMANCE_COUNTER_UNIT_CYCLES_KHR:           return "cycles";
    default:                                               return "unknown";
  }
}

static const char *counter_scope_name(VkPerformanceCounterScopeKHR s) {
  switch (s) {
    case VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_BUFFER_KHR: return "command_buffer";
    case VK_PERFORMANCE_COUNTER_SCOPE_RENDER_PASS_KHR:    return "render_pass";
    case VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR:        return "command";
    default:                                              return "unknown";
  }
}

static const char *counter_storage_name(VkPerformanceCounterStorageKHR st) {
  switch (st) {
    case VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR:   return "int32";
    case VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR:   return "int64";
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR:  return "uint32";
    case VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR:  return "uint64";
    case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR: return "float32";
    case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR: return "float64";
    default:                                         return "unknown";
  }
}
#endif

static void ensure_counters_queried(void) {
  if (P.counters_queried || !g_ctx.initialized) return;
  P.counters_queried = 1;
  P.counters_supported = 0;
  P.ncounters = 0;
  P.counters = NULL;

#ifndef VK_KHR_performance_query
  P.counters_reason = dup_cstr("built against Vulkan headers without VK_KHR_performance_query");
  return;
#else
  if (g_ctx.api_version < VK_API_VERSION_1_1) {
    P.counters_reason = dup_cstr("device Vulkan API version is below 1.1");
    return;
  }
  if (!has_device_ext_local(g_ctx.physical_device, VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME)) {
    P.counters_reason = dup_cstr("device does not advertise VK_KHR_performance_query");
    return;
  }
  VkPhysicalDevicePerformanceQueryFeaturesKHR pf = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR
  };
  VkPhysicalDeviceFeatures2 f2 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    .pNext = &pf
  };
  vkGetPhysicalDeviceFeatures2(g_ctx.physical_device, &f2);
  if (pf.performanceCounterQueryPools != VK_TRUE) {
    P.counters_reason = dup_cstr("performanceCounterQueryPools feature is not supported");
    return;
  }
  PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR enum_fn =
    (PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR)(void *)
      vkGetInstanceProcAddr(g_ctx.instance,
        "vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR");
  if (!enum_fn) {
    P.counters_reason = dup_cstr(
      "vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR is unavailable");
    return;
  }

  uint32_t count = 0;
  VkResult r = enum_fn(g_ctx.physical_device, g_ctx.queue_family, &count, NULL, NULL);
  if (r != VK_SUCCESS) {
    char msg[160];
    snprintf(msg, sizeof(msg), "counter enumeration failed (VkResult %d)", (int)r);
    P.counters_reason = dup_cstr(msg);
    return;
  }
  P.counters_supported = 1;
  P.counters_reason = dup_cstr(
    "counter metadata enumerated; per-dispatch sampling is not enabled");
  if (count == 0) return;

  VkPerformanceCounterKHR *raw = calloc(count, sizeof(*raw));
  VkPerformanceCounterDescriptionKHR *descs = calloc(count, sizeof(*descs));
  ProfCounterInfo *list = calloc(count, sizeof(*list));
  if (!raw || !descs || !list) {
    free(raw); free(descs); free(list);
    return;
  }
  for (uint32_t i = 0; i < count; i++) {
    raw[i].sType = VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR;
    descs[i].sType = VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR;
  }
  r = enum_fn(g_ctx.physical_device, g_ctx.queue_family, &count, raw, descs);
  if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
    free(raw); free(descs); free(list);
    free(P.counters_reason);
    char msg[160];
    snprintf(msg, sizeof(msg), "counter metadata read failed (VkResult %d)", (int)r);
    P.counters_reason = dup_cstr(msg);
    return;
  }
  uint32_t out_n = 0;
  for (uint32_t i = 0; i < count; i++) {
    list[out_n].index = i;
    list[out_n].name = dup_cstr_bounded(descs[i].name, VK_MAX_DESCRIPTION_SIZE);
    list[out_n].category = dup_cstr_bounded(descs[i].category, VK_MAX_DESCRIPTION_SIZE);
    list[out_n].description = dup_cstr_bounded(descs[i].description, VK_MAX_DESCRIPTION_SIZE);
    list[out_n].unit = counter_unit_name(raw[i].unit);
    list[out_n].scope = counter_scope_name(raw[i].scope);
    list[out_n].storage = counter_storage_name(raw[i].storage);
    if (!list[out_n].name || !list[out_n].category || !list[out_n].description) {
      free(list[out_n].name);
      free(list[out_n].category);
      free(list[out_n].description);
      break;
    }
    out_n++;
  }
  free(raw);
  free(descs);
  P.counters = list;
  P.ncounters = out_n;
#endif
}

/* ---- Memory & GC hooks called by gpu_buffer.c ---- */

void gpu_profile_core_alloc(uint64_t size, uint64_t allocated, int from_pool,
                            uint64_t live_bytes, uint64_t pool_bytes) {
  if (!ROOM(P.m, P.nm, P.cm)) {
    P.lost++;
    return;
  }
  ProfMemEvent *e = &P.m[P.nm++];
  e->time_ns = gpu_profile_now();
  e->size = size;
  e->allocated = allocated;
  e->live_bytes = live_bytes;
  e->pool_bytes = pool_bytes;
  e->source = capture_source();
  e->kind = from_pool ? PROF_MEM_ALLOC_HIT : PROF_MEM_ALLOC_MISS;
}

void gpu_profile_core_free(uint64_t allocated, int to_pool,
                           uint64_t live_bytes, uint64_t pool_bytes) {
  if (!ROOM(P.m, P.nm, P.cm)) {
    P.lost++;
    return;
  }
  ProfMemEvent *e = &P.m[P.nm++];
  e->time_ns = gpu_profile_now();
  e->size = allocated;
  e->allocated = allocated;
  e->live_bytes = live_bytes;
  e->pool_bytes = pool_bytes;
  e->source = NOT_RUN;
  e->kind = to_pool ? PROF_MEM_FREE_POOL : PROF_MEM_FREE_DEV;
}

void gpu_profile_core_gc(int retry, uint64_t start_ns, uint64_t end_ns,
                         uint64_t bytes_before, uint64_t bytes_after,
                         uint64_t graveyard_bytes,
                         uint32_t buffers_before, uint32_t buffers_after) {
  if (!ROOM(P.g, P.ng, P.cg)) {
    P.lost++;
    return;
  }
  ProfGcEvent *g = &P.g[P.ng++];
  g->start = start_ns;
  g->end = end_ns > start_ns ? end_ns : start_ns;
  g->bytes_before = bytes_before;
  g->bytes_after = bytes_after;
  g->graveyard_bytes = graveyard_bytes;
  g->buffers_before = buffers_before;
  g->buffers_after = buffers_after;
  g->retry = retry ? 1 : 0;
}

/* ---- Dispatch / batch / transfer hooks ---- */

static void prof_hook_batch_begin(VkCommandBuffer cmd) {
  P.batch_first = P.nd;
  P.batch_queries = P.timestamps;
  if (P.batch_queries) {
    vkCmdResetQueryPool(cmd, P.pool, 0, GPU_PROFILE_QUERIES);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, P.pool, 0);
  }
}

static int prof_hook_batch_full(void) {
  return P.batch_queries && (uint64_t)g_ctx.batch_dispatches + 2 > GPU_PROFILE_QUERIES;
}

static void prof_hook_dispatch(VkCommandBuffer cmd, uint32_t index, const char *label,
                               uint32_t group_x, uint32_t group_y, uint32_t group_z,
                               GpuBuffer **bufs, uint32_t num_storage,
                               GpuBuffer **uniforms, uint32_t num_uniform,
                               uint64_t record_start) {
  uint32_t query = 0;
  if (P.batch_queries && index + 1 < GPU_PROFILE_QUERIES) {
    query = index + 1;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, P.pool, query);
  }
  uint32_t l = intern_label(label);
  if (l == NOT_RUN || !ROOM(P.d, P.nd, P.cd)) {
    P.lost++;
    return;
  }
  ProfDispatch *d = &P.d[P.nd++];
  memset(d, 0, sizeof(*d));
  d->label = l;
  d->source = capture_source();
  d->batch = NOT_RUN;
  d->query = query;
  d->groups[0] = group_x;
  d->groups[1] = group_y;
  d->groups[2] = group_z;
  d->record_start = record_start;
  d->record_end = gpu_profile_now();

  uint64_t total_bytes = 0;
  for (uint32_t i = 0; i < num_storage; i++) {
    GpuBuffer *b = bufs[i];
    if (!buf_seen(bufs, i, b)) {
      total_bytes = add_sat_u64(total_bytes, (uint64_t)b->size);
      if (d->nbuf_ids < PROF_MAX_BUF_IDS) d->buf_ids[d->nbuf_ids++] = b->id;
      else d->buf_ids_trunc = 1;
    }
  }
  for (uint32_t i = 0; i < num_uniform; i++) {
    GpuBuffer *u = uniforms[i];
    if (!buf_seen(bufs, num_storage, u) && !buf_seen(uniforms, i, u)) {
      total_bytes = add_sat_u64(total_bytes, (uint64_t)u->size);
    }
  }
  d->bytes = total_bytes;

  if (num_storage >= 1 && elemwise_label(label)) {
    const uint64_t c0 = (uint64_t)bufs[0]->count;
    const uint64_t s0 = (uint64_t)bufs[0]->size;
    int all_count = c0 > 0;
    int all_bytes = s0 > 0;
    for (uint32_t i = 1; i < num_storage; i++) {
      if ((uint64_t)bufs[i]->count != c0) all_count = 0;
      if ((uint64_t)bufs[i]->size != s0) all_bytes = 0;
    }
    if (all_count) {
      d->same_size = 1;
      d->elem_count = c0;
      d->elem_bytes = all_bytes ? s0 : 0;
    }
  }
}

static void prof_hook_batch_done(GpuFlushReason why, uint64_t start, uint64_t end, int ok) {
  const uint32_t first = P.batch_first, last = P.nd;
  const int queries = P.batch_queries;
  P.batch_first = P.nd;
  P.batch_queries = 0;
  if (!ROOM(P.b, P.nb, P.cb)) {
    P.lost++;
    return;
  }
  const uint32_t bi = P.nb++;
  ProfBatch *b = &P.b[bi];
  memset(b, 0, sizeof(*b));
  b->reason = why;
  b->dispatches = last - first;
  b->start = start;
  b->end = end > start ? end : start;
  b->failed = !ok;
  const uint64_t window = b->end - b->start;

  uint32_t nq = 0;
  for (uint32_t i = first; i < last; i++) {
    if (P.d[i].query + 1 > nq) nq = P.d[i].query + 1;
  }
  float period = g_ctx.timestamp_period;
  uint32_t bits = g_ctx.timestamp_valid_bits;
  int have = 0;
  uint64_t span = 0;
  if (ok && queries && nq > 1) {
    if (P_test.active) {
      have = nq <= P_test.count;
      if (have) memcpy(P.ts, P_test.ts, nq * sizeof(uint64_t));
      period = P_test.period;
      bits = P_test.valid_bits;
    } else {
      VkResult r = vkGetQueryPoolResults(g_ctx.device, P.pool, 0, nq, nq * sizeof(uint64_t), P.ts,
                                         sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
      have = r == VK_SUCCESS;
    }
  }
  const uint64_t mask = bits >= 64 ? UINT64_MAX : (((uint64_t)1 << bits) - 1);
  const uint64_t max_span = window < (UINT64_MAX - 1000000) / 2
                              ? 2 * window + 1000000
                              : UINT64_MAX;
  if (have) {
    if (!ticks_ns((P.ts[nq - 1] - P.ts[0]) & mask, period, &span) || span > max_span) {
      have = 0;
    }
  }

  if (have) {
    uint64_t base = b->end > span ? b->end - span : 0;
    if (base < b->start) base = b->start;
    if (base < P.gpu_end) base = P.gpu_end;
    uint64_t prev = 0;
    for (uint32_t i = first; i < last; i++) {
      ProfDispatch *d = &P.d[i];
      uint64_t s = prev, e = prev;
      if (d->query &&
          (!ticks_ns((P.ts[d->query - 1] - P.ts[0]) & mask, period, &s) || s > max_span ||
           !ticks_ns((P.ts[d->query] - P.ts[0]) & mask, period, &e) || e > max_span)) {
        have = 0;
        break;
      }
      if (s < prev) s = prev;
      if (e < s) e = s;
      d->start = base + s;
      d->end = base + e;
      d->gpu = 1;
      d->batch = bi;
      prev = e;
    }
    if (have) {
      b->gpu = 1;
      b->gpu_ns = span > prev ? span : prev;
      P.gpu_end = base + b->gpu_ns;
    }
  }
  if (!have) {
    const uint32_t k = last - first;
    for (uint32_t j = 0; j < k; j++) {
      ProfDispatch *d = &P.d[first + j];
      d->start = b->start + window * j / k;
      d->end = b->start + window * (j + 1) / k;
      d->gpu = 0;
      d->batch = bi;
    }
    if (b->end > P.gpu_end) P.gpu_end = b->end;
  }
}

static void prof_hook_transfer(VkDeviceSize bytes, uint64_t start, uint64_t end) {
  if (!ROOM(P.t, P.nt, P.ct)) {
    P.lost++;
    return;
  }
  ProfTransfer *t = &P.t[P.nt++];
  t->bytes = (uint64_t)bytes;
  t->start = start;
  t->end = end > start ? end : start;
}

static void bench_free_working(void) {
  free(P.bench_cpu_ns);
  free(P.bench_gpu_ns);
  P.bench_cpu_ns = NULL;
  P.bench_gpu_ns = NULL;
  P.bench_active = 0;
  P.bench_n = 0;
  P.bench_warmup = 0;
  P.bench_gpu_count = 0;
}

static void prof_hook_shutdown(void) {
  if (P.pool != VK_NULL_HANDLE) vkDestroyQueryPool(g_ctx.device, P.pool, NULL);
  P.pool = VK_NULL_HANDLE;
  log_clear();
  counters_cache_clear();
  bench_free_working();
  free(P.marks);
  P.marks = NULL;
  P.depth = P.marks_cap = 0;
  P.bw_valid = 0;
  P.bw_gb_s = 0.0;
  P.bw_gpu = 0;
  P.bw_bytes = 0;
  memset(&P.bw_last, 0, sizeof(P.bw_last));
  P_test.active = 0;
  P_test.count = 0;
  gpu_profiling = 0;
}

const gpu_core_profiler gpu_profile_core_hooks = {
  prof_hook_batch_begin,
  prof_hook_batch_full,
  prof_hook_dispatch,
  prof_hook_batch_done,
  prof_hook_transfer,
  prof_hook_shutdown,
};

/* ---- Shared formatting & classification helpers ---- */

static const char *const reason_names[GPU_FLUSH_REASON_COUNT] = {
  "sync", "buffer", "descriptor_sets", "push_constants", "eager", "sync_mode", "profile",
  "timestamp_queries", "memory"
};

const char *gpu_prof_reason_name(GpuFlushReason r) {
  return (unsigned)r < GPU_FLUSH_REASON_COUNT ? reason_names[r] : "unknown";
}

const char *gpu_prof_bottleneck_name(uint8_t b) {
  switch (b) {
    case PROF_BOTTLENECK_MEMORY_BOUND:  return "memory_bound";
    case PROF_BOTTLENECK_LAUNCH_BOUND:  return "launch_bound";
    case PROF_BOTTLENECK_COMPUTE_BOUND: return "compute_bound";
    default:                            return NULL;
  }
}

const char *gpu_prof_mem_kind_name(uint8_t k) {
  switch (k) {
    case PROF_MEM_ALLOC_MISS: return "alloc_miss";
    case PROF_MEM_ALLOC_HIT:  return "alloc_hit";
    case PROF_MEM_FREE_POOL:  return "free_pool";
    case PROF_MEM_FREE_DEV:   return "free_device";
    default:                  return "unknown";
  }
}

const char *gpu_prof_label_of(const gpu_core_profile *r, const ProfDispatch *d) {
  return d->label < r->nl ? r->l[d->label] : "unnamed";
}

const char *gpu_prof_source_of(const gpu_core_profile *r, const ProfDispatch *d) {
  return d->source < r->nsrc ? r->src[d->source] : NULL;
}

uint64_t gpu_prof_since(const gpu_core_profile *r, uint64_t t) {
  return t > r->start ? t - r->start : 0;
}

uint32_t gpu_prof_fusion_group_of(const gpu_core_profile *r, uint32_t idx) {
  for (uint32_t i = 0; i < r->nf; i++) {
    if (idx >= r->f[i].start && idx < r->f[i].start + r->f[i].count) return i;
  }
  return NOT_RUN;
}

double gpu_prof_dispatch_bw(const ProfDispatch *d, int *ok_out) {
  const uint64_t ns = d->end > d->start ? d->end - d->start : 0;
  if (d->batch == NOT_RUN || d->bytes == 0 || ns == 0) {
    *ok_out = 0;
    return 0.0;
  }
  double v = (double)d->bytes / (double)ns;
  *ok_out = gpu_prof_isfinite(v) && v >= 0.0;
  return *ok_out ? v : 0.0;
}

double gpu_prof_ratio_to_peak(double bw_gb_s, int bw_ok, const gpu_core_profile *r, int *ok_out) {
  if (!bw_ok || !r->bw_valid || !(r->bw_gb_s > 0.0)) {
    *ok_out = 0;
    return 0.0;
  }
  double ratio = bw_gb_s / r->bw_gb_s;
  *ok_out = gpu_prof_isfinite(ratio) && ratio >= 0.0;
  return *ok_out ? ratio : 0.0;
}

const char *gpu_prof_us_fmt(char *out, size_t size, uint64_t ns) {
  snprintf(out, size, "%llu.%03llu", (unsigned long long)(ns / 1000),
           (unsigned long long)(ns % 1000));
  return out;
}

const char *gpu_prof_clock_words(const gpu_core_profile *r) {
  if (r->timestamps) return "GPU time from timestamp queries";
  return r->asked ? "CPU-side time: each batch's wait, shared equally by its dispatches "
                    "(this device has no timestamp queries)"
                  : "CPU-side time: each batch's wait, shared equally by its dispatches "
                    "(timestamps: false)";
}

/* ---- Fusion suggestions ---- */

static int share_storage_buf(const ProfDispatch *a, const ProfDispatch *b) {
  for (uint32_t i = 0; i < a->nbuf_ids; i++) {
    uint64_t id = a->buf_ids[i];
    if (id == 0) continue;
    for (uint32_t j = 0; j < b->nbuf_ids; j++) {
      if (b->buf_ids[j] == id) return 1;
    }
  }
  return 0;
}

static int can_fuse_pair(const ProfDispatch *prev, const ProfDispatch *cur) {
  if (!prev->same_size || !cur->same_size) return 0;
  if (prev->batch == NOT_RUN || prev->batch != cur->batch) return 0;
  if (prev->elem_count == 0 || prev->elem_count != cur->elem_count) return 0;
  if (prev->groups[0] != cur->groups[0] ||
      prev->groups[1] != cur->groups[1] ||
      prev->groups[2] != cur->groups[2]) {
    return 0;
  }
  return share_storage_buf(prev, cur);
}

static int build_fusion_runs(gpu_core_profile *r) {
  if (r->nd < 2) return 1;
  uint32_t cap = 0;
  uint32_t i = 0;
  while (i < r->nd) {
    if (!r->d[i].same_size || r->d[i].batch == NOT_RUN) {
      i++;
      continue;
    }
    uint32_t j = i + 1;
    uint64_t bytes = r->d[i].elem_bytes;
    uint64_t time_ns = r->d[i].end - r->d[i].start;
    while (j < r->nd && can_fuse_pair(&r->d[j - 1], &r->d[j])) {
      if (bytes != r->d[j].elem_bytes) bytes = 0;
      time_ns += r->d[j].end - r->d[j].start;
      j++;
    }
    if (j - i >= 2) {
      if (!ROOM(r->f, r->nf, cap)) return 0;
      FusionRun *fr = &r->f[r->nf++];
      fr->start = i;
      fr->count = j - i;
      fr->batch = r->d[i].batch;
      fr->elements = r->d[i].elem_count;
      fr->bytes = bytes;
      fr->time_ns = time_ns;
    }
    i = j;
  }
  return 1;
}

/* ---- Roofline classification ---- */

static uint8_t classify_bottleneck(uint64_t bytes, uint64_t ns, double ratio, int ratio_ok,
                                   int in_fusion, char **hint_out) {
  *hint_out = NULL;
  if (!ratio_ok || bytes == 0 || ns == 0) return PROF_BOTTLENECK_NONE;

  const double time_us = (double)ns / 1000.0;
  const double pct = ratio * 100.0;
  char buf[256];

  if (ratio >= 0.50) {
    if (in_fusion) {
      snprintf(buf, sizeof(buf),
        "Memory-bandwidth bound (%.1f%% of measured copy BW); fuse adjacent passes with GPU.fuse to cut round-trips",
        pct);
    } else {
      snprintf(buf, sizeof(buf),
        "Memory-bandwidth bound (%.1f%% of measured copy BW); reduce buffer traffic via GPU.fuse or narrower dtypes",
        pct);
    }
    *hint_out = dup_cstr(buf);
    return PROF_BOTTLENECK_MEMORY_BOUND;
  }

  if ((bytes <= 65536 || time_us <= 20.0) && ratio < 0.25) {
    if (in_fusion) {
      snprintf(buf, sizeof(buf),
        "Launch/overhead bound (%.1f%% BW, %llu bytes, %.1f us); fuse with GPU.fuse or keep batched",
        pct, (unsigned long long)bytes, time_us);
    } else {
      snprintf(buf, sizeof(buf),
        "Launch/overhead bound (%.1f%% BW, %llu bytes, %.1f us); batch more work or increase array size",
        pct, (unsigned long long)bytes, time_us);
    }
    *hint_out = dup_cstr(buf);
    return PROF_BOTTLENECK_LAUNCH_BOUND;
  }

  snprintf(buf, sizeof(buf),
    "Compute or latency bound (%.1f%% of measured copy BW); inspect shader math, branching, or workgroup size",
    pct);
  *hint_out = dup_cstr(buf);
  return PROF_BOTTLENECK_COMPUTE_BOUND;
}

int gpu_prof_build_roofline(gpu_core_profile *r) {
  memset(r->roof_counts, 0, sizeof(r->roof_counts));

  for (uint32_t i = 0; i < r->nd; i++) {
    ProfDispatch *d = &r->d[i];
    int bw_ok = 0, ratio_ok = 0;
    double bw = gpu_prof_dispatch_bw(d, &bw_ok);
    double ratio = gpu_prof_ratio_to_peak(bw, bw_ok, r, &ratio_ok);
    uint64_t ns = (d->batch != NOT_RUN && d->end > d->start) ? (d->end - d->start) : 0;
    int in_fusion = gpu_prof_fusion_group_of(r, i) != NOT_RUN;
    d->bottleneck = classify_bottleneck(d->bytes, ns, ratio, ratio_ok, in_fusion, &d->hint);
    if (d->bottleneck != PROF_BOTTLENECK_NONE && !d->hint) return 0;
    if (d->bottleneck < 4) r->roof_counts[d->bottleneck]++;
  }

  if (r->nl == 0 || r->nd == 0) return 1;

  uint32_t *idx_map = malloc(r->nl * sizeof(uint32_t));
  int *in_fuse = calloc(r->nl, sizeof(int));
  if (!idx_map || !in_fuse) {
    free(idx_map);
    free(in_fuse);
    return 0;
  }
  for (uint32_t i = 0; i < r->nl; i++) idx_map[i] = NOT_RUN;

  uint32_t cap = 0;
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    uint32_t l = d->label < r->nl ? d->label : 0;
    if (idx_map[l] == NOT_RUN) {
      if (!ROOM(r->rops, r->nrops, cap)) {
        free(idx_map);
        free(in_fuse);
        return 0;
      }
      idx_map[l] = r->nrops;
      ProfRooflineOp *op = &r->rops[r->nrops++];
      memset(op, 0, sizeof(*op));
      op->label = l;
    }
    ProfRooflineOp *op = &r->rops[idx_map[l]];
    op->count++;
    op->bytes = add_sat_u64(op->bytes, d->bytes);
    if (d->batch != NOT_RUN && d->end > d->start) {
      op->time_ns = add_sat_u64(op->time_ns, d->end - d->start);
    }
    if (gpu_prof_fusion_group_of(r, i) != NOT_RUN) in_fuse[l] = 1;
  }

  for (uint32_t k = 0; k < r->nrops; k++) {
    ProfRooflineOp *op = &r->rops[k];
    if (op->bytes > 0 && op->time_ns > 0) {
      double bw = (double)op->bytes / (double)op->time_ns;
      if (gpu_prof_isfinite(bw) && bw >= 0.0) {
        op->bw_gb_s = bw;
        op->bw_ok = 1;
        op->ratio = gpu_prof_ratio_to_peak(bw, 1, r, &op->ratio_ok);
      }
    }
    uint64_t avg_bytes = op->count ? op->bytes / op->count : op->bytes;
    uint64_t avg_ns = op->count ? op->time_ns / op->count : op->time_ns;
    op->bottleneck = classify_bottleneck(avg_bytes, avg_ns, op->ratio, op->ratio_ok,
                                         in_fuse[op->label], &op->hint);
    if (op->bottleneck != PROF_BOTTLENECK_NONE && !op->hint) {
      free(idx_map);
      free(in_fuse);
      return 0;
    }
  }

  free(idx_map);
  free(in_fuse);
  return 1;
}

/* ---- Memory & GC diagnostics aggregation ---- */

static int cmp_alloc_site_desc(const void *a, const void *b) {
  const ProfAllocSite *x = (const ProfAllocSite *)a;
  const ProfAllocSite *y = (const ProfAllocSite *)b;
  if (x->total_bytes != y->total_bytes) return (x->total_bytes < y->total_bytes) ? 1 : -1;
  if (x->count != y->count) return (x->count < y->count) ? 1 : -1;
  return (x->source > y->source) - (x->source < y->source);
}

static int add_warning(gpu_core_profile *r, uint32_t *cap, const char *fmt, ...) GPU_CORE_PRINTF(3, 4);
static int add_warning(gpu_core_profile *r, uint32_t *cap, const char *fmt, ...) {
  if (!ROOM(r->warnings, r->nwarnings, *cap)) return 0;
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  int n = vsnprintf(NULL, 0, fmt, ap);
  va_end(ap);
  if (n < 0) {
    va_end(ap2);
    return 0;
  }
  char *msg = malloc((size_t)n + 1);
  if (!msg) {
    va_end(ap2);
    return 0;
  }
  vsnprintf(msg, (size_t)n + 1, fmt, ap2);
  va_end(ap2);
  r->warnings[r->nwarnings++] = msg;
  return 1;
}

int gpu_prof_build_memory_diagnostics(gpu_core_profile *r) {
  uint64_t peak_live = r->mem_start_live;
  uint64_t peak_total = add_sat_u64(r->mem_start_live, r->mem_start_pool);
  if (r->mem_end_live > peak_live) peak_live = r->mem_end_live;
  uint64_t end_total = add_sat_u64(r->mem_end_live, r->mem_end_pool);
  if (end_total > peak_total) peak_total = end_total;

  uint32_t sites_cap = 0;
  for (uint32_t i = 0; i < r->nm; i++) {
    const ProfMemEvent *e = &r->m[i];
    if (e->live_bytes > peak_live) peak_live = e->live_bytes;
    uint64_t tot = add_sat_u64(e->live_bytes, e->pool_bytes);
    if (tot > peak_total) peak_total = tot;

    if (e->kind == PROF_MEM_ALLOC_HIT || e->kind == PROF_MEM_ALLOC_MISS) {
      r->mem_allocs++;
      r->mem_alloc_bytes = add_sat_u64(r->mem_alloc_bytes, e->allocated);
      if (e->kind == PROF_MEM_ALLOC_HIT) r->mem_pool_hits++;
      else r->mem_pool_misses++;

      ProfAllocSite *found = NULL;
      for (uint32_t s = 0; s < r->nsites; s++) {
        if (r->sites[s].source == e->source) { found = &r->sites[s]; break; }
      }
      if (!found) {
        if (!ROOM(r->sites, r->nsites, sites_cap)) return 0;
        found = &r->sites[r->nsites++];
        memset(found, 0, sizeof(*found));
        found->source = e->source;
      }
      found->count++;
      if (e->kind == PROF_MEM_ALLOC_HIT) found->pool_hits++;
      else found->pool_misses++;
      found->total_bytes = add_sat_u64(found->total_bytes, e->allocated);
      if (e->allocated > found->max_bytes) found->max_bytes = e->allocated;
    } else {
      r->mem_frees++;
    }
  }
  r->mem_peak_live = peak_live;
  r->mem_peak_total = peak_total;

  if (r->nsites > 1) {
    qsort(r->sites, r->nsites, sizeof(ProfAllocSite), cmp_alloc_site_desc);
  }

  uint32_t oom_retries = 0;
  for (uint32_t i = 0; i < r->ng; i++) {
    uint64_t dur = r->g[i].end > r->g[i].start ? r->g[i].end - r->g[i].start : 0;
    r->gc_total_ns = add_sat_u64(r->gc_total_ns, dur);
    if (dur > r->gc_max_ns) r->gc_max_ns = dur;
    if (r->g[i].retry) oom_retries++;
  }

  uint32_t wcap = 0;
  const uint64_t block_ns = r->end > r->start ? r->end - r->start : 0;

  if (r->ng > 0 &&
      (r->gc_max_ns >= 1000000ULL || oom_retries > 0 ||
       (block_ns > 0 && r->gc_total_ns * 10 >= block_ns))) {
    double pct = block_ns > 0 ? (100.0 * (double)r->gc_total_ns / (double)block_ns) : 0.0;
    if (!add_warning(r, &wcap,
          "GC pause spike: %u runtime GC(s) (%u OOM retry) took %.3f us total (max %.3f us, %.1f%% of block); consider raising GPU.gc_threshold or reusing buffers",
          (unsigned)r->ng, (unsigned)oom_retries,
          (double)r->gc_total_ns / 1000.0, (double)r->gc_max_ns / 1000.0, pct)) {
      return 0;
    }
  }

  uint32_t pool_ops = r->mem_pool_hits + r->mem_pool_misses;
  if (pool_ops >= 4 && (double)r->mem_pool_hits / (double)pool_ops < 0.50) {
    double rate = 100.0 * (double)r->mem_pool_hits / (double)pool_ops;
    if (!add_warning(r, &wcap,
          "Low buffer pool hit rate: %.1f%% (%u hits / %u misses); check GPU.pool_limit or varying buffer sizes",
          rate, (unsigned)r->mem_pool_hits, (unsigned)r->mem_pool_misses)) {
      return 0;
    }
  }

  uint32_t mem_waits = 0;
  for (uint32_t i = 0; i < r->nb; i++) {
    if (r->b[i].reason == GPU_FLUSH_MEMORY) mem_waits++;
  }
  if (mem_waits > 0) {
    if (!add_warning(r, &wcap,
          "Memory pressure forced %u early batch wait(s) (:memory); pending dispatches referenced freed temporaries",
          (unsigned)mem_waits)) {
      return 0;
    }
  }

  if (r->mem_end_live > r->mem_start_live &&
      (r->mem_end_live - r->mem_start_live) >= ((uint64_t)16 << 20)) {
    double mib = (double)(r->mem_end_live - r->mem_start_live) / (1024.0 * 1024.0);
    const char *top = (r->nsites > 0 && r->sites[0].source < r->nsrc)
                        ? r->src[r->sites[0].source] : "unknown site";
    if (!add_warning(r, &wcap,
          "Live GPU memory grew by %.2f MiB during the block; top allocation site: %s",
          mib, top)) {
      return 0;
    }
  }

  return 1;
}

const char *gpu_prof_static_counter_unit(const char *s) {
  static const char *const names[] = {
    "generic", "percentage", "nanoseconds", "bytes", "bytes_per_second",
    "kelvin", "watts", "volts", "amps", "hertz", "cycles", "unknown"
  };
  if (s) {
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
      if (strcmp(s, names[i]) == 0) return names[i];
    }
  }
  return "unknown";
}

const char *gpu_prof_static_counter_scope(const char *s) {
  static const char *const names[] = { "command_buffer", "render_pass", "command", "unknown" };
  if (s) {
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
      if (strcmp(s, names[i]) == 0) return names[i];
    }
  }
  return "unknown";
}

const char *gpu_prof_static_counter_storage(const char *s) {
  static const char *const names[] = {
    "int32", "int64", "uint32", "uint64", "float32", "float64", "unknown"
  };
  if (s) {
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
      if (strcmp(s, names[i]) == 0) return names[i];
    }
  }
  return "unknown";
}

/* ---- Profile creation and lifetime ---- */

void gpu_core_profile_release(gpu_core_profile *r) {
  if (!r) return;
  for (uint32_t i = 0; i < r->nd; i++) free(r->d[i].hint);
  for (uint32_t i = 0; i < r->nrops; i++) free(r->rops[i].hint);
  for (uint32_t i = 0; i < r->nwarnings; i++) free(r->warnings[i]);
  for (uint32_t i = 0; i < r->nl; i++) free(r->l[i]);
  for (uint32_t i = 0; i < r->nsrc; i++) free(r->src[i]);
  free(r->l);
  free(r->src);
  free(r->d);
  free(r->b);
  free(r->t);
  free(r->m);
  free(r->g);
  free(r->sites);
  free(r->rops);
  free(r->warnings);
  free(r->f);
  free(r->counters_reason);
  counters_free_list(r->counters, r->ncounters);
  free(r->table_cache);
  free(r->trace_cache);
  free(r->html_cache);
  free(r->json_cache);
  free(r->inspect_cache);
  free(r);
}

static void *copy_of(const void *src, size_t n, size_t elem) {
  void *p = malloc(n ? n * elem : 1);
  if (p && n) memcpy(p, src, n * elem);
  return p;
}

static gpu_core_profile *profile_extract(const ProfMark *m, uint64_t end) {
  ensure_counters_queried();
  gpu_core_profile *r = calloc(1, sizeof(*r));
  if (!r) return NULL;
  r->nd = P.nd - m->d0;
  r->nb = P.nb - m->b0;
  r->nt = P.nt - m->t0;
  r->nm = P.nm - m->m0;
  r->ng = P.ng - m->g0;
  r->d = copy_of(P.d + m->d0, r->nd, sizeof(ProfDispatch));
  r->b = copy_of(P.b + m->b0, r->nb, sizeof(ProfBatch));
  r->t = copy_of(P.t + m->t0, r->nt, sizeof(ProfTransfer));
  r->m = copy_of(P.m + m->m0, r->nm, sizeof(ProfMemEvent));
  r->g = copy_of(P.g + m->g0, r->ng, sizeof(ProfGcEvent));
  r->l = calloc(P.nl ? P.nl : 1, sizeof(char *));
  r->src = calloc(P.nsrc ? P.nsrc : 1, sizeof(char *));
  if (!r->d || !r->b || !r->t || !r->m || !r->g || !r->l || !r->src) {
    gpu_core_profile_release(r);
    return NULL;
  }
  for (uint32_t i = 0; i < r->nd; i++) r->d[i].hint = NULL;
  for (uint32_t i = 0; i < P.nl; i++) {
    r->l[i] = dup_cstr(P.l[i]);
    if (!r->l[i]) {
      r->nl = i;
      gpu_core_profile_release(r);
      return NULL;
    }
  }
  r->nl = P.nl;
  for (uint32_t i = 0; i < P.nsrc; i++) {
    r->src[i] = dup_cstr(P.src[i]);
    if (!r->src[i]) {
      r->nsrc = i;
      gpu_core_profile_release(r);
      return NULL;
    }
  }
  r->nsrc = P.nsrc;
  for (uint32_t i = 0; i < r->nd; i++) {
    if (r->d[i].batch != NOT_RUN) r->d[i].batch -= m->b0;
  }
  r->start = m->start;
  r->end = end > m->start ? end : m->start;
  r->mem_start_live = m->start_live;
  r->mem_start_pool = m->start_pool;
  r->mem_end_live = (uint64_t)g_ctx.mem_bytes;
  r->mem_end_pool = (uint64_t)g_ctx.pool.bytes;
  r->timestamps = P.timestamps;
  r->asked = P.asked;
  r->period = g_ctx.timestamp_period;
  r->valid_bits = g_ctx.timestamp_valid_bits;
  r->lost = P.lost;
  r->bw_valid = P.bw_valid;
  r->bw_gb_s = P.bw_gb_s;
  r->bw_gpu = P.bw_gpu;
  r->counters_supported = P.counters_supported;
  r->counters_reason = P.counters_reason ? dup_cstr(P.counters_reason) : NULL;
  if (P.counters_reason && !r->counters_reason) {
    gpu_core_profile_release(r);
    return NULL;
  }
  if (P.ncounters > 0) {
    r->counters = counters_copy(P.counters, P.ncounters);
    if (!r->counters) {
      gpu_core_profile_release(r);
      return NULL;
    }
    r->ncounters = P.ncounters;
  }
  snprintf(r->device, sizeof(r->device), "%s", gpu_core_device_name());
  if (!build_fusion_runs(r) || !gpu_prof_build_roofline(r) || !gpu_prof_build_memory_diagnostics(r)) {
    gpu_core_profile_release(r);
    return NULL;
  }
  return r;
}

static long ensure_query_pool(void) {
  if (P.pool != VK_NULL_HANDLE) return 0;
  VkQueryPoolCreateInfo qi = {
    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
    .queryType = VK_QUERY_TYPE_TIMESTAMP,
    .queryCount = GPU_PROFILE_QUERIES
  };
  VkResult r = vkCreateQueryPool(g_ctx.device, &qi, NULL, &P.pool);
  if (r != VK_SUCCESS) {
    P.pool = VK_NULL_HANDLE;
    return gpu_fail_vk(r, "vkCreateQueryPool", "GPU.profile");
  }
  return 0;
}

long gpu_core_profiling(void) {
  return gpu_profiling ? 1 : 0;
}

long gpu_core_profile_depth(void) {
  return (long)P.depth;
}

long gpu_core_profile_open(long timestamps_given, long timestamps_want) {
  if (gpu_core_start() != 0) return -1;
  const int given = timestamps_given != 0;
  const int want = given ? (timestamps_want != 0) : 1;
  if (!ROOM(P.marks, P.depth, P.marks_cap)) {
    return gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.profile: out of host memory");
  }
  if (P.depth == 0) {
    const int ts = want && g_ctx.features[GPU_CORE_FEATURE_TIMESTAMP_QUERY];
    if (ts && ensure_query_pool() != 0) return -1;
    if (gpu_flush(GPU_FLUSH_PROFILE) != 0) return -1;
    log_clear();
    P.asked = want;
    P.timestamps = ts;
    gpu_profiling = 1;
  } else {
    if (given && want != P.asked) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
        "GPU.profile(timestamps: %s) inside a GPU.profile(timestamps: %s) block: a profile "
        "inside another uses the outer one's kind of time",
        want ? "true" : "false", P.asked ? "true" : "false");
    }
    if (gpu_flush(GPU_FLUSH_PROFILE) != 0) return -1;
  }
  ProfMark *m = &P.marks[P.depth++];
  m->d0 = P.nd;
  m->b0 = P.nb;
  m->t0 = P.nt;
  m->m0 = P.nm;
  m->g0 = P.ng;
  m->start = gpu_profile_now();
  m->start_live = (uint64_t)g_ctx.mem_bytes;
  m->start_pool = (uint64_t)g_ctx.pool.bytes;
  return 0;
}

long gpu_core_profile_finish_block(void) {
  if (g_ctx.batch_recording && gpu_flush(GPU_FLUSH_PROFILE) != 0) return -1;
  return 0;
}

gpu_core_profile *gpu_core_profile_close(long keep) {
  if (P.depth == 0) return NULL;
  uint64_t end = gpu_profile_now();
  ProfMark m = P.marks[P.depth - 1];
  gpu_core_profile *r = keep ? profile_extract(&m, end) : NULL;
  if (keep && !r) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.profile: out of host memory for the profile");
  }
  P.depth--;
  if (P.depth == 0) {
    gpu_profiling = 0;
    log_clear();
  }
  return r;
}

/* ---- Bandwidth probe ---- */

static int cmp_u64(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a;
  uint64_t y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

static double median_u64(const uint64_t *vals, uint32_t count) {
  if (count == 0) return 0.0;
  uint64_t *copy = malloc((size_t)count * sizeof(uint64_t));
  if (!copy) return (double)vals[0];
  memcpy(copy, vals, (size_t)count * sizeof(uint64_t));
  qsort(copy, count, sizeof(uint64_t), cmp_u64);
  double med = (count % 2 == 1)
                 ? (double)copy[count / 2]
                 : ((double)copy[count / 2 - 1] + (double)copy[count / 2]) * 0.5;
  free(copy);
  return med;
}

static uint32_t pick_copy_mem_type(uint32_t type_bits) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(g_ctx.physical_device, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if ((type_bits & (1u << i)) &&
        (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
      return i;
    }
  }
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if (type_bits & (1u << i)) return i;
  }
  return UINT32_MAX;
}

long gpu_core_measure_bandwidth(int64_t bytes_arg, long iterations_arg, long want_timestamps) {
  if (gpu_profiling) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "GPU.measure_bandwidth cannot run inside a GPU.profile block");
  }
  if (bytes_arg <= 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU.measure_bandwidth: bytes must be positive");
  }
  if (iterations_arg < 1 || (uint64_t)iterations_arg > UINT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU.measure_bandwidth: iterations must be at least 1");
  }
  const uint64_t bytes = (uint64_t)bytes_arg;
  const uint32_t iterations = (uint32_t)iterations_arg;
  const int want_ts = want_timestamps != 0;

  if (gpu_core_start() != 0) return -1;
  if (gpu_flush(GPU_FLUSH_PROFILE) != 0) return -1;

  BandwidthResult res;
  memset(&res, 0, sizeof(res));

  VkBuffer src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
  VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkQueryPool qpool = VK_NULL_HANDLE;
  uint64_t *cpu_samples = NULL, *gpu_samples = NULL;
  uint32_t gpu_ok = 0;
  int failed = 0;

  VkBufferCreateInfo bi = {
    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    .size = (VkDeviceSize)bytes,
    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    .sharingMode = VK_SHARING_MODE_EXCLUSIVE
  };
  VkResult r = vkCreateBuffer(g_ctx.device, &bi, NULL, &src);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkCreateBuffer", "GPU.measure_bandwidth"); failed = 1; goto done; }
  r = vkCreateBuffer(g_ctx.device, &bi, NULL, &dst);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkCreateBuffer", "GPU.measure_bandwidth"); failed = 1; goto done; }

  VkMemoryRequirements sreq, dreq;
  vkGetBufferMemoryRequirements(g_ctx.device, src, &sreq);
  vkGetBufferMemoryRequirements(g_ctx.device, dst, &dreq);
  uint32_t smem_idx = pick_copy_mem_type(sreq.memoryTypeBits);
  uint32_t dmem_idx = pick_copy_mem_type(dreq.memoryTypeBits);
  if (smem_idx == UINT32_MAX || dmem_idx == UINT32_MAX) {
    gpu_core_fail(GPU_CORE_UNSUPPORTED,
      "GPU.measure_bandwidth: no memory type available for transfer buffers");
    failed = 1;
    goto done;
  }
  VkMemoryAllocateInfo sai = {
    .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    .allocationSize = sreq.size,
    .memoryTypeIndex = smem_idx
  };
  VkMemoryAllocateInfo dai = {
    .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    .allocationSize = dreq.size,
    .memoryTypeIndex = dmem_idx
  };
  r = vkAllocateMemory(g_ctx.device, &sai, NULL, &src_mem);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkAllocateMemory", "GPU.measure_bandwidth"); failed = 1; goto done; }
  r = vkAllocateMemory(g_ctx.device, &dai, NULL, &dst_mem);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkAllocateMemory", "GPU.measure_bandwidth"); failed = 1; goto done; }
  r = vkBindBufferMemory(g_ctx.device, src, src_mem, 0);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkBindBufferMemory", "GPU.measure_bandwidth"); failed = 1; goto done; }
  r = vkBindBufferMemory(g_ctx.device, dst, dst_mem, 0);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkBindBufferMemory", "GPU.measure_bandwidth"); failed = 1; goto done; }

  VkCommandBufferAllocateInfo cbai = {
    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    .commandPool = g_ctx.cmd_pool,
    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    .commandBufferCount = 1
  };
  r = vkAllocateCommandBuffers(g_ctx.device, &cbai, &cmd);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkAllocateCommandBuffers", "GPU.measure_bandwidth"); failed = 1; goto done; }
  VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  r = vkCreateFence(g_ctx.device, &fi, NULL, &fence);
  if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkCreateFence", "GPU.measure_bandwidth"); failed = 1; goto done; }

  int use_ts = want_ts && g_ctx.features[GPU_CORE_FEATURE_TIMESTAMP_QUERY];
  if (use_ts) {
    VkQueryPoolCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 2
    };
    r = vkCreateQueryPool(g_ctx.device, &qi, NULL, &qpool);
    if (r != VK_SUCCESS) {
      qpool = VK_NULL_HANDLE;
      use_ts = 0;
    }
  }

  cpu_samples = calloc(iterations, sizeof(uint64_t));
  gpu_samples = calloc(iterations, sizeof(uint64_t));
  if (!cpu_samples || !gpu_samples) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.measure_bandwidth: out of host memory");
    failed = 1;
    goto done;
  }

  const VkBufferCopy region = { .srcOffset = 0, .dstOffset = 0, .size = (VkDeviceSize)bytes };
  const VkCommandBufferBeginInfo begin = {
    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
  };
  const uint32_t bits = g_ctx.timestamp_valid_bits;
  const uint64_t mask = bits >= 64 ? UINT64_MAX : (((uint64_t)1 << bits) - 1);

  for (uint32_t step = 0; step < iterations + 1; step++) {
    const int timed = step > 0;
    const int write_ts = timed && use_ts;
    r = vkBeginCommandBuffer(cmd, &begin);
    if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkBeginCommandBuffer", "GPU.measure_bandwidth"); failed = 1; goto done; }
    if (write_ts) {
      vkCmdResetQueryPool(cmd, qpool, 0, 2);
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    }
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    if (write_ts) {
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    }
    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkEndCommandBuffer", "GPU.measure_bandwidth"); failed = 1; goto done; }

    VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd
    };
    uint64_t t0 = gpu_profile_now();
    r = vkQueueSubmit(g_ctx.queue, 1, &si, fence);
    if (r != VK_SUCCESS) { gpu_fail_vk(r, "vkQueueSubmit", "GPU.measure_bandwidth"); failed = 1; goto done; }
    r = vkWaitForFences(g_ctx.device, 1, &fence, VK_TRUE, UINT64_MAX);
    uint64_t t1 = gpu_profile_now();
    if (r != VK_SUCCESS) {
      vkQueueWaitIdle(g_ctx.queue);
      gpu_fail_vk(r, "vkWaitForFences", "GPU.measure_bandwidth");
      failed = 1;
      goto done;
    }
    vkResetFences(g_ctx.device, 1, &fence);
    if (!timed) continue;

    uint32_t idx = step - 1;
    uint64_t window = t1 > t0 ? t1 - t0 : 0;
    cpu_samples[idx] = window;
    if (write_ts) {
      uint64_t ts[2] = { 0, 0 };
      VkResult qr = vkGetQueryPoolResults(g_ctx.device, qpool, 0, 2, sizeof(ts), ts,
                                          sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
      uint64_t max_span = window < (UINT64_MAX - 1000000) / 2
                            ? 2 * window + 1000000
                            : UINT64_MAX;
      uint64_t span = 0;
      if (qr == VK_SUCCESS &&
          ticks_ns((ts[1] - ts[0]) & mask, g_ctx.timestamp_period, &span) &&
          span > 0 && span <= max_span) {
        gpu_samples[gpu_ok++] = span;
      }
    }
  }

  res.bytes = bytes;
  res.transferred = bytes <= UINT64_MAX / 2 ? bytes * 2 : UINT64_MAX;
  res.iterations = iterations;
  res.used_gpu = use_ts && gpu_ok == iterations;
  res.median_ns = res.used_gpu
                    ? median_u64(gpu_samples, gpu_ok)
                    : median_u64(cpu_samples, iterations);
  if (res.median_ns > 0.0) {
    double bw = (double)res.transferred / res.median_ns;
    if (gpu_prof_isfinite(bw) && bw > 0.0) {
      res.bw_gb_s = bw;
      res.bw_ok = 1;
      P.bw_valid = 1;
      P.bw_gb_s = bw;
      P.bw_gpu = res.used_gpu;
      P.bw_bytes = bytes;
    }
  }
  res.ok = 1;
  P.bw_last = res;

done:
  free(cpu_samples);
  free(gpu_samples);
  if (qpool != VK_NULL_HANDLE) vkDestroyQueryPool(g_ctx.device, qpool, NULL);
  if (fence != VK_NULL_HANDLE) vkDestroyFence(g_ctx.device, fence, NULL);
  if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(g_ctx.device, g_ctx.cmd_pool, 1, &cmd);
  if (dst != VK_NULL_HANDLE) vkDestroyBuffer(g_ctx.device, dst, NULL);
  if (src != VK_NULL_HANDLE) vkDestroyBuffer(g_ctx.device, src, NULL);
  if (dst_mem != VK_NULL_HANDLE) vkFreeMemory(g_ctx.device, dst_mem, NULL);
  if (src_mem != VK_NULL_HANDLE) vkFreeMemory(g_ctx.device, src_mem, NULL);
  return failed ? -1 : 0;
}

int64_t gpu_core_bw_last_bytes(void)       { return clamp_i64(P.bw_last.bytes); }
int64_t gpu_core_bw_last_transferred(void) { return clamp_i64(P.bw_last.transferred); }
long    gpu_core_bw_last_iterations(void)  { return (long)P.bw_last.iterations; }
double  gpu_core_bw_last_time_us(void)     { return P.bw_last.median_ns / 1000.0; }
long    gpu_core_bw_last_valid(void)       { return P.bw_last.bw_ok ? 1 : 0; }
double  gpu_core_bw_last_gb_s(void)        { return P.bw_last.bw_gb_s; }
long    gpu_core_bw_last_clock_gpu(void)   { return P.bw_last.used_gpu ? 1 : 0; }

long    gpu_core_measured_bandwidth_valid(void) { return P.bw_valid ? 1 : 0; }
double  gpu_core_measured_bandwidth(void)       { return P.bw_valid ? P.bw_gb_s : 0.0; }

/* ---- Hardware counters getters ---- */

long gpu_core_counters_query(void) {
  if (gpu_core_start() != 0) return -1;
  ensure_counters_queried();
  return 0;
}
long        gpu_core_counters_supported(void) { return P.counters_supported ? 1 : 0; }
const char *gpu_core_counters_reason(void)    { return P.counters_reason; }
long        gpu_core_counters_count(void)     { return (long)P.ncounters; }

static const ProfCounterInfo *counter_at(const ProfCounterInfo *list, uint32_t n, long i) {
  if (!list || i < 0 || (uint64_t)i >= n) return NULL;
  return &list[i];
}

long gpu_core_counters_index(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return c ? (long)c->index : 0;
}
const char *gpu_core_counters_name(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return (c && c->name) ? c->name : "";
}
const char *gpu_core_counters_category(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return (c && c->category) ? c->category : "";
}
const char *gpu_core_counters_description(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return (c && c->description) ? c->description : "";
}
const char *gpu_core_counters_unit(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return (c && c->unit) ? c->unit : "unknown";
}
const char *gpu_core_counters_scope(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return (c && c->scope) ? c->scope : "unknown";
}
const char *gpu_core_counters_storage(long i) {
  const ProfCounterInfo *c = counter_at(P.counters, P.ncounters, i);
  return (c && c->storage) ? c->storage : "unknown";
}

/* ---- GPU.benchmark ---- */

long gpu_core_bench_begin(long n_arg, long warmup_arg, long want_timestamps) {
  if (gpu_profiling || P.depth > 0 || P.bench_active) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "GPU.benchmark cannot run inside a GPU.profile block");
  }
  if (n_arg < 1 || (uint64_t)n_arg > UINT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU.benchmark: n must be at least 1");
  }
  if (warmup_arg < 0 || (uint64_t)warmup_arg > UINT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU.benchmark: warmup must not be negative");
  }
  if (gpu_core_start() != 0) return -1;
  const int want_ts = want_timestamps != 0;
  const int use_ts = want_ts && g_ctx.features[GPU_CORE_FEATURE_TIMESTAMP_QUERY];
  if (use_ts && ensure_query_pool() != 0) return -1;
  if (gpu_flush(GPU_FLUSH_PROFILE) != 0) return -1;

  uint32_t n = (uint32_t)n_arg;
  uint64_t *cpu_ns = calloc(n, sizeof(uint64_t));
  uint64_t *gpu_ns = calloc(n, sizeof(uint64_t));
  if (!cpu_ns || !gpu_ns) {
    free(cpu_ns);
    free(gpu_ns);
    return gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.benchmark: out of host memory");
  }

  P.bench_active = 1;
  P.bench_n = n;
  P.bench_warmup = (uint32_t)warmup_arg;
  P.bench_want_ts = want_ts;
  P.bench_use_ts = use_ts;
  P.bench_cpu_ns = cpu_ns;
  P.bench_gpu_ns = gpu_ns;
  P.bench_gpu_count = 0;
  return 0;
}

long gpu_core_bench_warmup_done(void) {
  if (g_ctx.batch_recording && gpu_flush(GPU_FLUSH_PROFILE) != 0) return -1;
  return 0;
}

void gpu_core_bench_iter_begin(void) {
  log_clear();
  P.asked = P.bench_want_ts;
  P.timestamps = P.bench_use_ts;
  gpu_profiling = 1;
  P.bench_t0 = gpu_profile_now();
}

long gpu_core_bench_iter_end(long iter_index) {
  long fl = 0;
  if (g_ctx.batch_recording) fl = gpu_flush(GPU_FLUSH_PROFILE);
  uint64_t t1 = gpu_profile_now();
  gpu_profiling = 0;
  if (fl != 0) {
    log_clear();
    return -1;
  }
  if (iter_index >= 0 && (uint32_t)iter_index < P.bench_n) {
    P.bench_cpu_ns[iter_index] = t1 > P.bench_t0 ? t1 - P.bench_t0 : 0;
    if (P.bench_use_ts && P.nb > 0) {
      int all_gpu = 1;
      uint64_t sum_gpu = 0;
      for (uint32_t b = 0; b < P.nb; b++) {
        if (!P.b[b].gpu || P.b[b].failed) { all_gpu = 0; break; }
        sum_gpu += P.b[b].gpu_ns;
      }
      if (all_gpu && P.bench_gpu_count < P.bench_n) {
        P.bench_gpu_ns[P.bench_gpu_count++] = sum_gpu;
      }
    }
  }
  log_clear();
  return 0;
}

void gpu_core_bench_abort(void) {
  gpu_profiling = 0;
  log_clear();
  bench_free_working();
}

static int compute_bench_stats(const uint64_t *samples, uint32_t count, BenchStats *out) {
  memset(out, 0, sizeof(*out));
  if (count == 0) return 1;
  out->times_us = malloc((size_t)count * sizeof(double));
  if (!out->times_us) return 0;

  uint64_t min_v = samples[0], max_v = samples[0];
  double sum = 0.0;
  for (uint32_t i = 0; i < count; i++) {
    if (samples[i] < min_v) min_v = samples[i];
    if (samples[i] > max_v) max_v = samples[i];
    sum += (double)samples[i];
    out->times_us[i] = (double)samples[i] / 1000.0;
  }
  double mean = sum / (double)count;
  double var = 0.0;
  if (count >= 2) {
    double acc = 0.0;
    for (uint32_t i = 0; i < count; i++) {
      double diff = (double)samples[i] - mean;
      acc += diff * diff;
    }
    var = acc / (double)(count - 1);
  }
  out->samples = count;
  out->mean_us = mean / 1000.0;
  out->stddev_us = prof_sqrt(var) / 1000.0;
  out->min_us = (double)min_v / 1000.0;
  out->median_us = median_u64(samples, count) / 1000.0;
  out->max_us = (double)max_v / 1000.0;
  return 1;
}

void gpu_core_bench_release(gpu_core_bench *b) {
  if (!b) return;
  free(b->cpu.times_us);
  free(b->gpu.times_us);
  free(b->text);
  free(b);
}

gpu_core_bench *gpu_core_bench_finish(void) {
  gpu_core_bench *b = calloc(1, sizeof(*b));
  if (!b) {
    bench_free_working();
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.benchmark: out of host memory");
    return NULL;
  }
  b->n = P.bench_n;
  b->warmup = P.bench_warmup;
  snprintf(b->device, sizeof(b->device), "%s", gpu_core_device_name());
  b->has_gpu = P.bench_gpu_count > 0;
  int ok = compute_bench_stats(P.bench_cpu_ns, P.bench_n, &b->cpu) &&
           (!b->has_gpu || compute_bench_stats(P.bench_gpu_ns, P.bench_gpu_count, &b->gpu));
  bench_free_working();
  if (!ok) {
    gpu_core_bench_release(b);
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.benchmark: out of host memory");
    return NULL;
  }
  return b;
}

long        gpu_core_bench_n(const gpu_core_bench *b)       { return b ? (long)b->n : 0; }
long        gpu_core_bench_warmup(const gpu_core_bench *b)  { return b ? (long)b->warmup : 0; }
const char *gpu_core_bench_device(const gpu_core_bench *b)  { return b ? b->device : ""; }
long        gpu_core_bench_has_gpu(const gpu_core_bench *b) { return (b && b->has_gpu) ? 1 : 0; }

static const BenchStats *bench_st(const gpu_core_bench *b, long is_gpu) {
  if (!b) return NULL;
  if (is_gpu) return b->has_gpu ? &b->gpu : NULL;
  return &b->cpu;
}

long gpu_core_bench_samples(const gpu_core_bench *b, long is_gpu) {
  const BenchStats *s = bench_st(b, is_gpu);
  return s ? (long)s->samples : 0;
}
double gpu_core_bench_mean_us(const gpu_core_bench *b, long is_gpu) {
  const BenchStats *s = bench_st(b, is_gpu);
  return s ? s->mean_us : 0.0;
}
double gpu_core_bench_stddev_us(const gpu_core_bench *b, long is_gpu) {
  const BenchStats *s = bench_st(b, is_gpu);
  return s ? s->stddev_us : 0.0;
}
double gpu_core_bench_min_us(const gpu_core_bench *b, long is_gpu) {
  const BenchStats *s = bench_st(b, is_gpu);
  return s ? s->min_us : 0.0;
}
double gpu_core_bench_median_us(const gpu_core_bench *b, long is_gpu) {
  const BenchStats *s = bench_st(b, is_gpu);
  return s ? s->median_us : 0.0;
}
double gpu_core_bench_max_us(const gpu_core_bench *b, long is_gpu) {
  const BenchStats *s = bench_st(b, is_gpu);
  return s ? s->max_us : 0.0;
}
double gpu_core_bench_time_us_at(const gpu_core_bench *b, long is_gpu, long index) {
  const BenchStats *s = bench_st(b, is_gpu);
  if (!s || index < 0 || (uint64_t)index >= s->samples) return 0.0;
  return s->times_us[index];
}

const char *gpu_core_bench_to_s(gpu_core_bench *b) {
  if (!b) return "";
  if (b->text) return b->text;
  ProfStrBuf sb;
  sb_init(&sb, 256);
  sb_catf(&sb, "GPU.benchmark on %s (n=%u, warmup=%u):\n",
          b->device[0] ? b->device : "unknown", (unsigned)b->n, (unsigned)b->warmup);
  sb_catf(&sb, "  %-3s: mean %10.3f us +/- %9.3f us (min %.3f, median %.3f, max %.3f)\n",
          "CPU", b->cpu.mean_us, b->cpu.stddev_us,
          b->cpu.min_us, b->cpu.median_us, b->cpu.max_us);
  if (b->has_gpu) {
    sb_catf(&sb, "  %-3s: mean %10.3f us +/- %9.3f us (min %.3f, median %.3f, max %.3f)\n",
            "GPU", b->gpu.mean_us, b->gpu.stddev_us,
            b->gpu.min_us, b->gpu.median_us, b->gpu.max_us);
  } else {
    sb_cat_cstr(&sb, "  GPU: unavailable (no GPU timestamps collected)\n");
  }
  b->text = sb_finish(&sb);
  if (!b->text) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU.benchmark: out of host memory");
    return NULL;
  }
  return b->text;
}

/* ---- Reading a GPU::Profile ---- */

const char *gpu_core_profile_device(const gpu_core_profile *p) { return p ? p->device : ""; }
long        gpu_core_profile_clock_gpu(const gpu_core_profile *p) { return (p && p->timestamps) ? 1 : 0; }
double      gpu_core_profile_time_us(const gpu_core_profile *p) {
  return p ? (double)(p->end - p->start) / 1000.0 : 0.0;
}
long   gpu_core_profile_has_bandwidth(const gpu_core_profile *p) { return (p && p->bw_valid) ? 1 : 0; }
double gpu_core_profile_measured_bandwidth(const gpu_core_profile *p) {
  return (p && p->bw_valid) ? p->bw_gb_s : 0.0;
}

long gpu_core_profile_dispatch_count(const gpu_core_profile *p) { return p ? (long)p->nd : 0; }
static const ProfDispatch *disp_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nd) return NULL;
  return &p->d[i];
}
const char *gpu_core_profile_dispatch_label(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  return d ? gpu_prof_label_of(p, d) : "unnamed";
}
const char *gpu_core_profile_dispatch_source(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  return d ? gpu_prof_source_of(p, d) : NULL;
}
long gpu_core_profile_dispatch_batch(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  if (!d || d->batch == NOT_RUN) return -1;
  return (long)d->batch;
}
double gpu_core_profile_dispatch_time_us(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  if (!d || d->batch == NOT_RUN) return 0.0;
  return (double)(d->end - d->start) / 1000.0;
}
long gpu_core_profile_dispatch_clock_gpu(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  return (d && d->gpu) ? 1 : 0;
}
long gpu_core_profile_dispatch_group(const gpu_core_profile *p, long i, long axis) {
  const ProfDispatch *d = disp_at(p, i);
  if (!d || axis < 0 || axis >= 3) return 0;
  return (long)d->groups[axis];
}
int64_t gpu_core_profile_dispatch_bytes(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  return d ? clamp_i64(d->bytes) : 0;
}
long gpu_core_profile_dispatch_has_bandwidth(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  int ok = 0;
  if (d) gpu_prof_dispatch_bw(d, &ok);
  return ok ? 1 : 0;
}
double gpu_core_profile_dispatch_bandwidth_gb_s(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  int ok = 0;
  return d ? gpu_prof_dispatch_bw(d, &ok) : 0.0;
}
long gpu_core_profile_dispatch_has_bandwidth_ratio(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  int bw_ok = 0, ratio_ok = 0;
  if (d) {
    double bw = gpu_prof_dispatch_bw(d, &bw_ok);
    gpu_prof_ratio_to_peak(bw, bw_ok, p, &ratio_ok);
  }
  return ratio_ok ? 1 : 0;
}
double gpu_core_profile_dispatch_bandwidth_ratio(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  int bw_ok = 0, ratio_ok = 0;
  if (!d) return 0.0;
  double bw = gpu_prof_dispatch_bw(d, &bw_ok);
  return gpu_prof_ratio_to_peak(bw, bw_ok, p, &ratio_ok);
}
const char *gpu_core_profile_dispatch_bottleneck(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  return d ? gpu_prof_bottleneck_name(d->bottleneck) : NULL;
}
const char *gpu_core_profile_dispatch_hint(const gpu_core_profile *p, long i) {
  const ProfDispatch *d = disp_at(p, i);
  return d ? d->hint : NULL;
}

/* Roofline getters */
long gpu_core_profile_roofline_available(const gpu_core_profile *p) {
  return (p && p->bw_valid && p->bw_gb_s > 0.0) ? 1 : 0;
}
long gpu_core_profile_roofline_bw_clock_gpu(const gpu_core_profile *p) {
  return (p && p->bw_gpu) ? 1 : 0;
}
long gpu_core_profile_roofline_count(const gpu_core_profile *p, long kind) {
  if (!p || kind < 0 || kind >= 4) return 0;
  return (long)p->roof_counts[kind];
}
long gpu_core_profile_roofline_op_count(const gpu_core_profile *p) {
  return p ? (long)p->nrops : 0;
}
static const ProfRooflineOp *rop_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nrops) return NULL;
  return &p->rops[i];
}
const char *gpu_core_profile_roofline_op_label(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return (op && op->label < p->nl) ? p->l[op->label] : "unnamed";
}
long gpu_core_profile_roofline_op_calls(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return op ? (long)op->count : 0;
}
double gpu_core_profile_roofline_op_time_us(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return op ? (double)op->time_ns / 1000.0 : 0.0;
}
int64_t gpu_core_profile_roofline_op_bytes(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return op ? clamp_i64(op->bytes) : 0;
}
long gpu_core_profile_roofline_op_has_bw(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return (op && op->bw_ok) ? 1 : 0;
}
double gpu_core_profile_roofline_op_bw_gb_s(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return (op && op->bw_ok) ? op->bw_gb_s : 0.0;
}
long gpu_core_profile_roofline_op_has_ratio(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return (op && op->ratio_ok) ? 1 : 0;
}
double gpu_core_profile_roofline_op_ratio(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return (op && op->ratio_ok) ? op->ratio : 0.0;
}
const char *gpu_core_profile_roofline_op_bottleneck(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return op ? gpu_prof_bottleneck_name(op->bottleneck) : NULL;
}
const char *gpu_core_profile_roofline_op_hint(const gpu_core_profile *p, long i) {
  const ProfRooflineOp *op = rop_at(p, i);
  return op ? op->hint : NULL;
}

/* Memory & GC getters */
int64_t gpu_core_profile_mem_start_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(add_sat_u64(p->mem_start_live, p->mem_start_pool)) : 0;
}
int64_t gpu_core_profile_mem_end_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(add_sat_u64(p->mem_end_live, p->mem_end_pool)) : 0;
}
int64_t gpu_core_profile_mem_start_live_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(p->mem_start_live) : 0;
}
int64_t gpu_core_profile_mem_end_live_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(p->mem_end_live) : 0;
}
int64_t gpu_core_profile_mem_peak_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(p->mem_peak_total) : 0;
}
int64_t gpu_core_profile_mem_peak_live_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(p->mem_peak_live) : 0;
}
long    gpu_core_profile_mem_allocs(const gpu_core_profile *p) { return p ? (long)p->mem_allocs : 0; }
long    gpu_core_profile_mem_frees(const gpu_core_profile *p)  { return p ? (long)p->mem_frees : 0; }
int64_t gpu_core_profile_mem_alloc_bytes(const gpu_core_profile *p) {
  return p ? clamp_i64(p->mem_alloc_bytes) : 0;
}
long gpu_core_profile_mem_pool_hits(const gpu_core_profile *p)   { return p ? (long)p->mem_pool_hits : 0; }
long gpu_core_profile_mem_pool_misses(const gpu_core_profile *p) { return p ? (long)p->mem_pool_misses : 0; }
long gpu_core_profile_mem_has_pool_hit_rate(const gpu_core_profile *p) {
  return (p && (p->mem_pool_hits + p->mem_pool_misses) > 0) ? 1 : 0;
}
double gpu_core_profile_mem_pool_hit_rate(const gpu_core_profile *p) {
  if (!p) return 0.0;
  uint32_t tot = p->mem_pool_hits + p->mem_pool_misses;
  return tot > 0 ? (double)p->mem_pool_hits / (double)tot : 0.0;
}

long   gpu_core_profile_gc_count(const gpu_core_profile *p)    { return p ? (long)p->ng : 0; }
double gpu_core_profile_gc_total_us(const gpu_core_profile *p) { return p ? (double)p->gc_total_ns / 1000.0 : 0.0; }
double gpu_core_profile_gc_max_us(const gpu_core_profile *p)   { return p ? (double)p->gc_max_ns / 1000.0 : 0.0; }

static const ProfGcEvent *gc_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->ng) return NULL;
  return &p->g[i];
}
const char *gpu_core_profile_gc_reason(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  return g ? (g->retry ? "oom_retry" : "threshold") : "threshold";
}
double gpu_core_profile_gc_start_us(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  return g ? (double)gpu_prof_since(p, g->start) / 1000.0 : 0.0;
}
double gpu_core_profile_gc_time_us(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  return g ? (double)(g->end - g->start) / 1000.0 : 0.0;
}
int64_t gpu_core_profile_gc_bytes_before(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  return g ? clamp_i64(g->bytes_before) : 0;
}
int64_t gpu_core_profile_gc_bytes_after(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  return g ? clamp_i64(g->bytes_after) : 0;
}
int64_t gpu_core_profile_gc_bytes_freed(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  if (!g || g->bytes_before <= g->bytes_after) return 0;
  return clamp_i64(g->bytes_before - g->bytes_after);
}
long gpu_core_profile_gc_buffers_freed(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  if (!g || g->buffers_before <= g->buffers_after) return 0;
  return (long)(g->buffers_before - g->buffers_after);
}
int64_t gpu_core_profile_gc_graveyard_bytes(const gpu_core_profile *p, long i) {
  const ProfGcEvent *g = gc_at(p, i);
  return g ? clamp_i64(g->graveyard_bytes) : 0;
}

long gpu_core_profile_alloc_site_count(const gpu_core_profile *p) { return p ? (long)p->nsites : 0; }
static const ProfAllocSite *site_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nsites) return NULL;
  return &p->sites[i];
}
const char *gpu_core_profile_alloc_site_source(const gpu_core_profile *p, long i) {
  const ProfAllocSite *s = site_at(p, i);
  if (!s || s->source >= p->nsrc) return NULL;
  return p->src[s->source];
}
long gpu_core_profile_alloc_site_allocs(const gpu_core_profile *p, long i) {
  const ProfAllocSite *s = site_at(p, i);
  return s ? (long)s->count : 0;
}
int64_t gpu_core_profile_alloc_site_total_bytes(const gpu_core_profile *p, long i) {
  const ProfAllocSite *s = site_at(p, i);
  return s ? clamp_i64(s->total_bytes) : 0;
}
int64_t gpu_core_profile_alloc_site_max_bytes(const gpu_core_profile *p, long i) {
  const ProfAllocSite *s = site_at(p, i);
  return s ? clamp_i64(s->max_bytes) : 0;
}
long gpu_core_profile_alloc_site_pool_hits(const gpu_core_profile *p, long i) {
  const ProfAllocSite *s = site_at(p, i);
  return s ? (long)s->pool_hits : 0;
}
long gpu_core_profile_alloc_site_pool_misses(const gpu_core_profile *p, long i) {
  const ProfAllocSite *s = site_at(p, i);
  return s ? (long)s->pool_misses : 0;
}

long gpu_core_profile_mem_event_count(const gpu_core_profile *p) { return p ? (long)p->nm : 0; }
static const ProfMemEvent *mev_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nm) return NULL;
  return &p->m[i];
}
double gpu_core_profile_mem_event_time_us(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  return e ? (double)gpu_prof_since(p, e->time_ns) / 1000.0 : 0.0;
}
const char *gpu_core_profile_mem_event_kind(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  return e ? gpu_prof_mem_kind_name(e->kind) : "unknown";
}
int64_t gpu_core_profile_mem_event_bytes(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  return e ? clamp_i64(e->allocated) : 0;
}
int64_t gpu_core_profile_mem_event_live_bytes(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  return e ? clamp_i64(e->live_bytes) : 0;
}
int64_t gpu_core_profile_mem_event_pool_bytes(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  return e ? clamp_i64(e->pool_bytes) : 0;
}
int64_t gpu_core_profile_mem_event_total_bytes(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  return e ? clamp_i64(add_sat_u64(e->live_bytes, e->pool_bytes)) : 0;
}
const char *gpu_core_profile_mem_event_source(const gpu_core_profile *p, long i) {
  const ProfMemEvent *e = mev_at(p, i);
  if (!e || e->source >= p->nsrc) return NULL;
  return p->src[e->source];
}

long gpu_core_profile_mem_warning_count(const gpu_core_profile *p) { return p ? (long)p->nwarnings : 0; }
const char *gpu_core_profile_mem_warning(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nwarnings) return NULL;
  return p->warnings[i];
}

/* Fusion suggestions */
long gpu_core_profile_fusion_count(const gpu_core_profile *p) { return p ? (long)p->nf : 0; }
static const FusionRun *fusion_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nf) return NULL;
  return &p->f[i];
}
long gpu_core_profile_fusion_start(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  return fr ? (long)fr->start : 0;
}
long gpu_core_profile_fusion_len(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  return fr ? (long)fr->count : 0;
}
long gpu_core_profile_fusion_batch(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  return fr ? (long)fr->batch : 0;
}
int64_t gpu_core_profile_fusion_elements(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  return fr ? clamp_i64(fr->elements) : 0;
}
int64_t gpu_core_profile_fusion_bytes(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  return fr ? clamp_i64(fr->bytes) : 0;
}
double gpu_core_profile_fusion_time_us(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  return fr ? (double)fr->time_ns / 1000.0 : 0.0;
}
const char *gpu_core_profile_fusion_source(const gpu_core_profile *p, long i) {
  const FusionRun *fr = fusion_at(p, i);
  if (!fr || fr->start >= p->nd) return NULL;
  return gpu_prof_source_of(p, &p->d[fr->start]);
}

/* Waits */
long gpu_core_profile_wait_count(const gpu_core_profile *p) { return p ? (long)p->nb : 0; }
static const ProfBatch *wait_at(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nb) return NULL;
  return &p->b[i];
}
const char *gpu_core_profile_wait_reason(const gpu_core_profile *p, long i) {
  const ProfBatch *b = wait_at(p, i);
  return b ? gpu_prof_reason_name(b->reason) : "unknown";
}
long gpu_core_profile_wait_dispatches(const gpu_core_profile *p, long i) {
  const ProfBatch *b = wait_at(p, i);
  return b ? (long)b->dispatches : 0;
}
double gpu_core_profile_wait_time_us(const gpu_core_profile *p, long i) {
  const ProfBatch *b = wait_at(p, i);
  return b ? (double)(b->end - b->start) / 1000.0 : 0.0;
}
long gpu_core_profile_wait_has_gpu_us(const gpu_core_profile *p, long i) {
  const ProfBatch *b = wait_at(p, i);
  return (b && b->gpu) ? 1 : 0;
}
double gpu_core_profile_wait_gpu_us(const gpu_core_profile *p, long i) {
  const ProfBatch *b = wait_at(p, i);
  return (b && b->gpu) ? (double)b->gpu_ns / 1000.0 : 0.0;
}

/* Transfers */
long gpu_core_profile_transfer_count(const gpu_core_profile *p) { return p ? (long)p->nt : 0; }
int64_t gpu_core_profile_transfer_bytes(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nt) return 0;
  return clamp_i64(p->t[i].bytes);
}
double gpu_core_profile_transfer_time_us(const gpu_core_profile *p, long i) {
  if (!p || i < 0 || (uint64_t)i >= p->nt) return 0.0;
  return (double)(p->t[i].end - p->t[i].start) / 1000.0;
}

/* Counters snapshot on profile */
long        gpu_core_profile_counters_supported(const gpu_core_profile *p) { return (p && p->counters_supported) ? 1 : 0; }
const char *gpu_core_profile_counters_reason(const gpu_core_profile *p)    { return p ? p->counters_reason : NULL; }
long        gpu_core_profile_counter_count(const gpu_core_profile *p)      { return p ? (long)p->ncounters : 0; }
long gpu_core_profile_counter_index(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return c ? (long)c->index : 0;
}
const char *gpu_core_profile_counter_name(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return (c && c->name) ? c->name : "";
}
const char *gpu_core_profile_counter_category(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return (c && c->category) ? c->category : "";
}
const char *gpu_core_profile_counter_description(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return (c && c->description) ? c->description : "";
}
const char *gpu_core_profile_counter_unit(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return (c && c->unit) ? c->unit : "unknown";
}
const char *gpu_core_profile_counter_scope(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return (c && c->scope) ? c->scope : "unknown";
}
const char *gpu_core_profile_counter_storage(const gpu_core_profile *p, long i) {
  const ProfCounterInfo *c = p ? counter_at(p->counters, p->ncounters, i) : NULL;
  return (c && c->storage) ? c->storage : "unknown";
}

/* ---- Text formatting ---- */

static const char *format_source_short(char *out, size_t out_size, const char *src, uint32_t extra) {
  if (!src) return "-";
  char suffix[24];
  suffix[0] = '\0';
  if (extra > 0) snprintf(suffix, sizeof(suffix), " (+%u)", (unsigned)extra);
  size_t slen = strlen(src), xlen = strlen(suffix);
  if (slen + xlen < out_size) {
    memcpy(out, src, slen);
    memcpy(out + slen, suffix, xlen + 1);
    return out;
  }
  if (out_size <= xlen + 5) return src;
  size_t keep = out_size - xlen - 4;
  memcpy(out, "...", 3);
  memcpy(out + 3, src + slen - keep, keep);
  memcpy(out + 3 + keep, suffix, xlen + 1);
  return out;
}

static const char *fmt_bytes_short(char *out, size_t size, uint64_t bytes) {
  if (bytes >= ((uint64_t)1 << 30)) {
    snprintf(out, size, "%.2f GiB", (double)bytes / (double)((uint64_t)1 << 30));
  } else if (bytes >= ((uint64_t)1 << 20)) {
    snprintf(out, size, "%.2f MiB", (double)bytes / (double)((uint64_t)1 << 20));
  } else if (bytes >= 1024ULL) {
    snprintf(out, size, "%.1f KiB", (double)bytes / 1024.0);
  } else {
    snprintf(out, size, "%llu B", (unsigned long long)bytes);
  }
  return out;
}

const char *gpu_core_profile_inspect(gpu_core_profile *r) {
  if (!r) return "#<GPU::Profile>";
  if (r->inspect_cache) return r->inspect_cache;
  ProfStrBuf sb;
  sb_init(&sb, 160);
  sb_catf(&sb, "#<GPU::Profile %u dispatches, %u waits, %u transfers, %u fusion suggestions, clock: %s>",
          (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, (unsigned)r->nf,
          r->timestamps ? "gpu" : "cpu");
  r->inspect_cache = sb_finish(&sb);
  if (!r->inspect_cache) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile#inspect: out of host memory");
    return NULL;
  }
  return r->inspect_cache;
}

const char *gpu_core_profile_table(gpu_core_profile *r) {
  if (!r) return "";
  if (r->table_cache) return r->table_cache;

  ProfStrBuf sb;
  sb_init(&sb, 2048);
  char t1[32], t2[32], t3[32], bws[32], pks[32], srcbuf[48], b1[32], b2[32];

  uint64_t bytes = 0, transfer_ns = 0;
  for (uint32_t i = 0; i < r->nt; i++) {
    bytes += r->t[i].bytes;
    transfer_ns += r->t[i].end - r->t[i].start;
  }
  sb_catf(&sb, "GPU.profile on %s: %s us, %u dispatch%s, %u wait%s, %u transfer%s\n",
          r->device, gpu_prof_us_fmt(t1, sizeof(t1), r->end - r->start),
          (unsigned)r->nd, r->nd == 1 ? "" : "es", (unsigned)r->nb, r->nb == 1 ? "" : "s",
          (unsigned)r->nt, r->nt == 1 ? "" : "s");
  sb_catf(&sb, "dispatch time: %s\n", gpu_prof_clock_words(r));
  if (r->bw_valid && r->bw_gb_s > 0.0) {
    sb_catf(&sb, "device bandwidth: %.3f GB/s (measured copy, %s clock)\n",
            r->bw_gb_s, r->bw_gpu ? "gpu" : "cpu");
  } else {
    sb_cat_cstr(&sb, "device bandwidth: not measured (call GPU.measure_bandwidth)\n");
  }

  size_t nalloc = r->nl ? r->nl : 1;
  uint32_t *count = calloc(nalloc, sizeof(uint32_t));
  uint64_t *ns = calloc(nalloc, sizeof(uint64_t));
  uint64_t *lbytes = calloc(nalloc, sizeof(uint64_t));
  uint32_t *order = calloc(nalloc, sizeof(uint32_t));
  uint32_t *first_src = malloc(nalloc * sizeof(uint32_t));
  uint32_t *extra_src = calloc(nalloc, sizeof(uint32_t));
  if (!count || !ns || !lbytes || !order || !first_src || !extra_src) {
    free(count); free(ns); free(lbytes); free(order); free(first_src); free(extra_src);
    free(sb_finish(&sb));
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile#table: out of host memory");
    return NULL;
  }
  for (size_t i = 0; i < nalloc; i++) first_src[i] = NOT_RUN;

  uint32_t nlabels = 0, not_run = 0, cpu_in_gpu = 0;
  uint64_t total = 0, total_bytes = 0;
  int width = 9;
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    if (r->nl == 0) continue;
    uint32_t l = d->label < r->nl ? d->label : 0;
    if (count[l] == 0) {
      order[nlabels++] = l;
      int len = (int)strlen(r->l[l]);
      if (len > width) width = len > LABEL_MAX ? LABEL_MAX : len;
    }
    count[l]++;
    lbytes[l] = add_sat_u64(lbytes[l], d->bytes);
    total_bytes = add_sat_u64(total_bytes, d->bytes);
    if (d->source < r->nsrc) {
      if (first_src[l] == NOT_RUN) {
        first_src[l] = d->source;
      } else if (first_src[l] != d->source) {
        int seen = 0;
        for (uint32_t j = 0; j < i; j++) {
          if (r->d[j].label == l && r->d[j].source == d->source) { seen = 1; break; }
        }
        if (!seen) extra_src[l]++;
      }
    }
    if (d->batch == NOT_RUN) { not_run++; continue; }
    if (r->timestamps && !d->gpu) cpu_in_gpu++;
    ns[l] += d->end - d->start;
    total += d->end - d->start;
  }
  sb_catf(&sb, "\n%-*s %6s %14s %14s %7s %12s %10s %7s  %s\n",
          width, "operation", "count", "time (us)", "mean (us)", "share",
          "bytes", "GB/s", "peak", "source");
  for (uint32_t k = 0; k < nlabels; k++) {
    uint32_t l = order[k];
    uint64_t per_mille = total ? (ns[l] * 1000 + total / 2) / total : 0;
    if (lbytes[l] > 0 && ns[l] > 0) {
      double bw = (double)lbytes[l] / (double)ns[l];
      snprintf(bws, sizeof(bws), "%.3f", bw);
      if (r->bw_valid && r->bw_gb_s > 0.0) {
        snprintf(pks, sizeof(pks), "%.1f%%", 100.0 * bw / r->bw_gb_s);
      } else {
        snprintf(pks, sizeof(pks), "-");
      }
    } else {
      snprintf(bws, sizeof(bws), "-");
      snprintf(pks, sizeof(pks), "-");
    }
    const char *src_str = first_src[l] < r->nsrc ? r->src[first_src[l]] : NULL;
    sb_catf(&sb, "%-*.*s %6u %14s %14s %5u.%u%% %12llu %10s %7s  %s\n",
            width, LABEL_MAX, r->l[l], (unsigned)count[l],
            gpu_prof_us_fmt(t1, sizeof(t1), ns[l]),
            gpu_prof_us_fmt(t2, sizeof(t2), count[l] ? ns[l] / count[l] : 0),
            (unsigned)(per_mille / 10), (unsigned)(per_mille % 10),
            (unsigned long long)lbytes[l], bws, pks,
            format_source_short(srcbuf, sizeof(srcbuf), src_str, extra_src[l]));
  }
  if (total_bytes > 0 && total > 0) {
    double tbw = (double)total_bytes / (double)total;
    snprintf(bws, sizeof(bws), "%.3f", tbw);
    if (r->bw_valid && r->bw_gb_s > 0.0) {
      snprintf(pks, sizeof(pks), "%.1f%%", 100.0 * tbw / r->bw_gb_s);
    } else {
      snprintf(pks, sizeof(pks), "-");
    }
  } else {
    snprintf(bws, sizeof(bws), "-");
    snprintf(pks, sizeof(pks), "-");
  }
  sb_catf(&sb, "%-*s %6u %14s %14s %7s %12llu %10s %7s\n",
          width, "total", (unsigned)r->nd, gpu_prof_us_fmt(t1, sizeof(t1), total), "", "",
          (unsigned long long)total_bytes, bws, pks);
  free(count); free(ns); free(lbytes); free(order); free(first_src); free(extra_src);

  uint32_t wcount[GPU_FLUSH_REASON_COUNT] = {0}, wdisp[GPU_FLUSH_REASON_COUNT] = {0};
  uint64_t wns[GPU_FLUSH_REASON_COUNT] = {0}, wgpu[GPU_FLUSH_REASON_COUNT] = {0};
  int wany_gpu[GPU_FLUSH_REASON_COUNT] = {0};
  GpuFlushReason worder[GPU_FLUSH_REASON_COUNT];
  uint32_t nreasons = 0, all_disp = 0;
  uint64_t all_ns = 0, all_gpu = 0;
  int any_gpu = 0;
  for (uint32_t i = 0; i < r->nb; i++) {
    const ProfBatch *b = &r->b[i];
    GpuFlushReason w = (unsigned)b->reason < GPU_FLUSH_REASON_COUNT ? b->reason : GPU_FLUSH_SYNC;
    if (wcount[w] == 0) worder[nreasons++] = w;
    wcount[w]++;
    wdisp[w] += b->dispatches;
    wns[w] += b->end - b->start;
    all_disp += b->dispatches;
    all_ns += b->end - b->start;
    if (b->gpu) {
      wgpu[w] += b->gpu_ns;
      all_gpu += b->gpu_ns;
      wany_gpu[w] = any_gpu = 1;
    }
  }
  int wwidth = width > 17 ? width : 17;
  sb_catf(&sb, "\n%-*s %6s %14s %14s %11s\n", wwidth, "wait", "count", "time (us)",
          "GPU busy (us)", "dispatches");
  for (uint32_t k = 0; k < nreasons; k++) {
    GpuFlushReason w = worder[k];
    sb_catf(&sb, "%-*s %6u %14s %14s %11u\n", wwidth, gpu_prof_reason_name(w), (unsigned)wcount[w],
            gpu_prof_us_fmt(t1, sizeof(t1), wns[w]),
            wany_gpu[w] ? gpu_prof_us_fmt(t2, sizeof(t2), wgpu[w]) : "-",
            (unsigned)wdisp[w]);
  }
  sb_catf(&sb, "%-*s %6u %14s %14s %11u\n", wwidth, "total", (unsigned)r->nb,
          gpu_prof_us_fmt(t1, sizeof(t1), all_ns),
          any_gpu ? gpu_prof_us_fmt(t2, sizeof(t2), all_gpu) : "-",
          (unsigned)all_disp);

  sb_catf(&sb, "\n%-*s %6s %14s %14s\n", wwidth, "transfers", "count", "bytes", "time (us)");
  sb_catf(&sb, "%-*s %6u %14llu %14s\n", wwidth, "mapped buffers", (unsigned)r->nt,
          (unsigned long long)bytes, gpu_prof_us_fmt(t3, sizeof(t3), transfer_ns));

  /* Roofline summary when device bandwidth is measured and dispatches exist. */
  if (r->bw_valid && r->bw_gb_s > 0.0 && r->nrops > 0) {
    sb_catf(&sb, "\nroofline classification (memory_bound: %u, launch_bound: %u, compute_bound: %u, unclassified: %u):\n",
            (unsigned)r->roof_counts[PROF_BOTTLENECK_MEMORY_BOUND],
            (unsigned)r->roof_counts[PROF_BOTTLENECK_LAUNCH_BOUND],
            (unsigned)r->roof_counts[PROF_BOTTLENECK_COMPUTE_BOUND],
            (unsigned)r->roof_counts[PROF_BOTTLENECK_NONE]);
    for (uint32_t k = 0; k < r->nrops; k++) {
      const ProfRooflineOp *op = &r->rops[k];
      const char *bn = gpu_prof_bottleneck_name(op->bottleneck);
      sb_catf(&sb, "  %-*.*s  %-13s  %s\n",
              width, LABEL_MAX, r->l[op->label],
              bn ? bn : "unclassified",
              op->hint ? op->hint : "-");
    }
  }

  /* Memory & GC diagnostics summary. */
  if (r->mem_allocs > 0 || r->mem_frees > 0 || r->ng > 0) {
    uint32_t pool_ops = r->mem_pool_hits + r->mem_pool_misses;
    sb_catf(&sb, "\nmemory & GC: peak %s (live %s), %u alloc%s (%s), %u free%s",
            fmt_bytes_short(b1, sizeof(b1), r->mem_peak_total),
            fmt_bytes_short(b2, sizeof(b2), r->mem_peak_live),
            (unsigned)r->mem_allocs, r->mem_allocs == 1 ? "" : "s",
            fmt_bytes_short(t1, sizeof(t1), r->mem_alloc_bytes),
            (unsigned)r->mem_frees, r->mem_frees == 1 ? "" : "s");
    if (pool_ops > 0) {
      sb_catf(&sb, ", pool hit %.1f%% (%u/%u)",
              100.0 * (double)r->mem_pool_hits / (double)pool_ops,
              (unsigned)r->mem_pool_hits, (unsigned)pool_ops);
    }
    sb_catf(&sb, ", %u GC%s", (unsigned)r->ng, r->ng == 1 ? "" : "s");
    if (r->ng > 0) {
      sb_catf(&sb, " (%s us total, max %s us)",
              gpu_prof_us_fmt(t2, sizeof(t2), r->gc_total_ns),
              gpu_prof_us_fmt(t3, sizeof(t3), r->gc_max_ns));
    }
    sb_cat_cstr(&sb, "\n");
    for (uint32_t i = 0; i < r->nwarnings; i++) {
      sb_catf(&sb, "  warning: %s\n", r->warnings[i]);
    }
  }

  if (r->nf > 0) {
    sb_cat_cstr(&sb, "\nfusion suggestions (GPU.fuse):\n");
    for (uint32_t i = 0; i < r->nf; i++) {
      const FusionRun *fr = &r->f[i];
      sb_catf(&sb, "  batch %u: %u dispatches (", (unsigned)fr->batch, (unsigned)fr->count);
      for (uint32_t k = 0; k < fr->count; k++) {
        if (k > 0) sb_cat_cstr(&sb, ", ");
        sb_cat_cstr(&sb, gpu_prof_label_of(r, &r->d[fr->start + k]));
      }
      sb_catf(&sb, "), %llu elements, %s us",
              (unsigned long long)fr->elements, gpu_prof_us_fmt(t1, sizeof(t1), fr->time_ns));
      const char *src = gpu_prof_source_of(r, &r->d[fr->start]);
      if (src) {
        sb_cat_cstr(&sb, " [");
        sb_cat_cstr(&sb, src);
        sb_cat_cstr(&sb, "]");
      }
      sb_cat_cstr(&sb, "\n");
    }
  }

  sb_cat_cstr(&sb, "\nhardware counters: VK_KHR_performance_query ");
  if (r->counters_supported) {
    sb_catf(&sb, "available (%u counters; sampling not enabled)\n", (unsigned)r->ncounters);
  } else {
    sb_cat_cstr(&sb, "not supported");
    if (r->counters_reason) {
      sb_cat_cstr(&sb, " (");
      sb_cat_cstr(&sb, r->counters_reason);
      sb_cat_cstr(&sb, ")");
    }
    sb_cat_cstr(&sb, "\n");
  }

  if (not_run) {
    sb_catf(&sb, "\n%u dispatches did not run inside the profile, and have no time.\n",
            (unsigned)not_run);
  }
  if (cpu_in_gpu) {
    sb_catf(&sb, "\n%u dispatches have CPU-side time: their batch has no usable timestamps.\n",
            (unsigned)cpu_in_gpu);
  }
  if (r->lost) {
    sb_catf(&sb, "\n%llu events were not recorded: out of host memory.\n",
            (unsigned long long)r->lost);
  }

  r->table_cache = sb_finish(&sb);
  if (!r->table_cache) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile#table: out of host memory");
    return NULL;
  }
  return r->table_cache;
}

/* ---- Chrome trace JSON ---- */

enum { TID_HOST = 1, TID_WAIT = 2, TID_GPU = 3 };

void gpu_prof_sb_json_str(ProfStrBuf *sb, const char *prefix, const char *str) {
  sb_cat_cstr(sb, "\"");
  if (prefix) sb_cat_cstr(sb, prefix);
  for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
    char esc[8];
    if (*p == '"' || *p == '\\') {
      esc[0] = '\\'; esc[1] = (char)*p;
      sb_cat(sb, esc, 2);
    } else if (*p < 0x20) {
      snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
      sb_cat_cstr(sb, esc);
    } else {
      sb_cat(sb, (const char *)p, 1);
    }
  }
  sb_cat_cstr(sb, "\"");
}

void gpu_prof_sb_json_str_or_null(ProfStrBuf *sb, const char *str) {
  if (str) gpu_prof_sb_json_str(sb, NULL, str);
  else sb_cat_cstr(sb, "null");
}

void gpu_prof_sb_json_float_or_null(ProfStrBuf *sb, double v, int ok) {
  if (ok && gpu_prof_isfinite(v)) sb_catf(sb, "%.6f", v);
  else sb_cat_cstr(sb, "null");
}

static void trace_meta(ProfStrBuf *sb, int first, const char *what, int tid,
                       const char *key, const char *value, int number) {
  sb_catf(sb, "%s{\"name\":\"%s\",\"ph\":\"M\",\"pid\":1,\"tid\":%d,\"ts\":0,\"args\":{\"%s\":",
          first ? "" : ",\n", what, tid, key);
  if (value) gpu_prof_sb_json_str(sb, NULL, value);
  else sb_catf(sb, "%d", number);
  sb_cat_cstr(sb, "}}");
}

static void trace_slice(ProfStrBuf *sb, const gpu_core_profile *r, const char *prefix,
                        const char *name, const char *cat, int tid, uint64_t start, uint64_t end) {
  char t1[32], t2[32];
  uint64_t ts = gpu_prof_since(r, start), te = gpu_prof_since(r, end);
  sb_cat_cstr(sb, ",\n{\"name\":");
  gpu_prof_sb_json_str(sb, prefix, name);
  sb_catf(sb, ",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"ts\":%s,\"dur\":%s,\"args\":",
          cat, tid, gpu_prof_us_fmt(t1, sizeof(t1), ts),
          gpu_prof_us_fmt(t2, sizeof(t2), te > ts ? te - ts : 0));
}

const char *gpu_core_profile_trace(gpu_core_profile *r) {
  if (!r) return "{}";
  if (r->trace_cache) return r->trace_cache;

  char t1[32];
  ProfStrBuf sb;
  sb_init(&sb, 2048 + (size_t)(2 * r->nd + r->nb + r->nt + r->nm + r->ng) * 240);
  sb_cat_cstr(&sb, "{\"traceEvents\":[\n");

  char pname[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 32];
  snprintf(pname, sizeof(pname), "GPU.profile on %s", r->device);
  trace_meta(&sb, 1, "process_name", TID_HOST, "name", pname, 0);
  trace_meta(&sb, 0, "thread_name", TID_HOST, "name", "host", 0);
  trace_meta(&sb, 0, "thread_name", TID_WAIT, "name", "wait", 0);
  trace_meta(&sb, 0, "thread_name", TID_GPU, "name",
             r->timestamps ? "GPU (timestamp queries)" : "GPU (CPU-side time: shares of each wait)", 0);
  for (int tid = TID_HOST; tid <= TID_GPU; tid++) {
    trace_meta(&sb, 0, "thread_sort_index", tid, "sort_index", NULL, tid);
  }

  trace_slice(&sb, r, NULL, "GPU.profile", "profile", TID_HOST, r->start, r->end);
  sb_catf(&sb, "{\"dispatches\":%u,\"waits\":%u,\"transfers\":%u,\"clock\":\"%s\",\"fusion_suggestions\":%u,\"gc_count\":%u}}",
          (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, r->timestamps ? "gpu" : "cpu",
          (unsigned)r->nf, (unsigned)r->ng);

  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    const char *src = gpu_prof_source_of(r, d);
    trace_slice(&sb, r, "record ", gpu_prof_label_of(r, d), "record", TID_HOST, d->record_start, d->record_end);
    if (d->batch == NOT_RUN) sb_cat_cstr(&sb, "{\"batch\":null");
    else sb_catf(&sb, "{\"batch\":%u", (unsigned)d->batch);
    sb_cat_cstr(&sb, ",\"source\":");
    gpu_prof_sb_json_str_or_null(&sb, src);
    sb_catf(&sb, ",\"bytes\":%llu}}", (unsigned long long)d->bytes);
  }
  for (uint32_t i = 0; i < r->nt; i++) {
    trace_slice(&sb, r, NULL, "map", "transfer", TID_HOST, r->t[i].start, r->t[i].end);
    sb_catf(&sb, "{\"bytes\":%llu}}", (unsigned long long)r->t[i].bytes);
  }
  for (uint32_t i = 0; i < r->ng; i++) {
    const ProfGcEvent *g = &r->g[i];
    const char *reason = g->retry ? "oom_retry" : "threshold";
    char name[48];
    snprintf(name, sizeof(name), "GC (%s)", reason);
    uint64_t freed = g->bytes_before > g->bytes_after ? g->bytes_before - g->bytes_after : 0;
    trace_slice(&sb, r, NULL, name, "gc", TID_HOST, g->start, g->end);
    sb_catf(&sb, "{\"reason\":\"%s\",\"bytes_before\":%llu,\"bytes_after\":%llu,\"bytes_freed\":%llu,\"graveyard_bytes\":%llu}}",
            reason, (unsigned long long)g->bytes_before, (unsigned long long)g->bytes_after,
            (unsigned long long)freed, (unsigned long long)g->graveyard_bytes);
  }
  for (uint32_t i = 0; i < r->nm; i++) {
    const ProfMemEvent *e = &r->m[i];
    sb_catf(&sb, ",\n{\"name\":\"GPU Memory\",\"cat\":\"memory\",\"ph\":\"C\",\"pid\":1,\"tid\":%d,\"ts\":%s,\"args\":{\"live_bytes\":%llu,\"pool_bytes\":%llu}}",
            TID_HOST, gpu_prof_us_fmt(t1, sizeof(t1), gpu_prof_since(r, e->time_ns)),
            (unsigned long long)e->live_bytes, (unsigned long long)e->pool_bytes);
  }
  for (uint32_t i = 0; i < r->nb; i++) {
    const ProfBatch *b = &r->b[i];
    char name[48];
    snprintf(name, sizeof(name), "wait (%s)", gpu_prof_reason_name(b->reason));
    trace_slice(&sb, r, NULL, name, "wait", TID_WAIT, b->start, b->end);
    sb_catf(&sb, "{\"reason\":\"%s\",\"batch\":%u,\"dispatches\":%u,\"gpu_us\":%s%s}}",
            gpu_prof_reason_name(b->reason), (unsigned)i, (unsigned)b->dispatches,
            b->gpu ? gpu_prof_us_fmt(t1, sizeof(t1), b->gpu_ns) : "null",
            b->failed ? ",\"failed\":true" : "");
  }
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    if (d->batch == NOT_RUN) continue;
    int bw_ok = 0, ratio_ok = 0;
    double bw = gpu_prof_dispatch_bw(d, &bw_ok);
    double ratio = gpu_prof_ratio_to_peak(bw, bw_ok, r, &ratio_ok);
    uint32_t fg = gpu_prof_fusion_group_of(r, i);
    trace_slice(&sb, r, NULL, gpu_prof_label_of(r, d), "dispatch", TID_GPU, d->start, d->end);
    sb_catf(&sb, "{\"batch\":%u,\"groups\":[%u,%u,%u],\"clock\":\"%s\",\"source\":",
            (unsigned)d->batch, (unsigned)d->groups[0], (unsigned)d->groups[1],
            (unsigned)d->groups[2], d->gpu ? "gpu" : "cpu");
    gpu_prof_sb_json_str_or_null(&sb, gpu_prof_source_of(r, d));
    sb_catf(&sb, ",\"bytes\":%llu,\"bandwidth_gb_s\":", (unsigned long long)d->bytes);
    gpu_prof_sb_json_float_or_null(&sb, bw, bw_ok);
    sb_cat_cstr(&sb, ",\"bandwidth_ratio\":");
    gpu_prof_sb_json_float_or_null(&sb, ratio, ratio_ok);
    sb_cat_cstr(&sb, ",\"bottleneck\":");
    gpu_prof_sb_json_str_or_null(&sb, gpu_prof_bottleneck_name(d->bottleneck));
    if (fg != NOT_RUN) sb_catf(&sb, ",\"fusion_group\":%u", (unsigned)fg);
    sb_cat_cstr(&sb, "}}");
  }

  sb_cat_cstr(&sb, "\n],\"displayTimeUnit\":\"ns\",\"otherData\":{\"device\":");
  gpu_prof_sb_json_str(&sb, NULL, r->device);
  sb_cat_cstr(&sb, ",\"clock\":");
  gpu_prof_sb_json_str(&sb, NULL, gpu_prof_clock_words(r));
  sb_cat_cstr(&sb, ",\"timestamp_period_ns\":");
  gpu_prof_sb_json_float_or_null(&sb, (double)r->period, gpu_prof_isfinite((double)r->period));
  sb_catf(&sb, ",\"timestamp_valid_bits\":%u,\"measured_bandwidth_gb_s\":",
          (unsigned)r->valid_bits);
  gpu_prof_sb_json_float_or_null(&sb, r->bw_gb_s, r->bw_valid);
  sb_cat_cstr(&sb, ",\"measured_bandwidth_clock\":");
  gpu_prof_sb_json_str_or_null(&sb, r->bw_valid ? (r->bw_gpu ? "gpu" : "cpu") : NULL);

  sb_cat_cstr(&sb, ",\"fusion_suggestions\":[");
  for (uint32_t i = 0; i < r->nf; i++) {
    const FusionRun *fr = &r->f[i];
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"start\":%u,\"count\":%u,\"labels\":[",
            (unsigned)fr->start, (unsigned)fr->count);
    for (uint32_t k = 0; k < fr->count; k++) {
      if (k > 0) sb_cat_cstr(&sb, ",");
      gpu_prof_sb_json_str(&sb, NULL, gpu_prof_label_of(r, &r->d[fr->start + k]));
    }
    sb_catf(&sb, "],\"batch\":%u,\"elements\":%llu,\"bytes\":",
            (unsigned)fr->batch, (unsigned long long)fr->elements);
    if (fr->bytes) sb_catf(&sb, "%llu", (unsigned long long)fr->bytes);
    else sb_cat_cstr(&sb, "null");
    sb_catf(&sb, ",\"time_us\":%s,\"source\":", gpu_prof_us_fmt(t1, sizeof(t1), fr->time_ns));
    gpu_prof_sb_json_str_or_null(&sb, gpu_prof_source_of(r, &r->d[fr->start]));
    sb_cat_cstr(&sb, "}");
  }

  sb_catf(&sb, "],\"memory\":{\"peak_bytes\":%llu,\"peak_live_bytes\":%llu,\"allocs\":%u,\"frees\":%u,\"pool_hits\":%u,\"pool_misses\":%u,\"gc_count\":%u,\"gc_total_us\":%s,\"gc_max_us\":%s}",
          (unsigned long long)r->mem_peak_total, (unsigned long long)r->mem_peak_live,
          (unsigned)r->mem_allocs, (unsigned)r->mem_frees,
          (unsigned)r->mem_pool_hits, (unsigned)r->mem_pool_misses,
          (unsigned)r->ng, gpu_prof_us_fmt(t1, sizeof(t1), r->gc_total_ns),
          gpu_prof_us_fmt(pname, sizeof(pname), r->gc_max_ns));

  sb_catf(&sb, ",\"roofline\":{\"available\":%s,\"memory_bound\":%u,\"launch_bound\":%u,\"compute_bound\":%u,\"unclassified\":%u}",
          (r->bw_valid && r->bw_gb_s > 0.0) ? "true" : "false",
          (unsigned)r->roof_counts[PROF_BOTTLENECK_MEMORY_BOUND],
          (unsigned)r->roof_counts[PROF_BOTTLENECK_LAUNCH_BOUND],
          (unsigned)r->roof_counts[PROF_BOTTLENECK_COMPUTE_BOUND],
          (unsigned)r->roof_counts[PROF_BOTTLENECK_NONE]);

  sb_cat_cstr(&sb, ",\"performance_counters\":{\"supported\":");
  sb_cat_cstr(&sb, r->counters_supported ? "true" : "false");
  sb_cat_cstr(&sb, ",\"extension\":\"VK_KHR_performance_query\",\"sampling\":false,\"reason\":");
  gpu_prof_sb_json_str_or_null(&sb, r->counters_reason);
  sb_catf(&sb, ",\"count\":%u", (unsigned)r->ncounters);
  if (r->counters_supported && r->ncounters > 0) {
    sb_cat_cstr(&sb, ",\"counters\":[");
    for (uint32_t i = 0; i < r->ncounters; i++) {
      if (i > 0) sb_cat_cstr(&sb, ",");
      sb_catf(&sb, "{\"index\":%u,\"name\":", (unsigned)r->counters[i].index);
      gpu_prof_sb_json_str_or_null(&sb, r->counters[i].name);
      sb_cat_cstr(&sb, ",\"category\":");
      gpu_prof_sb_json_str_or_null(&sb, r->counters[i].category);
      sb_cat_cstr(&sb, ",\"unit\":");
      gpu_prof_sb_json_str_or_null(&sb, r->counters[i].unit);
      sb_cat_cstr(&sb, ",\"scope\":");
      gpu_prof_sb_json_str_or_null(&sb, r->counters[i].scope);
      sb_cat_cstr(&sb, ",\"storage\":");
      gpu_prof_sb_json_str_or_null(&sb, r->counters[i].storage);
      sb_cat_cstr(&sb, "}");
    }
    sb_cat_cstr(&sb, "]");
  }
  sb_cat_cstr(&sb, "}}}\n");

  r->trace_cache = sb_finish(&sb);
  if (!r->trace_cache) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile#trace: out of host memory");
    return NULL;
  }
  return r->trace_cache;
}

long gpu_core_profile_write_trace(gpu_core_profile *r, const char *path) {
  if (!r || !path) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU::Profile#write_trace: missing path");
  }
  const char *json = gpu_core_profile_trace(r);
  if (!json) return -1;
  FILE *f = fopen(path, "wb");
  if (!f) {
    int saved = errno;
    errno = saved;
    return gpu_core_fail(GPU_CORE_IO, "GPU::Profile#write_trace(%.400s)", path);
  }
  size_t n = strlen(json);
  int ok = fwrite(json, 1, n, f) == n;
  int saved = errno;
  if (fclose(f) != 0 && ok) {
    ok = 0;
    saved = errno;
  }
  if (!ok) {
    errno = saved;
    return gpu_core_fail(GPU_CORE_IO, "GPU::Profile#write_trace(%.400s)", path);
  }
  return 0;
}
