/* gpu_profile.c -- GPU.profile, GPU.benchmark, bandwidth & counter inspection.
 *
 *   prof = GPU.profile { (a * 2 + 1 - 3 + 4).to_a }
 *   puts prof.table                    # a text table (also prof.to_s)
 *   prof.write_trace("trace.json")     # Chrome trace JSON, for ui.perfetto.dev
 *
 *   bench = GPU.benchmark(n: 100, warmup: 5) { (a * 2 + 1).to_a }
 *   puts bench
 *
 *   bw = GPU.measure_bandwidth         # device copy bandwidth (vkCmdCopyBuffer)
 *   counters = GPU.counters            # VK_KHR_performance_query availability
 *
 * While a GPU.profile block runs, three kinds of event are recorded:
 *
 *  - a dispatch: its label, the Ruby file:line that issued it, its distinct
 *    bound buffer bytes, storage buffer identities/element counts (for
 *    GPU.fuse suggestions), the batch it ran in, and its time;
 *  - a wait: the host ending a batch, submitting it and waiting for its fence,
 *    and why the batch ran then (GPU.sync, a mapping, a full batch, ...);
 *  - a host transfer: one mapping of a buffer (gpu_rt_buffer_map to
 *    gpu_rt_buffer_unmap), its size in bytes and how long it was open.
 *
 * ---- Dispatch time ----
 *
 * When the compute queue has timestamp queries (GPU.info[:features]
 * [:timestamp_query]), a batch writes one timestamp before its first
 * dispatch and one after each dispatch (BOTTOM_OF_PIPE, written when all the
 * commands before it have finished). A dispatch's time runs from the
 * timestamp before it to its own, so it includes the barrier that separates
 * it from the dispatch before. The ticks are masked to timestampValidBits and
 * taken relative to the batch's first timestamp, which survives one
 * wrap-around, and are turned into nanoseconds with timestampPeriod.
 *
 * Without timestamp queries, or with GPU.profile(timestamps: false), the host
 * can time only a whole batch: from the end of recording to the fence. Each
 * dispatch of the batch then gets an equal share of that, and the table and
 * the trace say so.
 *
 * ---- Two clocks ----
 *
 * GPU time is not host time, and the offset between them is not measured. A
 * batch's dispatches keep the durations and gaps the timestamps give, and
 * the batch as a whole is placed on the host's time axis so that it ends when
 * the host's wait for it ended: the host learns of the end through the fence.
 * It is moved later if that would put it before the submit, or over the batch
 * before it. Timestamps that say the GPU was busy for more than twice as long
 * as the host waited (plus 1 ms) cannot be right, and that batch falls back to
 * CPU-side time.
 *
 * ---- The query pool ----
 *
 * One VK_QUERY_TYPE_TIMESTAMP pool of GPU_PROFILE_QUERIES queries, created by
 * the first profile that uses timestamps and kept until shutdown. A batch
 * recorded inside a profile resets the whole pool as its first command, so
 * the pool is reused by every batch. A batch holds at most GPU_MAX_DESC_SETS
 * dispatches, and so never needs more queries than the pool has.
 *
 * ---- Profiles and batches ----
 *
 * GPU.profile first runs whatever was recorded before it, without recording
 * that, so that every batch the profile sees holds only its own dispatches.
 * When the block ends, its dispatches that are still waiting run, so that each
 * one has its time. A block inside another records into both: the inner
 * profile gets what happened during its block, and the outer one gets all of
 * it. An exception (or a break) ends the profile and goes on; nothing is
 * returned.
 *
 * ---- Overhead ----
 *
 * The core calls the hooks only while gpu_profiling is set. With no profile
 * running, the cost is a test of that int at each hook: no clock is read,
 * nothing is allocated, and no command is added to the batch.
 *
 * ---- Where it lives ----
 *
 * The profiler is code of the binding for mruby, registered with the core
 * as a table of hooks (gpu_core_set_profiler). It still reads the core's
 * context and runs its batch through gpu_core_internal.h; giving it an
 * interface of its own is a later step (docs/spinel.md).
 */
#include "gpu_internal.h"
#include <mruby/array.h>
#include <mruby/class.h>
#include <mruby/data.h>
#include <mruby/debug.h>
#include <mruby/error.h>
#include <mruby/hash.h>
#include <mruby/numeric.h>
#include <mruby/proc.h>
#include <mruby/string.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* gpu_profiling is the core's (gpu_vulkan.c): the profiler sets it while a
 * GPU.profile or GPU.benchmark block runs. */

#define NOT_RUN UINT32_MAX
#define PROF_MAX_BUF_IDS 8
#define BW_DEFAULT_BYTES ((uint64_t)4 << 20)
#define BW_DEFAULT_ITERS 10
#define BENCH_DEFAULT_N 100
#define BENCH_DEFAULT_WARMUP 5

/* ---- The log ----
 *
 * Every profile block that is running records into one log. A block
 * remembers where the log stood when it started and copies out what came
 * after when it ends; the outermost block clears the log. */

typedef struct {
  uint32_t label;          /* index into the labels; NOT_RUN if it was lost */
  uint32_t source;         /* index into the sources ("file:line"); NOT_RUN if unknown */
  uint32_t batch;          /* index of the batch it ran in; NOT_RUN until then */
  uint32_t query;          /* the timestamp written after it; 0 = none */
  uint32_t groups[3];
  uint64_t record_start;   /* host ns: while gpu_rt_dispatch recorded it */
  uint64_t record_end;
  uint64_t start, end;     /* host-axis ns, once its batch has run */
  uint64_t bytes;          /* sum of logical sizes of distinct bound buffers */
  uint64_t elem_count;     /* common storage buffer element count, or 0 */
  uint64_t elem_bytes;     /* common storage buffer byte size, or 0 */
  uint64_t buf_ids[PROF_MAX_BUF_IDS];
  uint32_t nbuf_ids;
  uint8_t  same_size;      /* candidate element-wise dispatch on same-sized storage buffers */
  uint8_t  buf_ids_trunc;  /* more than PROF_MAX_BUF_IDS distinct storage buffers */
  uint8_t  gpu;            /* start and end come from timestamps */
} ProfDispatch;

typedef struct {
  GpuFlushReason reason;
  uint32_t dispatches;
  uint64_t start, end;     /* host ns: the wait */
  uint64_t gpu_ns;         /* the batch on the GPU, from timestamps; when gpu */
  uint8_t  gpu;            /* the times of its dispatches come from timestamps */
  uint8_t  failed;         /* the batch did not run (the flush raised) */
} ProfBatch;

typedef struct {
  uint64_t bytes;
  uint64_t start, end;     /* host ns: from map to unmap */
} ProfTransfer;

typedef struct {
  uint32_t index;
  char    *name;
  char    *category;
  char    *description;
  const char *unit;
  const char *scope;
  const char *storage;
} ProfCounterInfo;

static struct {
  int depth;               /* profile blocks running */
  int asked;               /* the outermost block did not say timestamps: false */
  int timestamps;          /* and the device has them */
  int batch_queries;       /* the batch being recorded writes timestamps */
  mrb_state *mrb;          /* live state while a profile runs, for Ruby source lines */
  uint32_t batch_first;    /* its first dispatch in the log */
  uint64_t gpu_end;        /* where the last batch ended on the GPU track */
  VkQueryPool pool;
  ProfDispatch *d; uint32_t nd, cd;
  ProfBatch    *b; uint32_t nb, cb;
  ProfTransfer *t; uint32_t nt, ct;
  char        **l; uint32_t nl, cl;      /* labels, in the order they first came */
  char       **src; uint32_t nsrc, csrc; /* "file:line" strings, interned */
  uint64_t lost;           /* events not recorded for want of memory */
  uint64_t ts[GPU_PROFILE_QUERIES];

  /* Cached device copy bandwidth from GPU.measure_bandwidth (SI GB/s = B/ns). */
  int      bw_valid;
  double   bw_gb_s;
  int      bw_gpu;         /* 1 when measured with timestamps, 0 for host wall time */
  uint64_t bw_bytes;

  /* Cached VK_KHR_performance_query availability and counter metadata. */
  int              counters_queried;
  int              counters_supported;
  char            *counters_reason;
  ProfCounterInfo *counters;
  uint32_t         ncounters;
} P;

/* For test/capi only (gpu_profile_test_set_timestamps): supply the query
 * results, period and valid-bit count that gpu_profile_batch_done reads,
 * without touching the device or query pool. */
static struct {
  int active;
  uint32_t count;
  uint32_t valid_bits;
  float period;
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

/* Room for one more element. The hooks run in the middle of recording and
 * must not raise, so a failure here only loses the event. */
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
  free(P.d); free(P.b); free(P.t); free(P.l); free(P.src);
  P.d = NULL; P.b = NULL; P.t = NULL; P.l = NULL; P.src = NULL;
  P.nd = P.cd = P.nb = P.cb = P.nt = P.ct = P.nl = P.cl = P.nsrc = P.csrc = 0;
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

/* ---- Ruby source location ---- */

static int ends_with(const char *s, const char *suffix) {
  size_t sn = strlen(s), xn = strlen(suffix);
  return sn >= xn && strcmp(s + sn - xn, suffix) == 0;
}

/* Skip internal gpu_runtime / sibling mrblib/gpu_*.rb wrapper frames when a
 * user caller frame exists above them. */
static int is_internal_frame(const char *file) {
  if (!file) return 0;
  if (strcmp(file, "gpu_runtime.rb") == 0 || ends_with(file, "/gpu_runtime.rb")) return 1;
  if (strncmp(file, "mrblib/gpu_", 11) == 0 || strstr(file, "/mrblib/gpu_") != NULL) return 1;
  return 0;
}

static uint32_t capture_source(mrb_state *mrb) {
  if (!mrb || !mrb->c || !mrb->c->ci || !mrb->c->cibase || !mrb->c->ciend) return NOT_RUN;
  ptrdiff_t ciidx = mrb->c->ci - mrb->c->cibase;
  ptrdiff_t cimax = mrb->c->ciend - mrb->c->cibase;
  if (ciidx < 0 || cimax <= 0) return NOT_RUN;
  if (ciidx >= cimax) ciidx = cimax - 1;

  const char *chosen_file = NULL, *fallback_file = NULL;
  int32_t chosen_line = -1, fallback_line = -1;

  for (ptrdiff_t i = ciidx; i >= 0; i--) {
    const mrb_callinfo *ci = &mrb->c->cibase[i];
    if (!ci->proc || MRB_PROC_CFUNC_P(ci->proc)) continue;
    if (MRB_PROC_ALIAS_P(ci->proc)) continue;
    const mrb_irep *irep = ci->proc->body.irep;
    if (!irep || !irep->debug_info || !irep->iseq || !ci->pc) continue;
    if (ci->pc <= irep->iseq) continue;
    uint32_t idx = (uint32_t)((ci->pc - 1) - irep->iseq);
    if (idx >= irep->ilen) continue;
    int32_t line = -1;
    const char *file = NULL;
    if (!mrb_debug_get_position(mrb, irep, idx, &line, &file) || !file || line <= 0) continue;
    if (!fallback_file) {
      fallback_file = file;
      fallback_line = line;
    }
    if (is_internal_frame(file)) continue;
    chosen_file = file;
    chosen_line = line;
    break;
  }
  if (!chosen_file) {
    chosen_file = fallback_file;
    chosen_line = fallback_line;
  }
  if (!chosen_file || chosen_line <= 0) return NOT_RUN;

  char buf[1024];
  int n = snprintf(buf, sizeof(buf), "%s:%d", chosen_file, (int)chosen_line);
  if (n <= 0) return NOT_RUN;
  if ((size_t)n < sizeof(buf)) return intern_str(&P.src, &P.nsrc, &P.csrc, buf);

  size_t need = strlen(chosen_file) + 24;
  char *dyn = malloc(need);
  if (!dyn) return NOT_RUN;
  snprintf(dyn, need, "%s:%d", chosen_file, (int)chosen_line);
  uint32_t id = intern_str(&P.src, &P.nsrc, &P.csrc, dyn);
  free(dyn);
  return id;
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

static uint64_t add_sat_u64(uint64_t a, uint64_t b) {
  return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

/* ---- Timestamp math ---- */

/* Convert timestamp ticks to nanoseconds using `period` (ns per tick).
 * Returns 0 when the period is not positive or the result is outside
 * uint64_t's range (a wrapped or bogus timestamp, NaN, or Inf). */
static int ticks_ns(uint64_t ticks, float period, uint64_t *out) {
  /* 2^64 is exact in IEEE-754 double, whereas (double)UINT64_MAX rounds up
   * to 2^64 and would let 2^64 reach the cast, which is undefined in C. */
  const double two64 = 18446744073709551616.0;
  const double ns = (double)ticks * (double)period + 0.5;
  if (!(period > 0.0f) || !(ns >= 0.0) || ns >= two64) return 0;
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

/* ---- Hooks (gpu_core_profiler in gpu_core_internal.h) ----
 *
 * The core calls them while gpu_profiling is set; gpu_profile_define
 * registers them. gpu_profile_now, the clock, is the core's. */

static void gpu_profile_batch_begin(VkCommandBuffer cmd) {
  P.batch_first = P.nd;
  P.batch_queries = P.timestamps;
  if (P.batch_queries) {
    vkCmdResetQueryPool(cmd, P.pool, 0, GPU_PROFILE_QUERIES);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, P.pool, 0);
  }
}

static int gpu_profile_batch_full(void) {
  /* The first timestamp, one per dispatch so far, and one for the next. */
  return P.batch_queries && (uint64_t)g_ctx.batch_dispatches + 2 > GPU_PROFILE_QUERIES;
}

static void gpu_profile_dispatch(VkCommandBuffer cmd, uint32_t index, const char *label,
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
  d->source = capture_source(P.mrb);
  d->batch = NOT_RUN;
  d->query = query;
  d->groups[0] = group_x;
  d->groups[1] = group_y;
  d->groups[2] = group_z;
  d->record_start = record_start;
  d->record_end = gpu_profile_now();

  /* Sum logical sizes of distinct bound storage + uniform buffers. */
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

  /* Record element-wise same-size candidate metadata for GPU.fuse analysis. */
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

static void gpu_profile_batch_done(GpuFlushReason why, uint64_t start, uint64_t end, int ok) {
  const uint32_t first = P.batch_first, last = P.nd;
  const int queries = P.batch_queries;
  P.batch_first = P.nd;
  P.batch_queries = 0;
  if (!ROOM(P.b, P.nb, P.cb)) {
    P.lost++;
    return;   /* its dispatches stay NOT_RUN */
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

  /* The timestamps, if this batch wrote them. Read without WAIT_BIT: the
   * fence has signalled, and a query that was never written must not hang. */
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
      have = 0;   /* see "Two clocks" */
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
      if (s < prev) s = prev;   /* in order, and never over the one before */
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
    /* CPU-side: the batch's wait, in equal shares. */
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

static void gpu_profile_transfer(VkDeviceSize bytes, uint64_t start, uint64_t end) {
  if (!ROOM(P.t, P.nt, P.ct)) {
    P.lost++;
    return;
  }
  ProfTransfer *t = &P.t[P.nt++];
  t->bytes = (uint64_t)bytes;
  t->start = start;
  t->end = end > start ? end : start;
}

static void gpu_profile_shutdown(void) {
  if (P.pool != VK_NULL_HANDLE) vkDestroyQueryPool(g_ctx.device, P.pool, NULL);
  P.pool = VK_NULL_HANDLE;
  log_clear();
  counters_cache_clear();
  P.bw_valid = 0;
  P.bw_gb_s = 0.0;
  P.bw_gpu = 0;
  P.bw_bytes = 0;
  P_test.active = 0;
  P_test.count = 0;
  P.depth = 0;
  P.mrb = NULL;
  gpu_profiling = 0;
}

static const gpu_core_profiler profiler_hooks = {
  gpu_profile_batch_begin,
  gpu_profile_batch_full,
  gpu_profile_dispatch,
  gpu_profile_batch_done,
  gpu_profile_transfer,
  gpu_profile_shutdown,
};

/* ---- Fusion suggestions ---- */

typedef struct {
  uint32_t start;
  uint32_t count;
  uint32_t batch;
  uint64_t elements;
  uint64_t bytes;          /* common storage buffer byte size, or 0 if mixed */
  uint64_t time_ns;
} FusionRun;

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

/* ---- A finished profile (GPU::Profile) ----
 *
 * Its own copy of its part of the log, so it outlives the log, the device and
 * other profiles. */

typedef struct {
  ProfDispatch    *d; uint32_t nd;
  ProfBatch       *b; uint32_t nb;
  ProfTransfer    *t; uint32_t nt;
  char           **l; uint32_t nl;
  char          **src; uint32_t nsrc;
  FusionRun       *f; uint32_t nf;
  uint64_t start, end;     /* host ns: the block */
  int timestamps;          /* the profile used timestamp queries */
  int asked;               /* it did not say timestamps: false */
  float period;            /* timestampPeriod, ns per tick */
  uint32_t valid_bits;
  uint64_t lost;
  int      bw_valid;
  double   bw_gb_s;
  int      bw_gpu;
  int              counters_supported;
  char            *counters_reason;
  ProfCounterInfo *counters;
  uint32_t         ncounters;
  char device[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} GpuProfile;

static void profile_free(mrb_state *mrb, void *p) {
  (void)mrb;
  GpuProfile *r = (GpuProfile *)p;
  if (!r) return;
  for (uint32_t i = 0; i < r->nl; i++) free(r->l[i]);
  for (uint32_t i = 0; i < r->nsrc; i++) free(r->src[i]);
  free(r->l);
  free(r->src);
  free(r->d);
  free(r->b);
  free(r->t);
  free(r->f);
  free(r->counters_reason);
  counters_free_list(r->counters, r->ncounters);
  free(r);
}

static const struct mrb_data_type profile_type = { "GPU::Profile", profile_free };

static int build_fusion_runs(GpuProfile *r) {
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

typedef struct {
  uint32_t d0, b0, t0;     /* where the log stood when the block started */
  uint64_t start;
  mrb_state *prev_mrb;
  mrb_value blk;
} ProfMark;

static void *copy_of(const void *src, size_t n, size_t elem) {
  void *p = malloc(n ? n * elem : 1);
  if (p && n) memcpy(p, src, n * elem);
  return p;
}

static GpuProfile *profile_extract(const ProfMark *m, uint64_t end) {
  ensure_counters_queried();
  GpuProfile *r = calloc(1, sizeof(*r));
  if (!r) return NULL;
  r->nd = P.nd - m->d0;
  r->nb = P.nb - m->b0;
  r->nt = P.nt - m->t0;
  r->d = copy_of(P.d + m->d0, r->nd, sizeof(ProfDispatch));
  r->b = copy_of(P.b + m->b0, r->nb, sizeof(ProfBatch));
  r->t = copy_of(P.t + m->t0, r->nt, sizeof(ProfTransfer));
  r->l = calloc(P.nl ? P.nl : 1, sizeof(char *));
  r->src = calloc(P.nsrc ? P.nsrc : 1, sizeof(char *));
  if (!r->d || !r->b || !r->t || !r->l || !r->src) {
    profile_free(NULL, r);
    return NULL;
  }
  for (uint32_t i = 0; i < P.nl; i++) {
    r->l[i] = dup_cstr(P.l[i]);
    if (!r->l[i]) {
      r->nl = i;
      profile_free(NULL, r);
      return NULL;
    }
  }
  r->nl = P.nl;
  for (uint32_t i = 0; i < P.nsrc; i++) {
    r->src[i] = dup_cstr(P.src[i]);
    if (!r->src[i]) {
      r->nsrc = i;
      profile_free(NULL, r);
      return NULL;
    }
  }
  r->nsrc = P.nsrc;
  /* Batches are numbered from this profile's first. */
  for (uint32_t i = 0; i < r->nd; i++) {
    if (r->d[i].batch != NOT_RUN) r->d[i].batch -= m->b0;
  }
  r->start = m->start;
  r->end = end;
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
    profile_free(NULL, r);
    return NULL;
  }
  if (P.ncounters > 0) {
    r->counters = counters_copy(P.counters, P.ncounters);
    if (!r->counters) {
      profile_free(NULL, r);
      return NULL;
    }
    r->ncounters = P.ncounters;
  }
  snprintf(r->device, sizeof(r->device), "%s", gpu_core_device_name());
  if (!build_fusion_runs(r)) {
    profile_free(NULL, r);
    return NULL;
  }
  return r;
}

/* ---- Helpers for Ruby values ---- */

static mrb_value us_value(mrb_state *mrb, uint64_t ns) {
  return mrb_float_value(mrb, (mrb_float)ns / 1000.0);
}

static mrb_value sym(mrb_state *mrb, const char *name) {
  return mrb_symbol_value(mrb_intern_cstr(mrb, name));
}

static void hset(mrb_state *mrb, mrb_value h, const char *key, mrb_value v) {
  mrb_hash_set(mrb, h, sym(mrb, key), v);
}

static mrb_value float_or_nil(mrb_state *mrb, double v, int ok) {
  if (!ok || !isfinite(v)) return mrb_nil_value();
  return mrb_float_value(mrb, (mrb_float)v);
}

static double dispatch_bw_gb_s(const ProfDispatch *d, int *ok_out) {
  const uint64_t ns = d->end > d->start ? d->end - d->start : 0;
  if (d->batch == NOT_RUN || d->bytes == 0 || ns == 0) {
    *ok_out = 0;
    return 0.0;
  }
  double v = (double)d->bytes / (double)ns; /* bytes / ns == SI GB/s */
  *ok_out = isfinite(v) && v >= 0.0;
  return *ok_out ? v : 0.0;
}

static double ratio_to_peak(double bw_gb_s, int bw_ok, const GpuProfile *r, int *ok_out) {
  if (!bw_ok || !r->bw_valid || !(r->bw_gb_s > 0.0)) {
    *ok_out = 0;
    return 0.0;
  }
  double ratio = bw_gb_s / r->bw_gb_s;
  *ok_out = isfinite(ratio) && ratio >= 0.0;
  return *ok_out ? ratio : 0.0;
}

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

/* ---- Device copy bandwidth probe (GPU.measure_bandwidth) ---- */

static uint32_t pick_copy_mem_type(uint32_t type_bits) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(g_ctx.physical_device, &mp);
  /* Prefer device-local memory (VRAM on discrete GPUs, main RAM on unified). */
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

typedef struct {
  int ok;
  uint64_t bytes;
  uint64_t transferred;
  uint32_t iterations;
  double median_ns;
  double bw_gb_s;
  int bw_ok;
  int used_gpu;
} BandwidthResult;

static void run_measure_bandwidth(mrb_state *mrb, uint64_t bytes, uint32_t iterations,
                                  int want_ts, BandwidthResult *out) {
  memset(out, 0, sizeof(*out));
  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
  if (gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);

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

  /* One warmup copy, plus `iterations` measured copies. */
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

  out->bytes = bytes;
  out->transferred = bytes <= UINT64_MAX / 2 ? bytes * 2 : UINT64_MAX;
  out->iterations = iterations;
  out->used_gpu = use_ts && gpu_ok == iterations;
  out->median_ns = out->used_gpu
                     ? median_u64(gpu_samples, gpu_ok)
                     : median_u64(cpu_samples, iterations);
  if (out->median_ns > 0.0) {
    double bw = (double)out->transferred / out->median_ns; /* SI GB/s */
    if (isfinite(bw) && bw > 0.0) {
      out->bw_gb_s = bw;
      out->bw_ok = 1;
      P.bw_valid = 1;
      P.bw_gb_s = bw;
      P.bw_gpu = out->used_gpu;
      P.bw_bytes = bytes;
    }
  }
  out->ok = 1;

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
  if (failed) gpu_mrb_raise_last(mrb);
}

/* GPU.measure_bandwidth(bytes: 4 MiB, iterations: 10, timestamps: true) -> Hash */
static mrb_value gpu_s_measure_bandwidth(mrb_state *mrb, mrb_value self) {
  mrb_sym names[3] = {
    mrb_intern_lit(mrb, "bytes"),
    mrb_intern_lit(mrb, "iterations"),
    mrb_intern_lit(mrb, "timestamps"),
  };
  mrb_value values[3];
  mrb_kwargs kw = { 3, 0, names, values, NULL };
  mrb_get_args(mrb, ":", &kw);
  if (gpu_profiling) {
    mrb_raise(mrb, E_ARGUMENT_ERROR,
      "GPU.measure_bandwidth cannot run inside a GPU.profile block");
  }

  uint64_t bytes = BW_DEFAULT_BYTES;
  uint32_t iterations = BW_DEFAULT_ITERS;
  int want_ts = 1;
  if (!mrb_undef_p(values[0])) {
    if (!mrb_integer_p(values[0])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.measure_bandwidth: bytes must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[0]));
    }
    mrb_int b = mrb_integer(values[0]);
    if (b <= 0) mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.measure_bandwidth: bytes must be positive");
    bytes = (uint64_t)b;
  }
  if (!mrb_undef_p(values[1])) {
    if (!mrb_integer_p(values[1])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.measure_bandwidth: iterations must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[1]));
    }
    mrb_int it = mrb_integer(values[1]);
    if (it < 1 || it > UINT32_MAX) {
      mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.measure_bandwidth: iterations must be at least 1");
    }
    iterations = (uint32_t)it;
  }
  if (!mrb_undef_p(values[2])) want_ts = mrb_test(values[2]);

  BandwidthResult res;
  run_measure_bandwidth(mrb, bytes, iterations, want_ts, &res);

  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "bytes", mrb_int_value(mrb, (mrb_int)(res.bytes > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : res.bytes)));
  hset(mrb, h, "transferred_bytes",
       mrb_int_value(mrb, (mrb_int)(res.transferred > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : res.transferred)));
  hset(mrb, h, "iterations", mrb_fixnum_value((mrb_int)res.iterations));
  hset(mrb, h, "time_us", mrb_float_value(mrb, (mrb_float)(res.median_ns / 1000.0)));
  hset(mrb, h, "bandwidth_gb_s", float_or_nil(mrb, res.bw_gb_s, res.bw_ok));
  hset(mrb, h, "clock", sym(mrb, res.used_gpu ? "gpu" : "cpu"));
  return h;
}

/* GPU.measured_bandwidth -> Float (GB/s) or nil */
static mrb_value gpu_s_measured_bandwidth(mrb_state *mrb, mrb_value self) {
  return P.bw_valid ? float_or_nil(mrb, P.bw_gb_s, 1) : mrb_nil_value();
}

/* ---- Counters Ruby Hash helper ---- */

static mrb_value counters_hash(mrb_state *mrb, int supported, const char *reason,
                               const ProfCounterInfo *list, uint32_t count) {
  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "supported", mrb_bool_value(supported ? TRUE : FALSE));
  hset(mrb, h, "extension", mrb_str_new_lit(mrb, "VK_KHR_performance_query"));
  hset(mrb, h, "sampling", mrb_false_value());
  hset(mrb, h, "reason", reason ? mrb_str_new_cstr(mrb, reason) : mrb_nil_value());
  hset(mrb, h, "count", mrb_fixnum_value((mrb_int)count));
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (uint32_t i = 0; i < count; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value ch = mrb_hash_new(mrb);
    hset(mrb, ch, "index", mrb_fixnum_value((mrb_int)list[i].index));
    hset(mrb, ch, "name", mrb_str_new_cstr(mrb, list[i].name ? list[i].name : ""));
    hset(mrb, ch, "category", mrb_str_new_cstr(mrb, list[i].category ? list[i].category : ""));
    hset(mrb, ch, "description", mrb_str_new_cstr(mrb, list[i].description ? list[i].description : ""));
    hset(mrb, ch, "unit", sym(mrb, list[i].unit ? list[i].unit : "unknown"));
    hset(mrb, ch, "scope", sym(mrb, list[i].scope ? list[i].scope : "unknown"));
    hset(mrb, ch, "storage", sym(mrb, list[i].storage ? list[i].storage : "unknown"));
    mrb_ary_push(mrb, ary, ch);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, h, "counters", ary);
  return h;
}

/* GPU.counters -> Hash describing VK_KHR_performance_query availability. */
static mrb_value gpu_s_counters(mrb_state *mrb, mrb_value self) {
  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
  ensure_counters_queried();
  return counters_hash(mrb, P.counters_supported, P.counters_reason, P.counters, P.ncounters);
}

/* ---- GPU.profile ---- */

static void ensure_query_pool(mrb_state *mrb) {
  if (P.pool != VK_NULL_HANDLE) return;
  VkQueryPoolCreateInfo qi = {
    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
    .queryType = VK_QUERY_TYPE_TIMESTAMP,
    .queryCount = GPU_PROFILE_QUERIES
  };
  VkResult r = vkCreateQueryPool(g_ctx.device, &qi, NULL, &P.pool);
  if (r != VK_SUCCESS) {
    P.pool = VK_NULL_HANDLE;
    gpu_fail_vk(r, "vkCreateQueryPool", "GPU.profile");
    gpu_mrb_raise_last(mrb);
  }
}

/* `opt` is the timestamps: keyword, or undef when it was not given. */
static void profile_open(mrb_state *mrb, mrb_value opt, ProfMark *m) {
  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
  const int given = !mrb_undef_p(opt);
  const int want = given ? mrb_test(opt) : 1;
  m->prev_mrb = P.mrb;
  if (P.depth == 0) {
    const int ts = want && g_ctx.features[GPU_CORE_FEATURE_TIMESTAMP_QUERY];
    if (ts) ensure_query_pool(mrb);
    /* What was recorded before the block runs now, and is not recorded. */
    if (gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);
    log_clear();
    P.asked = want;
    P.timestamps = ts;
    P.mrb = mrb;
    gpu_profiling = 1;
  } else {
    if (given && want != P.asked) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
        "GPU.profile(timestamps: %s) inside a GPU.profile(timestamps: %s) block: a profile "
        "inside another uses the outer one's kind of time",
        want ? "true" : "false", P.asked ? "true" : "false");
    }
    /* The outer profile records this one. */
    if (gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);
    P.mrb = mrb;
  }
  P.depth++;
  m->d0 = P.nd;
  m->b0 = P.nb;
  m->t0 = P.nt;
  m->start = gpu_profile_now();
}

/* Close the block. Returns its profile when `keep`, or NULL (also when there
 * is no memory for it). Never raises. */
static GpuProfile *profile_close(ProfMark *m, int keep) {
  uint64_t end = gpu_profile_now();
  GpuProfile *r = keep ? profile_extract(m, end) : NULL;
  P.mrb = m->prev_mrb;
  if (P.depth > 0 && --P.depth == 0) {
    gpu_profiling = 0;
    P.mrb = NULL;
    log_clear();
  }
  return r;
}

static mrb_value profile_body(mrb_state *mrb, void *data) {
  ProfMark *m = (ProfMark *)data;
  mrb_yield_argv(mrb, m->blk, 0, NULL);
  /* The block's dispatches that still wait run now, so each has its time. */
  if (g_ctx.batch_recording && gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);
  return mrb_nil_value();
}

/* GPU.profile(timestamps: true, bandwidth: false) { ... } -> GPU::Profile
 *
 * Run the block and return what its GPU work did. timestamps: false times
 * dispatches on the CPU side even where the device has timestamp queries.
 * bandwidth: true measures device copy bandwidth before the block starts if
 * no measurement is cached yet. */
static mrb_value gpu_s_profile(mrb_state *mrb, mrb_value self) {
  mrb_sym names[2] = {
    mrb_intern_lit(mrb, "timestamps"),
    mrb_intern_lit(mrb, "bandwidth"),
  };
  mrb_value values[2];
  mrb_kwargs kw = { 2, 0, names, values, NULL };
  mrb_value blk = mrb_nil_value();
  mrb_get_args(mrb, "&:", &blk, &kw);
  if (mrb_nil_p(blk)) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.profile needs a block: GPU.profile { ... }");
  }
  if (!mrb_undef_p(values[1]) && mrb_test(values[1]) && !P.bw_valid) {
    if (P.depth > 0) {
      mrb_raise(mrb, E_ARGUMENT_ERROR,
        "GPU.profile(bandwidth: true) cannot run the bandwidth probe inside another GPU.profile block");
    }
    BandwidthResult br;
    const int want_ts = mrb_undef_p(values[0]) ? 1 : mrb_test(values[0]);
    run_measure_bandwidth(mrb, BW_DEFAULT_BYTES, BW_DEFAULT_ITERS, want_ts, &br);
  }

  ProfMark m;
  memset(&m, 0, sizeof(m));
  m.blk = blk;
  profile_open(mrb, values[0], &m);
  mrb_bool failed = FALSE;
  mrb_value result = mrb_protect_error(mrb, profile_body, &m, &failed);
  GpuProfile *r = profile_close(&m, !failed);
  if (failed) mrb_exc_raise(mrb, result);   /* an exception, or a break */
  if (!r) GPU_RAISE(mrb, GPU_RT_ERROR_OUT_OF_MEMORY, "GPU.profile: out of host memory for the profile");

  struct RClass *cls = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "Profile");
  return mrb_obj_value(mrb_data_object_alloc(mrb, cls, r, &profile_type));
}

/* GPU.profiling? -> true while a GPU.profile block runs. */
static mrb_value gpu_s_profiling(mrb_state *mrb, mrb_value self) {
  return mrb_bool_value(gpu_profiling ? TRUE : FALSE);
}

/* ---- GPU.benchmark ---- */

typedef struct {
  uint32_t n;
  uint32_t warmup;
  int      want_ts;
  int      use_ts;
  mrb_value blk;
  uint64_t *cpu_ns;
  uint64_t *gpu_ns;
  uint32_t  gpu_count;
} BenchCtx;

static mrb_value bench_body(mrb_state *mrb, void *data) {
  BenchCtx *bc = (BenchCtx *)data;
  for (uint32_t i = 0; i < bc->warmup; i++) {
    mrb_yield_argv(mrb, bc->blk, 0, NULL);
    if (g_ctx.batch_recording && gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);
  }
  for (uint32_t i = 0; i < bc->n; i++) {
    log_clear();
    P.asked = bc->want_ts;
    P.timestamps = bc->use_ts;
    P.mrb = mrb;
    P.depth = 1;
    gpu_profiling = 1;

    uint64_t t0 = gpu_profile_now();
    mrb_yield_argv(mrb, bc->blk, 0, NULL);
    if (g_ctx.batch_recording && gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);
    uint64_t t1 = gpu_profile_now();

    gpu_profiling = 0;
    P.depth = 0;
    P.mrb = NULL;
    bc->cpu_ns[i] = t1 > t0 ? t1 - t0 : 0;

    if (bc->use_ts && P.nb > 0) {
      int all_gpu = 1;
      uint64_t sum_gpu = 0;
      for (uint32_t b = 0; b < P.nb; b++) {
        if (!P.b[b].gpu || P.b[b].failed) { all_gpu = 0; break; }
        sum_gpu += P.b[b].gpu_ns;
      }
      if (all_gpu) bc->gpu_ns[bc->gpu_count++] = sum_gpu;
    }
    log_clear();
  }
  return mrb_nil_value();
}

static mrb_value bench_stats_hash(mrb_state *mrb, const uint64_t *samples, uint32_t count) {
  uint64_t min_v = samples[0], max_v = samples[0];
  double sum = 0.0;
  for (uint32_t i = 0; i < count; i++) {
    if (samples[i] < min_v) min_v = samples[i];
    if (samples[i] > max_v) max_v = samples[i];
    sum += (double)samples[i];
  }
  double mean = sum / (double)count;
  double var = 0.0;
  if (count >= 2) {
    double acc = 0.0;
    for (uint32_t i = 0; i < count; i++) {
      double diff = (double)samples[i] - mean;
      acc += diff * diff;
    }
    var = acc / (double)(count - 1); /* sample variance */
  }
  double stddev = sqrt(var);
  double median = median_u64(samples, count);

  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "samples", mrb_fixnum_value((mrb_int)count));
  hset(mrb, h, "mean_us", mrb_float_value(mrb, (mrb_float)(mean / 1000.0)));
  hset(mrb, h, "stddev_us", mrb_float_value(mrb, (mrb_float)(stddev / 1000.0)));
  hset(mrb, h, "min_us", mrb_float_value(mrb, (mrb_float)((double)min_v / 1000.0)));
  hset(mrb, h, "median_us", mrb_float_value(mrb, (mrb_float)(median / 1000.0)));
  hset(mrb, h, "max_us", mrb_float_value(mrb, (mrb_float)((double)max_v / 1000.0)));
  mrb_value times = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (uint32_t i = 0; i < count; i++) {
    mrb_ary_push(mrb, times, us_value(mrb, samples[i]));
  }
  hset(mrb, h, "times_us", times);
  return h;
}

static void catf(mrb_state *mrb, mrb_value s, const char *fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n < 0) return;
  if ((size_t)n >= sizeof(buf)) n = (int)sizeof(buf) - 1;
  mrb_str_cat(mrb, s, buf, (size_t)n);
}

static void cat_bench_line(mrb_state *mrb, mrb_value s, const char *name, mrb_value st) {
  if (!mrb_hash_p(st)) return;
  mrb_value mean = mrb_hash_get(mrb, st, sym(mrb, "mean_us"));
  mrb_value sd   = mrb_hash_get(mrb, st, sym(mrb, "stddev_us"));
  mrb_value mn   = mrb_hash_get(mrb, st, sym(mrb, "min_us"));
  mrb_value med  = mrb_hash_get(mrb, st, sym(mrb, "median_us"));
  mrb_value mx   = mrb_hash_get(mrb, st, sym(mrb, "max_us"));
  if (!mrb_float_p(mean) || !mrb_float_p(sd) || !mrb_float_p(mn) ||
      !mrb_float_p(med) || !mrb_float_p(mx)) {
    return;
  }
  catf(mrb, s, "  %-3s: mean %10.3f us +/- %9.3f us (min %.3f, median %.3f, max %.3f)\n",
       name, (double)mrb_float(mean), (double)mrb_float(sd),
       (double)mrb_float(mn), (double)mrb_float(med), (double)mrb_float(mx));
}

static mrb_value benchmark_to_s(mrb_state *mrb, mrb_value self) {
  mrb_value s = mrb_str_new_capa(mrb, 256);
  mrb_value dev = mrb_hash_get(mrb, self, sym(mrb, "device"));
  mrb_value n = mrb_hash_get(mrb, self, sym(mrb, "n"));
  mrb_value warmup = mrb_hash_get(mrb, self, sym(mrb, "warmup"));
  mrb_value cpu = mrb_hash_get(mrb, self, sym(mrb, "cpu"));
  mrb_value gpu = mrb_hash_get(mrb, self, sym(mrb, "gpu"));
  mrb_str_cat_lit(mrb, s, "GPU.benchmark on ");
  if (mrb_string_p(dev)) mrb_str_cat(mrb, s, RSTRING_PTR(dev), (size_t)RSTRING_LEN(dev));
  else mrb_str_cat_lit(mrb, s, "unknown");
  catf(mrb, s, " (n=%lld, warmup=%lld):\n",
       mrb_integer_p(n) ? (long long)mrb_integer(n) : 0LL,
       mrb_integer_p(warmup) ? (long long)mrb_integer(warmup) : 0LL);
  cat_bench_line(mrb, s, "CPU", cpu);
  if (mrb_hash_p(gpu)) {
    cat_bench_line(mrb, s, "GPU", gpu);
  } else {
    mrb_str_cat_lit(mrb, s, "  GPU: unavailable (no GPU timestamps collected)\n");
  }
  return s;
}

/* GPU.benchmark(n: 100, warmup: 5, timestamps: true) { ... } -> Hash */
static mrb_value gpu_s_benchmark(mrb_state *mrb, mrb_value self) {
  mrb_sym names[3] = {
    mrb_intern_lit(mrb, "n"),
    mrb_intern_lit(mrb, "warmup"),
    mrb_intern_lit(mrb, "timestamps"),
  };
  mrb_value values[3];
  mrb_kwargs kw = { 3, 0, names, values, NULL };
  mrb_value blk = mrb_nil_value();
  mrb_get_args(mrb, "&:", &blk, &kw);
  if (mrb_nil_p(blk)) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.benchmark needs a block: GPU.benchmark { ... }");
  }
  if (gpu_profiling || P.depth > 0) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.benchmark cannot run inside a GPU.profile block");
  }

  uint32_t n = BENCH_DEFAULT_N;
  uint32_t warmup = BENCH_DEFAULT_WARMUP;
  int want_ts = 1;
  if (!mrb_undef_p(values[0])) {
    if (!mrb_integer_p(values[0])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.benchmark: n must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[0]));
    }
    mrb_int nv = mrb_integer(values[0]);
    if (nv < 1 || nv > UINT32_MAX) {
      mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.benchmark: n must be at least 1");
    }
    n = (uint32_t)nv;
  }
  if (!mrb_undef_p(values[1])) {
    if (!mrb_integer_p(values[1])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.benchmark: warmup must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[1]));
    }
    mrb_int wv = mrb_integer(values[1]);
    if (wv < 0 || wv > UINT32_MAX) {
      mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.benchmark: warmup must not be negative");
    }
    warmup = (uint32_t)wv;
  }
  if (!mrb_undef_p(values[2])) want_ts = mrb_test(values[2]);

  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
  const int use_ts = want_ts && g_ctx.features[GPU_CORE_FEATURE_TIMESTAMP_QUERY];
  if (use_ts) ensure_query_pool(mrb);
  if (gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);

  BenchCtx bc;
  memset(&bc, 0, sizeof(bc));
  bc.n = n;
  bc.warmup = warmup;
  bc.want_ts = want_ts;
  bc.use_ts = use_ts;
  bc.blk = blk;
  bc.cpu_ns = calloc(n, sizeof(uint64_t));
  bc.gpu_ns = calloc(n, sizeof(uint64_t));
  if (!bc.cpu_ns || !bc.gpu_ns) {
    free(bc.cpu_ns);
    free(bc.gpu_ns);
    GPU_RAISE(mrb, GPU_RT_ERROR_OUT_OF_MEMORY, "GPU.benchmark: out of host memory");
  }

  mrb_bool failed = FALSE;
  mrb_value err = mrb_protect_error(mrb, bench_body, &bc, &failed);
  gpu_profiling = 0;
  P.depth = 0;
  P.mrb = NULL;
  log_clear();
  if (failed) {
    free(bc.cpu_ns);
    free(bc.gpu_ns);
    mrb_exc_raise(mrb, err);
  }

  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "n", mrb_fixnum_value((mrb_int)bc.n));
  hset(mrb, h, "warmup", mrb_fixnum_value((mrb_int)bc.warmup));
  hset(mrb, h, "device", mrb_str_new_cstr(mrb, gpu_core_device_name()));
  hset(mrb, h, "clock", sym(mrb, bc.gpu_count > 0 ? "gpu" : "cpu"));
  hset(mrb, h, "cpu", bench_stats_hash(mrb, bc.cpu_ns, bc.n));
  hset(mrb, h, "gpu", bc.gpu_count > 0
                        ? bench_stats_hash(mrb, bc.gpu_ns, bc.gpu_count)
                        : mrb_nil_value());
  free(bc.cpu_ns);
  free(bc.gpu_ns);
  mrb_define_singleton_method(mrb, mrb_obj_ptr(h), "to_s", benchmark_to_s, MRB_ARGS_NONE());
  return h;
}

/* ---- Reading a profile ---- */

static const char *const reason_names[GPU_FLUSH_REASON_COUNT] = {
  "sync", "buffer", "descriptor_sets", "push_constants", "eager", "sync_mode", "profile",
  "timestamp_queries", "memory"
};

static const char *reason_name(GpuFlushReason r) {
  return (unsigned)r < GPU_FLUSH_REASON_COUNT ? reason_names[r] : "unknown";
}

static GpuProfile *get_profile(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = (GpuProfile *)mrb_data_get_ptr(mrb, self, &profile_type);
  if (!r) mrb_raise(mrb, E_TYPE_ERROR, "uninitialized GPU::Profile");
  return r;
}

static const char *label_of(const GpuProfile *r, const ProfDispatch *d) {
  return d->label < r->nl ? r->l[d->label] : "unnamed";
}

static const char *source_of(const GpuProfile *r, const ProfDispatch *d) {
  return d->source < r->nsrc ? r->src[d->source] : NULL;
}

/* Host ns since the block started; 0 for anything before it. */
static uint64_t since(const GpuProfile *r, uint64_t t) {
  return t > r->start ? t - r->start : 0;
}

/* #dispatches -> [{label:, source:, batch:, time_us:, clock:, groups:, bytes:,
 *                   bandwidth_gb_s:, bandwidth_ratio:}, ...] */
static mrb_value profile_dispatches(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)r->nd);
  for (uint32_t i = 0; i < r->nd; i++) {
    int ai = mrb_gc_arena_save(mrb);
    const ProfDispatch *d = &r->d[i];
    const int ran = d->batch != NOT_RUN;
    const char *src = source_of(r, d);
    int bw_ok = 0, ratio_ok = 0;
    double bw = dispatch_bw_gb_s(d, &bw_ok);
    double ratio = ratio_to_peak(bw, bw_ok, r, &ratio_ok);

    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "label", mrb_str_new_cstr(mrb, label_of(r, d)));
    hset(mrb, h, "source", src ? mrb_str_new_cstr(mrb, src) : mrb_nil_value());
    hset(mrb, h, "batch", ran ? mrb_fixnum_value((mrb_int)d->batch) : mrb_nil_value());
    hset(mrb, h, "time_us", ran ? us_value(mrb, d->end - d->start) : mrb_nil_value());
    hset(mrb, h, "clock", ran ? sym(mrb, d->gpu ? "gpu" : "cpu") : mrb_nil_value());
    mrb_value g = mrb_ary_new_capa(mrb, 3);
    for (int k = 0; k < 3; k++) mrb_ary_push(mrb, g, mrb_fixnum_value((mrb_int)d->groups[k]));
    hset(mrb, h, "groups", g);
    hset(mrb, h, "bytes", mrb_int_value(mrb, (mrb_int)(d->bytes > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : d->bytes)));
    hset(mrb, h, "bandwidth_gb_s", float_or_nil(mrb, bw, bw_ok));
    hset(mrb, h, "bandwidth_ratio", float_or_nil(mrb, ratio, ratio_ok));
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

/* #fusion_suggestions -> [{start:, count:, labels:, batch:, elements:, bytes:,
 *                          time_us:, source:}, ...] */
static mrb_value profile_fusion_suggestions(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)r->nf);
  for (uint32_t i = 0; i < r->nf; i++) {
    int ai = mrb_gc_arena_save(mrb);
    const FusionRun *fr = &r->f[i];
    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "start", mrb_fixnum_value((mrb_int)fr->start));
    hset(mrb, h, "count", mrb_fixnum_value((mrb_int)fr->count));
    mrb_value labels = mrb_ary_new_capa(mrb, (mrb_int)fr->count);
    for (uint32_t k = 0; k < fr->count; k++) {
      mrb_ary_push(mrb, labels, mrb_str_new_cstr(mrb, label_of(r, &r->d[fr->start + k])));
    }
    hset(mrb, h, "labels", labels);
    hset(mrb, h, "batch", mrb_fixnum_value((mrb_int)fr->batch));
    hset(mrb, h, "elements", mrb_int_value(mrb, (mrb_int)(fr->elements > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : fr->elements)));
    hset(mrb, h, "bytes", fr->bytes
                            ? mrb_int_value(mrb, (mrb_int)(fr->bytes > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : fr->bytes))
                            : mrb_nil_value());
    hset(mrb, h, "time_us", us_value(mrb, fr->time_ns));
    const char *src = source_of(r, &r->d[fr->start]);
    hset(mrb, h, "source", src ? mrb_str_new_cstr(mrb, src) : mrb_nil_value());
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

/* #measured_bandwidth -> Float (GB/s) or nil */
static mrb_value profile_measured_bandwidth(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  return r->bw_valid ? float_or_nil(mrb, r->bw_gb_s, 1) : mrb_nil_value();
}

/* #counters -> Hash describing VK_KHR_performance_query status & metadata */
static mrb_value profile_counters(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  return counters_hash(mrb, r->counters_supported, r->counters_reason, r->counters, r->ncounters);
}

/* #waits -> [{reason:, batch:, dispatches:, time_us:, gpu_us:}, ...] */
static mrb_value profile_waits(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)r->nb);
  for (uint32_t i = 0; i < r->nb; i++) {
    int ai = mrb_gc_arena_save(mrb);
    const ProfBatch *b = &r->b[i];
    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "reason", sym(mrb, reason_name(b->reason)));
    hset(mrb, h, "batch", mrb_fixnum_value((mrb_int)i));
    hset(mrb, h, "dispatches", mrb_fixnum_value((mrb_int)b->dispatches));
    hset(mrb, h, "time_us", us_value(mrb, b->end - b->start));
    hset(mrb, h, "gpu_us", b->gpu ? us_value(mrb, b->gpu_ns) : mrb_nil_value());
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

/* #transfers -> [{bytes:, time_us:}, ...]: one for each mapping. */
static mrb_value profile_transfers(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)r->nt);
  for (uint32_t i = 0; i < r->nt; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "bytes", mrb_fixnum_value((mrb_int)r->t[i].bytes));
    hset(mrb, h, "time_us", us_value(mrb, r->t[i].end - r->t[i].start));
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

/* #clock -> :gpu (timestamp queries) or :cpu (shares of each batch's wait) */
static mrb_value profile_clock(mrb_state *mrb, mrb_value self) {
  return sym(mrb, get_profile(mrb, self)->timestamps ? "gpu" : "cpu");
}

/* #time_us -> Float: how long the block took, on the host */
static mrb_value profile_time_us(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  return us_value(mrb, r->end - r->start);
}

/* ---- Text ---- */

/* Microseconds with three decimals, from integer nanoseconds. */
static const char *us(char *out, size_t size, uint64_t ns) {
  snprintf(out, size, "%llu.%03llu", (unsigned long long)(ns / 1000),
           (unsigned long long)(ns % 1000));
  return out;
}

/* What kind of time the dispatches have, in words. */
static const char *clock_words(const GpuProfile *r) {
  if (r->timestamps) return "GPU time from timestamp queries";
  return r->asked ? "CPU-side time: each batch's wait, shared equally by its dispatches "
                    "(this device has no timestamp queries)"
                  : "CPU-side time: each batch's wait, shared equally by its dispatches "
                    "(timestamps: false)";
}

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

#define LABEL_MAX 40

/* #table (and #to_s) -> String */
static mrb_value profile_table(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value s = mrb_str_new_capa(mrb, 1536);
  char t1[32], t2[32], t3[32], bws[32], pks[32], srcbuf[48];

  uint64_t bytes = 0, transfer_ns = 0;
  for (uint32_t i = 0; i < r->nt; i++) {
    bytes += r->t[i].bytes;
    transfer_ns += r->t[i].end - r->t[i].start;
  }
  catf(mrb, s, "GPU.profile on %s: %s us, %u dispatch%s, %u wait%s, %u transfer%s\n",
       r->device, us(t1, sizeof(t1), r->end - r->start),
       (unsigned)r->nd, r->nd == 1 ? "" : "es", (unsigned)r->nb, r->nb == 1 ? "" : "s",
       (unsigned)r->nt, r->nt == 1 ? "" : "s");
  catf(mrb, s, "dispatch time: %s\n", clock_words(r));
  if (r->bw_valid && r->bw_gb_s > 0.0) {
    catf(mrb, s, "device bandwidth: %.3f GB/s (measured copy, %s clock)\n",
         r->bw_gb_s, r->bw_gpu ? "gpu" : "cpu");
  } else {
    mrb_str_cat_lit(mrb, s, "device bandwidth: not measured (call GPU.measure_bandwidth)\n");
  }

  /* Dispatches by label, in the order the labels first ran. */
  size_t nalloc = r->nl ? r->nl : 1;
  uint32_t *count = calloc(nalloc, sizeof(uint32_t));
  uint64_t *ns = calloc(nalloc, sizeof(uint64_t));
  uint64_t *lbytes = calloc(nalloc, sizeof(uint64_t));
  uint32_t *order = calloc(nalloc, sizeof(uint32_t));
  uint32_t *first_src = malloc(nalloc * sizeof(uint32_t));
  uint32_t *extra_src = calloc(nalloc, sizeof(uint32_t));
  if (!count || !ns || !lbytes || !order || !first_src || !extra_src) {
    free(count); free(ns); free(lbytes); free(order); free(first_src); free(extra_src);
    GPU_RAISE(mrb, GPU_RT_ERROR_OUT_OF_MEMORY, "GPU::Profile#table: out of host memory");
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
  catf(mrb, s, "\n%-*s %6s %14s %14s %7s %12s %10s %7s  %s\n",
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
    catf(mrb, s, "%-*.*s %6u %14s %14s %5u.%u%% %12llu %10s %7s  %s\n",
         width, LABEL_MAX, r->l[l], (unsigned)count[l],
         us(t1, sizeof(t1), ns[l]), us(t2, sizeof(t2), count[l] ? ns[l] / count[l] : 0),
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
  catf(mrb, s, "%-*s %6u %14s %14s %7s %12llu %10s %7s\n",
       width, "total", (unsigned)r->nd, us(t1, sizeof(t1), total), "", "",
       (unsigned long long)total_bytes, bws, pks);
  free(count); free(ns); free(lbytes); free(order); free(first_src); free(extra_src);

  /* Waits by reason, in the order the reasons first came. */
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
  catf(mrb, s, "\n%-*s %6s %14s %14s %11s\n", wwidth, "wait", "count", "time (us)",
       "GPU busy (us)", "dispatches");
  for (uint32_t k = 0; k < nreasons; k++) {
    GpuFlushReason w = worder[k];
    catf(mrb, s, "%-*s %6u %14s %14s %11u\n", wwidth, reason_name(w), (unsigned)wcount[w],
         us(t1, sizeof(t1), wns[w]), wany_gpu[w] ? us(t2, sizeof(t2), wgpu[w]) : "-",
         (unsigned)wdisp[w]);
  }
  catf(mrb, s, "%-*s %6u %14s %14s %11u\n", wwidth, "total", (unsigned)r->nb,
       us(t1, sizeof(t1), all_ns), any_gpu ? us(t2, sizeof(t2), all_gpu) : "-",
       (unsigned)all_disp);

  catf(mrb, s, "\n%-*s %6s %14s %14s\n", wwidth, "transfers", "count", "bytes", "time (us)");
  catf(mrb, s, "%-*s %6u %14llu %14s\n", wwidth, "mapped buffers", (unsigned)r->nt,
       (unsigned long long)bytes, us(t3, sizeof(t3), transfer_ns));

  if (r->nf > 0) {
    mrb_str_cat_lit(mrb, s, "\nfusion suggestions (GPU.fuse):\n");
    for (uint32_t i = 0; i < r->nf; i++) {
      const FusionRun *fr = &r->f[i];
      catf(mrb, s, "  batch %u: %u dispatches (", (unsigned)fr->batch, (unsigned)fr->count);
      for (uint32_t k = 0; k < fr->count; k++) {
        if (k > 0) mrb_str_cat_lit(mrb, s, ", ");
        mrb_str_cat_cstr(mrb, s, label_of(r, &r->d[fr->start + k]));
      }
      catf(mrb, s, "), %llu elements, %s us",
           (unsigned long long)fr->elements, us(t1, sizeof(t1), fr->time_ns));
      const char *src = source_of(r, &r->d[fr->start]);
      if (src) {
        mrb_str_cat_lit(mrb, s, " [");
        mrb_str_cat_cstr(mrb, s, src);
        mrb_str_cat_lit(mrb, s, "]");
      }
      mrb_str_cat_lit(mrb, s, "\n");
    }
  }

  mrb_str_cat_lit(mrb, s, "\nhardware counters: VK_KHR_performance_query ");
  if (r->counters_supported) {
    catf(mrb, s, "available (%u counters; sampling not enabled)\n", (unsigned)r->ncounters);
  } else {
    mrb_str_cat_lit(mrb, s, "not supported");
    if (r->counters_reason) {
      mrb_str_cat_lit(mrb, s, " (");
      mrb_str_cat_cstr(mrb, s, r->counters_reason);
      mrb_str_cat_lit(mrb, s, ")");
    }
    mrb_str_cat_lit(mrb, s, "\n");
  }

  if (not_run) {
    catf(mrb, s, "\n%u dispatches did not run inside the profile, and have no time.\n",
         (unsigned)not_run);
  }
  if (cpu_in_gpu) {
    catf(mrb, s, "\n%u dispatches have CPU-side time: their batch has no usable timestamps.\n",
         (unsigned)cpu_in_gpu);
  }
  if (r->lost) {
    catf(mrb, s, "\n%llu events were not recorded: out of host memory.\n",
         (unsigned long long)r->lost);
  }
  return s;
}

/* ---- Chrome trace JSON ----
 *
 * The Trace Event Format's object form: {"traceEvents": [...]}. Every event
 * has ph, pid, tid and ts; the slices are complete events ("X") with dur.
 * Times are microseconds from the start of the block, with three decimals.
 * One process, three threads:
 *
 *   tid 1  host   the block (GPU.profile), the recording of each dispatch
 *                 ("record <label>") and each transfer ("map")
 *   tid 2  wait   each wait for a batch ("wait (<reason>)")
 *   tid 3  GPU    each dispatch, named by its label
 */

enum { TID_HOST = 1, TID_WAIT = 2, TID_GPU = 3 };

static void json_str(mrb_state *mrb, mrb_value s, const char *prefix, const char *str) {
  mrb_str_cat_lit(mrb, s, "\"");
  if (prefix) mrb_str_cat_cstr(mrb, s, prefix);
  for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
    char esc[8];
    if (*p == '"' || *p == '\\') {
      esc[0] = '\\'; esc[1] = (char)*p;
      mrb_str_cat(mrb, s, esc, 2);
    } else if (*p < 0x20) {
      snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
      mrb_str_cat_cstr(mrb, s, esc);
    } else {
      mrb_str_cat(mrb, s, (const char *)p, 1);
    }
  }
  mrb_str_cat_lit(mrb, s, "\"");
}

static void json_str_or_null(mrb_state *mrb, mrb_value s, const char *str) {
  if (str) json_str(mrb, s, NULL, str);
  else mrb_str_cat_lit(mrb, s, "null");
}

static void json_float_or_null(mrb_state *mrb, mrb_value s, double v, int ok, const char *fmt) {
  if (ok && isfinite(v)) catf(mrb, s, fmt, v);
  else mrb_str_cat_lit(mrb, s, "null");
}

/* A metadata event ("M"): a name for the process or a thread, or a thread's
 * place in the list. `value` is a string, or NULL for the number. The first
 * event of the trace, so it has no comma before it when `first`. */
static void meta(mrb_state *mrb, mrb_value s, int first, const char *what, int tid,
                 const char *key, const char *value, int number) {
  catf(mrb, s, "%s{\"name\":\"%s\",\"ph\":\"M\",\"pid\":1,\"tid\":%d,\"ts\":0,\"args\":{\"%s\":",
       first ? "" : ",\n", what, tid, key);
  if (value) json_str(mrb, s, NULL, value);
  else catf(mrb, s, "%d", number);
  mrb_str_cat_lit(mrb, s, "}}");
}

/* A complete event ("X"), up to "args":. The caller adds the args object
 * and the closing brace. */
static void slice(mrb_state *mrb, mrb_value s, const GpuProfile *r, const char *prefix,
                  const char *name, const char *cat, int tid, uint64_t start, uint64_t end) {
  char t1[32], t2[32];
  uint64_t ts = since(r, start), te = since(r, end);
  mrb_str_cat_lit(mrb, s, ",\n{\"name\":");
  json_str(mrb, s, prefix, name);
  catf(mrb, s, ",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"ts\":%s,\"dur\":%s,\"args\":",
       cat, tid, us(t1, sizeof(t1), ts), us(t2, sizeof(t2), te > ts ? te - ts : 0));
}

static uint32_t fusion_group_of(const GpuProfile *r, uint32_t idx) {
  for (uint32_t i = 0; i < r->nf; i++) {
    if (idx >= r->f[i].start && idx < r->f[i].start + r->f[i].count) return i;
  }
  return NOT_RUN;
}

static mrb_value trace_string(mrb_state *mrb, const GpuProfile *r) {
  char t1[32];
  mrb_value s = mrb_str_new_capa(mrb, 1536 + (size_t)(2 * r->nd + r->nb + r->nt) * 260);
  mrb_str_cat_lit(mrb, s, "{\"traceEvents\":[\n");

  char pname[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 32];
  snprintf(pname, sizeof(pname), "GPU.profile on %s", r->device);
  meta(mrb, s, 1, "process_name", TID_HOST, "name", pname, 0);
  meta(mrb, s, 0, "thread_name", TID_HOST, "name", "host", 0);
  meta(mrb, s, 0, "thread_name", TID_WAIT, "name", "wait", 0);
  meta(mrb, s, 0, "thread_name", TID_GPU, "name",
       r->timestamps ? "GPU (timestamp queries)" : "GPU (CPU-side time: shares of each wait)", 0);
  for (int tid = TID_HOST; tid <= TID_GPU; tid++) {
    meta(mrb, s, 0, "thread_sort_index", tid, "sort_index", NULL, tid);
  }

  /* The block, around everything the host did. */
  slice(mrb, s, r, NULL, "GPU.profile", "profile", TID_HOST, r->start, r->end);
  catf(mrb, s, "{\"dispatches\":%u,\"waits\":%u,\"transfers\":%u,\"clock\":\"%s\",\"fusion_suggestions\":%u}}",
       (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, r->timestamps ? "gpu" : "cpu",
       (unsigned)r->nf);

  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    const char *src = source_of(r, d);
    slice(mrb, s, r, "record ", label_of(r, d), "record", TID_HOST, d->record_start, d->record_end);
    if (d->batch == NOT_RUN) mrb_str_cat_lit(mrb, s, "{\"batch\":null");
    else catf(mrb, s, "{\"batch\":%u", (unsigned)d->batch);
    mrb_str_cat_lit(mrb, s, ",\"source\":");
    json_str_or_null(mrb, s, src);
    catf(mrb, s, ",\"bytes\":%llu}}", (unsigned long long)d->bytes);
  }
  for (uint32_t i = 0; i < r->nt; i++) {
    slice(mrb, s, r, NULL, "map", "transfer", TID_HOST, r->t[i].start, r->t[i].end);
    catf(mrb, s, "{\"bytes\":%llu}}", (unsigned long long)r->t[i].bytes);
  }
  for (uint32_t i = 0; i < r->nb; i++) {
    const ProfBatch *b = &r->b[i];
    char name[48];
    snprintf(name, sizeof(name), "wait (%s)", reason_name(b->reason));
    slice(mrb, s, r, NULL, name, "wait", TID_WAIT, b->start, b->end);
    catf(mrb, s, "{\"reason\":\"%s\",\"batch\":%u,\"dispatches\":%u,\"gpu_us\":%s%s}}",
         reason_name(b->reason), (unsigned)i, (unsigned)b->dispatches,
         b->gpu ? us(t1, sizeof(t1), b->gpu_ns) : "null", b->failed ? ",\"failed\":true" : "");
  }
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    if (d->batch == NOT_RUN) continue;
    int bw_ok = 0, ratio_ok = 0;
    double bw = dispatch_bw_gb_s(d, &bw_ok);
    double ratio = ratio_to_peak(bw, bw_ok, r, &ratio_ok);
    uint32_t fg = fusion_group_of(r, i);
    slice(mrb, s, r, NULL, label_of(r, d), "dispatch", TID_GPU, d->start, d->end);
    catf(mrb, s, "{\"batch\":%u,\"groups\":[%u,%u,%u],\"clock\":\"%s\",\"source\":",
         (unsigned)d->batch, (unsigned)d->groups[0], (unsigned)d->groups[1],
         (unsigned)d->groups[2], d->gpu ? "gpu" : "cpu");
    json_str_or_null(mrb, s, source_of(r, d));
    catf(mrb, s, ",\"bytes\":%llu,\"bandwidth_gb_s\":", (unsigned long long)d->bytes);
    json_float_or_null(mrb, s, bw, bw_ok, "%.6f");
    mrb_str_cat_lit(mrb, s, ",\"bandwidth_ratio\":");
    json_float_or_null(mrb, s, ratio, ratio_ok, "%.6f");
    if (fg != NOT_RUN) catf(mrb, s, ",\"fusion_group\":%u", (unsigned)fg);
    mrb_str_cat_lit(mrb, s, "}}");
  }

  mrb_str_cat_lit(mrb, s, "\n],\"displayTimeUnit\":\"ns\",\"otherData\":{\"device\":");
  json_str(mrb, s, NULL, r->device);
  mrb_str_cat_lit(mrb, s, ",\"clock\":");
  json_str(mrb, s, NULL, clock_words(r));
  mrb_str_cat_lit(mrb, s, ",\"timestamp_period_ns\":");
  json_float_or_null(mrb, s, (double)r->period, isfinite((double)r->period), "%.6f");
  catf(mrb, s, ",\"timestamp_valid_bits\":%u,\"measured_bandwidth_gb_s\":",
       (unsigned)r->valid_bits);
  json_float_or_null(mrb, s, r->bw_gb_s, r->bw_valid, "%.6f");
  mrb_str_cat_lit(mrb, s, ",\"measured_bandwidth_clock\":");
  json_str_or_null(mrb, s, r->bw_valid ? (r->bw_gpu ? "gpu" : "cpu") : NULL);

  mrb_str_cat_lit(mrb, s, ",\"fusion_suggestions\":[");
  for (uint32_t i = 0; i < r->nf; i++) {
    const FusionRun *fr = &r->f[i];
    if (i > 0) mrb_str_cat_lit(mrb, s, ",");
    catf(mrb, s, "{\"start\":%u,\"count\":%u,\"labels\":[",
         (unsigned)fr->start, (unsigned)fr->count);
    for (uint32_t k = 0; k < fr->count; k++) {
      if (k > 0) mrb_str_cat_lit(mrb, s, ",");
      json_str(mrb, s, NULL, label_of(r, &r->d[fr->start + k]));
    }
    catf(mrb, s, "],\"batch\":%u,\"elements\":%llu,\"bytes\":",
         (unsigned)fr->batch, (unsigned long long)fr->elements);
    if (fr->bytes) catf(mrb, s, "%llu", (unsigned long long)fr->bytes);
    else mrb_str_cat_lit(mrb, s, "null");
    catf(mrb, s, ",\"time_us\":%s,\"source\":", us(t1, sizeof(t1), fr->time_ns));
    json_str_or_null(mrb, s, source_of(r, &r->d[fr->start]));
    mrb_str_cat_lit(mrb, s, "}");
  }

  mrb_str_cat_lit(mrb, s, "],\"performance_counters\":{\"supported\":");
  mrb_str_cat_cstr(mrb, s, r->counters_supported ? "true" : "false");
  mrb_str_cat_lit(mrb, s, ",\"extension\":\"VK_KHR_performance_query\",\"sampling\":false,\"reason\":");
  json_str_or_null(mrb, s, r->counters_reason);
  catf(mrb, s, ",\"count\":%u", (unsigned)r->ncounters);
  if (r->counters_supported && r->ncounters > 0) {
    mrb_str_cat_lit(mrb, s, ",\"counters\":[");
    for (uint32_t i = 0; i < r->ncounters; i++) {
      if (i > 0) mrb_str_cat_lit(mrb, s, ",");
      catf(mrb, s, "{\"index\":%u,\"name\":", (unsigned)r->counters[i].index);
      json_str_or_null(mrb, s, r->counters[i].name);
      mrb_str_cat_lit(mrb, s, ",\"category\":");
      json_str_or_null(mrb, s, r->counters[i].category);
      mrb_str_cat_lit(mrb, s, ",\"unit\":");
      json_str_or_null(mrb, s, r->counters[i].unit);
      mrb_str_cat_lit(mrb, s, ",\"scope\":");
      json_str_or_null(mrb, s, r->counters[i].scope);
      mrb_str_cat_lit(mrb, s, ",\"storage\":");
      json_str_or_null(mrb, s, r->counters[i].storage);
      mrb_str_cat_lit(mrb, s, "}");
    }
    mrb_str_cat_lit(mrb, s, "]");
  }
  mrb_str_cat_lit(mrb, s, "}}}\n");
  return s;
}

/* #trace -> String: the Chrome trace JSON */
static mrb_value profile_trace(mrb_state *mrb, mrb_value self) {
  return trace_string(mrb, get_profile(mrb, self));
}

/* #write_trace(path) -> path. Write the Chrome trace JSON to a file, which
 * ui.perfetto.dev and chrome://tracing open. */
static mrb_value profile_write_trace(mrb_state *mrb, mrb_value self) {
  mrb_value path;
  mrb_get_args(mrb, "S", &path);
  GpuProfile *r = get_profile(mrb, self);
  const char *p = mrb_string_value_cstr(mrb, &path);
  mrb_value json = trace_string(mrb, r);
  char what[512];
  snprintf(what, sizeof(what), "GPU::Profile#write_trace(%.400s)", p);
  FILE *f = fopen(p, "wb");
  if (!f) mrb_sys_fail(mrb, what);
  size_t n = (size_t)RSTRING_LEN(json);
  int ok = fwrite(RSTRING_PTR(json), 1, n, f) == n;
  int saved = errno;
  if (fclose(f) != 0 && ok) {
    ok = 0;
    saved = errno;
  }
  if (!ok) {
    errno = saved;
    mrb_sys_fail(mrb, what);
  }
  return path;
}

static mrb_value profile_inspect(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = (GpuProfile *)mrb_data_get_ptr(mrb, self, &profile_type);
  if (!r) return mrb_str_new_lit(mrb, "#<GPU::Profile>");
  char buf[192];
  snprintf(buf, sizeof(buf),
           "#<GPU::Profile %u dispatches, %u waits, %u transfers, %u fusion suggestions, clock: %s>",
           (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, (unsigned)r->nf,
           r->timestamps ? "gpu" : "cpu");
  return mrb_str_new_cstr(mrb, buf);
}

void gpu_profile_define(mrb_state *mrb, struct RClass *gpu) {
  gpu_core_set_profiler(&profiler_hooks);
  mrb_define_module_function(mrb, gpu, "profile", gpu_s_profile,
                             MRB_ARGS_KEY(2, 0) | MRB_ARGS_BLOCK());
  mrb_define_module_function(mrb, gpu, "profiling?", gpu_s_profiling, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "benchmark", gpu_s_benchmark,
                             MRB_ARGS_KEY(3, 0) | MRB_ARGS_BLOCK());
  mrb_define_module_function(mrb, gpu, "measure_bandwidth", gpu_s_measure_bandwidth,
                             MRB_ARGS_KEY(3, 0));
  mrb_define_module_function(mrb, gpu, "measured_bandwidth", gpu_s_measured_bandwidth,
                             MRB_ARGS_NONE());
  mrb_define_module_function(mrb, gpu, "counters", gpu_s_counters, MRB_ARGS_NONE());

  struct RClass *c = mrb_define_class_under(mrb, gpu, "Profile", mrb->object_class);
  MRB_SET_INSTANCE_TT(c, MRB_TT_CDATA);
  mrb_undef_class_method(mrb, c, "new");
  mrb_define_method(mrb, c, "dispatches",         profile_dispatches,         MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "fusion_suggestions", profile_fusion_suggestions, MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "measured_bandwidth", profile_measured_bandwidth, MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "counters",           profile_counters,           MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "waits",              profile_waits,              MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "transfers",          profile_transfers,          MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "clock",              profile_clock,              MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "time_us",            profile_time_us,            MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "table",              profile_table,              MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "to_s",               profile_table,              MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "trace",              profile_trace,              MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "write_trace",        profile_write_trace,        MRB_ARGS_REQ(1));
  mrb_define_method(mrb, c, "inspect",            profile_inspect,            MRB_ARGS_NONE());
}
