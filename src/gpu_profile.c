/* gpu_profile.c -- GPU.profile: where the time of a block goes.
 *
 *   prof = GPU.profile { (a * 2 + 1 - 3 + 4).to_a }
 *   puts prof.table                    # a text table
 *   prof.write_trace("trace.json")     # Chrome trace JSON, for ui.perfetto.dev
 *
 * While the block runs, three kinds of event are recorded:
 *
 *  - a dispatch: its label, the batch it ran in, and its time;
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
#include <mruby/error.h>
#include <mruby/hash.h>
#include <mruby/string.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* gpu_profiling is the core's (gpu_vulkan.c): the profiler sets it while a
 * GPU.profile block runs. */

#define NOT_RUN UINT32_MAX

/* ---- The log ----
 *
 * Every profile block that is running records into one log. A block
 * remembers where the log stood when it started and copies out what came
 * after when it ends; the outermost block clears the log. */

typedef struct {
  uint32_t label;          /* index into the labels; NOT_RUN if it was lost */
  uint32_t batch;          /* index of the batch it ran in; NOT_RUN until then */
  uint32_t query;          /* the timestamp written after it; 0 = none */
  uint32_t groups[3];
  uint64_t record_start;   /* host ns: while gpu_rt_dispatch recorded it */
  uint64_t record_end;
  uint64_t start, end;     /* host-axis ns, once its batch has run */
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

static struct {
  int depth;               /* profile blocks running */
  int asked;               /* the outermost block did not say timestamps: false */
  int timestamps;          /* and the device has them */
  int batch_queries;       /* the batch being recorded writes timestamps */
  uint32_t batch_first;    /* its first dispatch in the log */
  uint64_t gpu_end;        /* where the last batch ended on the GPU track */
  VkQueryPool pool;
  ProfDispatch *d; uint32_t nd, cd;
  ProfBatch    *b; uint32_t nb, cb;
  ProfTransfer *t; uint32_t nt, ct;
  char        **l; uint32_t nl, cl;   /* labels, in the order they first came */
  uint64_t lost;           /* events not recorded for want of memory */
  uint64_t ts[GPU_PROFILE_QUERIES];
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
  free(P.d); free(P.b); free(P.t); free(P.l);
  P.d = NULL; P.b = NULL; P.t = NULL; P.l = NULL;
  P.nd = P.cd = P.nb = P.cb = P.nt = P.ct = P.nl = P.cl = 0;
  P.lost = 0;
  P.batch_first = 0;
  P.batch_queries = 0;
  P.gpu_end = 0;
}

static uint32_t intern_label(const char *s) {
  if (!s) s = "unnamed";
  for (uint32_t i = 0; i < P.nl; i++) {
    if (strcmp(P.l[i], s) == 0) return i;
  }
  if (!ROOM(P.l, P.nl, P.cl)) return NOT_RUN;
  size_t n = strlen(s) + 1;
  char *copy = malloc(n);
  if (!copy) return NOT_RUN;
  memcpy(copy, s, n);
  P.l[P.nl] = copy;
  return P.nl++;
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
  d->batch = NOT_RUN;
  d->query = query;
  d->groups[0] = group_x;
  d->groups[1] = group_y;
  d->groups[2] = group_z;
  d->record_start = record_start;
  d->record_end = gpu_profile_now();
}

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
  P_test.active = 0;
  P_test.count = 0;
  P.depth = 0;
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

/* ---- A finished profile (GPU::Profile) ----
 *
 * Its own copy of its part of the log, so it outlives the log, the device and
 * other profiles. */

typedef struct {
  ProfDispatch *d; uint32_t nd;
  ProfBatch    *b; uint32_t nb;
  ProfTransfer *t; uint32_t nt;
  char        **l; uint32_t nl;
  uint64_t start, end;     /* host ns: the block */
  int timestamps;          /* the profile used timestamp queries */
  int asked;               /* it did not say timestamps: false */
  float period;            /* timestampPeriod, ns per tick */
  uint32_t valid_bits;
  uint64_t lost;
  char device[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} GpuProfile;

static void profile_free(mrb_state *mrb, void *p) {
  (void)mrb;
  GpuProfile *r = (GpuProfile *)p;
  if (!r) return;
  for (uint32_t i = 0; i < r->nl; i++) free(r->l[i]);
  free(r->l);
  free(r->d);
  free(r->b);
  free(r->t);
  free(r);
}

static const struct mrb_data_type profile_type = { "GPU::Profile", profile_free };

typedef struct {
  uint32_t d0, b0, t0;     /* where the log stood when the block started */
  uint64_t start;
  mrb_value blk;
} ProfMark;

static void *copy_of(const void *src, size_t n, size_t elem) {
  void *p = malloc(n ? n * elem : 1);
  if (p && n) memcpy(p, src, n * elem);
  return p;
}

static GpuProfile *profile_extract(const ProfMark *m, uint64_t end) {
  GpuProfile *r = calloc(1, sizeof(*r));
  if (!r) return NULL;
  r->nd = P.nd - m->d0;
  r->nb = P.nb - m->b0;
  r->nt = P.nt - m->t0;
  r->d = copy_of(P.d + m->d0, r->nd, sizeof(ProfDispatch));
  r->b = copy_of(P.b + m->b0, r->nb, sizeof(ProfBatch));
  r->t = copy_of(P.t + m->t0, r->nt, sizeof(ProfTransfer));
  r->l = calloc(P.nl ? P.nl : 1, sizeof(char *));
  if (!r->d || !r->b || !r->t || !r->l) {
    profile_free(NULL, r);
    return NULL;
  }
  for (uint32_t i = 0; i < P.nl; i++) {
    size_t n = strlen(P.l[i]) + 1;
    r->l[i] = malloc(n);
    if (!r->l[i]) {
      r->nl = i;
      profile_free(NULL, r);
      return NULL;
    }
    memcpy(r->l[i], P.l[i], n);
  }
  r->nl = P.nl;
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
  snprintf(r->device, sizeof(r->device), "%s", gpu_core_device_name());
  return r;
}

/* ---- GPU.profile ---- */

/* `opt` is the timestamps: keyword, or undef when it was not given. */
static void profile_open(mrb_state *mrb, mrb_value opt, ProfMark *m) {
  if (gpu_core_start() != 0) gpu_mrb_raise_last(mrb);
  const int given = !mrb_undef_p(opt);
  const int want = given ? mrb_test(opt) : 1;
  if (P.depth == 0) {
    const int ts = want && g_ctx.features[GPU_CORE_FEATURE_TIMESTAMP_QUERY];
    if (ts && P.pool == VK_NULL_HANDLE) {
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
    /* What was recorded before the block runs now, and is not recorded. */
    if (gpu_flush(GPU_FLUSH_PROFILE) != 0) gpu_mrb_raise_last(mrb);
    log_clear();
    P.asked = want;
    P.timestamps = ts;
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
  if (P.depth > 0 && --P.depth == 0) {
    gpu_profiling = 0;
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

/* GPU.profile(timestamps: true) { ... } -> GPU::Profile
 *
 * Run the block and return what its GPU work did. timestamps: false times
 * dispatches on the CPU side even where the device has timestamp queries. */
static mrb_value gpu_s_profile(mrb_state *mrb, mrb_value self) {
  mrb_sym names[1];
  mrb_value values[1];
  names[0] = mrb_intern_lit(mrb, "timestamps");
  mrb_kwargs kw;
  kw.num = 1;
  kw.required = 0;
  kw.table = names;
  kw.values = values;
  kw.rest = NULL;
  mrb_value blk = mrb_nil_value();
  mrb_get_args(mrb, "&:", &blk, &kw);
  if (mrb_nil_p(blk)) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "GPU.profile needs a block: GPU.profile { ... }");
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
  /* mrb_data_object_alloc can only fail by raising, and then r leaks: there
   * was no memory anyway. */
  return mrb_obj_value(mrb_data_object_alloc(mrb, cls, r, &profile_type));
}

/* GPU.profiling? -> true while a GPU.profile block runs. */
static mrb_value gpu_s_profiling(mrb_state *mrb, mrb_value self) {
  return mrb_bool_value(gpu_profiling ? TRUE : FALSE);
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

/* Host ns since the block started; 0 for anything before it. */
static uint64_t since(const GpuProfile *r, uint64_t t) {
  return t > r->start ? t - r->start : 0;
}

static mrb_value us_value(mrb_state *mrb, uint64_t ns) {
  return mrb_float_value(mrb, (mrb_float)ns / 1000.0);
}

static mrb_value sym(mrb_state *mrb, const char *name) {
  return mrb_symbol_value(mrb_intern_cstr(mrb, name));
}

static void hset(mrb_state *mrb, mrb_value h, const char *key, mrb_value v) {
  mrb_hash_set(mrb, h, sym(mrb, key), v);
}

/* #dispatches -> [{label:, batch:, time_us:, clock:, groups:}, ...]
 * batch, time_us and clock are nil for a dispatch that did not run inside
 * the profile. clock is :gpu (timestamps) or :cpu (a share of the wait). */
static mrb_value profile_dispatches(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)r->nd);
  for (uint32_t i = 0; i < r->nd; i++) {
    int ai = mrb_gc_arena_save(mrb);
    const ProfDispatch *d = &r->d[i];
    const int ran = d->batch != NOT_RUN;
    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "label", mrb_str_new_cstr(mrb, label_of(r, d)));
    hset(mrb, h, "batch", ran ? mrb_fixnum_value((mrb_int)d->batch) : mrb_nil_value());
    hset(mrb, h, "time_us", ran ? us_value(mrb, d->end - d->start) : mrb_nil_value());
    hset(mrb, h, "clock", ran ? sym(mrb, d->gpu ? "gpu" : "cpu") : mrb_nil_value());
    mrb_value g = mrb_ary_new_capa(mrb, 3);
    for (int k = 0; k < 3; k++) mrb_ary_push(mrb, g, mrb_fixnum_value((mrb_int)d->groups[k]));
    hset(mrb, h, "groups", g);
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

/* #waits -> [{reason:, batch:, dispatches:, time_us:, gpu_us:}, ...]
 * One for each batch that ran inside the profile. gpu_us is the batch's time
 * on the GPU by its timestamps, or nil. */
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

#define LABEL_MAX 40

/* #table -> String */
static mrb_value profile_table(mrb_state *mrb, mrb_value self) {
  GpuProfile *r = get_profile(mrb, self);
  mrb_value s = mrb_str_new_capa(mrb, 1024);
  char t1[32], t2[32], t3[32];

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

  /* Dispatches by label, in the order the labels first ran. */
  uint32_t *count = calloc(r->nl ? r->nl : 1, sizeof(uint32_t));
  uint64_t *ns = calloc(r->nl ? r->nl : 1, sizeof(uint64_t));
  uint32_t *order = calloc(r->nl ? r->nl : 1, sizeof(uint32_t));
  if (!count || !ns || !order) {
    free(count); free(ns); free(order);
    GPU_RAISE(mrb, GPU_RT_ERROR_OUT_OF_MEMORY, "GPU::Profile#table: out of host memory");
  }
  uint32_t nlabels = 0, not_run = 0, cpu_in_gpu = 0;
  uint64_t total = 0;
  int width = 9;
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    uint32_t l = d->label < r->nl ? d->label : 0;
    if (r->nl == 0) continue;
    if (count[l] == 0) {
      order[nlabels++] = l;
      int len = (int)strlen(r->l[l]);
      if (len > width) width = len > LABEL_MAX ? LABEL_MAX : len;
    }
    count[l]++;
    if (d->batch == NOT_RUN) { not_run++; continue; }
    if (r->timestamps && !d->gpu) cpu_in_gpu++;
    ns[l] += d->end - d->start;
    total += d->end - d->start;
  }
  catf(mrb, s, "\n%-*s %6s %14s %14s %7s\n", width, "operation", "count", "time (us)",
       "mean (us)", "share");
  for (uint32_t k = 0; k < nlabels; k++) {
    uint32_t l = order[k];
    uint64_t per_mille = total ? (ns[l] * 1000 + total / 2) / total : 0;
    catf(mrb, s, "%-*.*s %6u %14s %14s %5u.%u%%\n", width, LABEL_MAX, r->l[l], (unsigned)count[l],
         us(t1, sizeof(t1), ns[l]), us(t2, sizeof(t2), count[l] ? ns[l] / count[l] : 0),
         (unsigned)(per_mille / 10), (unsigned)(per_mille % 10));
  }
  catf(mrb, s, "%-*s %6u %14s\n", width, "total", (unsigned)r->nd, us(t1, sizeof(t1), total));
  free(count); free(ns); free(order);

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

static mrb_value trace_string(mrb_state *mrb, const GpuProfile *r) {
  char t1[32];
  mrb_value s = mrb_str_new_capa(mrb, 1024 + (size_t)(2 * r->nd + r->nb + r->nt) * 200);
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
  catf(mrb, s, "{\"dispatches\":%u,\"waits\":%u,\"transfers\":%u,\"clock\":\"%s\"}}",
       (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, r->timestamps ? "gpu" : "cpu");

  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    slice(mrb, s, r, "record ", label_of(r, d), "record", TID_HOST, d->record_start, d->record_end);
    if (d->batch == NOT_RUN) mrb_str_cat_lit(mrb, s, "{\"batch\":null}}");
    else catf(mrb, s, "{\"batch\":%u}}", (unsigned)d->batch);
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
    slice(mrb, s, r, NULL, label_of(r, d), "dispatch", TID_GPU, d->start, d->end);
    catf(mrb, s, "{\"batch\":%u,\"groups\":[%u,%u,%u],\"clock\":\"%s\"}}", (unsigned)d->batch,
         (unsigned)d->groups[0], (unsigned)d->groups[1], (unsigned)d->groups[2],
         d->gpu ? "gpu" : "cpu");
  }

  mrb_str_cat_lit(mrb, s, "\n],\"displayTimeUnit\":\"ns\",\"otherData\":{\"device\":");
  json_str(mrb, s, NULL, r->device);
  mrb_str_cat_lit(mrb, s, ",\"clock\":");
  json_str(mrb, s, NULL, clock_words(r));
  catf(mrb, s, ",\"timestamp_period_ns\":%.6f,\"timestamp_valid_bits\":%u}}\n",
       (double)r->period, (unsigned)r->valid_bits);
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
  char buf[160];
  snprintf(buf, sizeof(buf), "#<GPU::Profile %u dispatches, %u waits, %u transfers, clock: %s>",
           (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, r->timestamps ? "gpu" : "cpu");
  return mrb_str_new_cstr(mrb, buf);
}

void gpu_profile_define(mrb_state *mrb, struct RClass *gpu) {
  gpu_core_set_profiler(&profiler_hooks);
  mrb_define_module_function(mrb, gpu, "profile", gpu_s_profile,
                             MRB_ARGS_KEY(1, 0) | MRB_ARGS_BLOCK());
  mrb_define_module_function(mrb, gpu, "profiling?", gpu_s_profiling, MRB_ARGS_NONE());

  struct RClass *c = mrb_define_class_under(mrb, gpu, "Profile", mrb->object_class);
  MRB_SET_INSTANCE_TT(c, MRB_TT_CDATA);
  mrb_undef_class_method(mrb, c, "new");
  mrb_define_method(mrb, c, "dispatches",  profile_dispatches,  MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "waits",       profile_waits,       MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "transfers",   profile_transfers,   MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "clock",       profile_clock,       MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "time_us",     profile_time_us,     MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "table",       profile_table,       MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "trace",       profile_trace,       MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "write_trace", profile_write_trace, MRB_ARGS_REQ(1));
  mrb_define_method(mrb, c, "inspect",     profile_inspect,     MRB_ARGS_NONE());
}
