/* gpu_profile.c -- mruby binding for GPU.profile, GPU.benchmark, bandwidth
 * probing, and performance-counter inspection over src/core/gpu_profile_core.h.
 *
 * All recording, timestamp math, fusion analysis, bandwidth probing,
 * counter enumeration, table formatting, and Chrome trace export live in
 * src/core/gpu_profile_core.c so mruby, Spinel, and plain C share one
 * implementation. This file handles mruby argument parsing, Ruby source
 * stack inspection, exception propagation, and Ruby Hash/Array/RData
 * construction.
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
#include <mruby/variable.h>
#include <stdio.h>
#include <string.h>

#define BW_DEFAULT_BYTES ((int64_t)4 << 20)
#define BW_DEFAULT_ITERS 10
#define BENCH_DEFAULT_N 100
#define BENCH_DEFAULT_WARMUP 5

/* ---- Ruby source location callback ---- */

static mrb_state *g_prof_mrb = NULL;

static int ends_with(const char *s, const char *suffix) {
  size_t sn = strlen(s), xn = strlen(suffix);
  return sn >= xn && strcmp(s + sn - xn, suffix) == 0;
}

static int is_internal_frame(const char *file) {
  if (!file) return 0;
  if (strcmp(file, "gpu_runtime.rb") == 0 || ends_with(file, "/gpu_runtime.rb")) return 1;
  if (strncmp(file, "mrblib/gpu_", 11) == 0 || strstr(file, "/mrblib/gpu_") != NULL) return 1;
  return 0;
}

static int mrb_capture_source(char *buf, size_t size) {
  mrb_state *mrb = g_prof_mrb;
  if (!mrb || !buf || size == 0) return 0;
  if (!mrb->c || !mrb->c->ci || !mrb->c->cibase || !mrb->c->ciend) return 0;
  ptrdiff_t ciidx = mrb->c->ci - mrb->c->cibase;
  ptrdiff_t cimax = mrb->c->ciend - mrb->c->cibase;
  if (ciidx < 0 || cimax <= 0) return 0;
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
  if (!chosen_file || chosen_line <= 0) return 0;

  int n = snprintf(buf, size, "%s:%d", chosen_file, (int)chosen_line);
  return n > 0;
}

/* ---- Ruby value helpers ---- */

static mrb_value sym(mrb_state *mrb, const char *name) {
  return mrb_symbol_value(mrb_intern_cstr(mrb, name));
}

static void hset(mrb_state *mrb, mrb_value h, const char *key, mrb_value v) {
  mrb_hash_set(mrb, h, sym(mrb, key), v);
}

static mrb_value i64_value(mrb_state *mrb, int64_t v) {
  if (v < 0) return mrb_int_value(mrb, (mrb_int)v);
  return mrb_int_value(mrb, (uint64_t)v > (uint64_t)MRB_INT_MAX ? MRB_INT_MAX : (mrb_int)v);
}

/* ---- GPU::Profile RData ---- */

static void profile_free(mrb_state *mrb, void *p) {
  (void)mrb;
  gpu_core_profile_release((gpu_core_profile *)p);
}

static const struct mrb_data_type profile_type = { "GPU::Profile", profile_free };

static gpu_core_profile *get_profile(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = (gpu_core_profile *)mrb_data_get_ptr(mrb, self, &profile_type);
  if (!r) mrb_raise(mrb, E_TYPE_ERROR, "uninitialized GPU::Profile");
  return r;
}

/* ---- GPU.measure_bandwidth / GPU.measured_bandwidth ---- */

static mrb_value gpu_s_measure_bandwidth(mrb_state *mrb, mrb_value self) {
  (void)self;
  mrb_sym names[3] = {
    mrb_intern_lit(mrb, "bytes"),
    mrb_intern_lit(mrb, "iterations"),
    mrb_intern_lit(mrb, "timestamps"),
  };
  mrb_value values[3];
  mrb_kwargs kw = { 3, 0, names, values, NULL };
  mrb_get_args(mrb, ":", &kw);

  int64_t bytes = BW_DEFAULT_BYTES;
  long iterations = BW_DEFAULT_ITERS;
  long want_ts = 1;
  if (!mrb_undef_p(values[0])) {
    if (!mrb_integer_p(values[0])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.measure_bandwidth: bytes must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[0]));
    }
    bytes = (int64_t)mrb_integer(values[0]);
  }
  if (!mrb_undef_p(values[1])) {
    if (!mrb_integer_p(values[1])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.measure_bandwidth: iterations must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[1]));
    }
    iterations = (long)mrb_integer(values[1]);
  }
  if (!mrb_undef_p(values[2])) want_ts = mrb_test(values[2]) ? 1 : 0;

  if (gpu_core_measure_bandwidth(bytes, iterations, want_ts) != 0) {
    gpu_mrb_raise_last(mrb);
  }

  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "bytes", i64_value(mrb, gpu_core_bw_last_bytes()));
  hset(mrb, h, "transferred_bytes", i64_value(mrb, gpu_core_bw_last_transferred()));
  hset(mrb, h, "iterations", mrb_fixnum_value((mrb_int)gpu_core_bw_last_iterations()));
  hset(mrb, h, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_bw_last_time_us()));
  hset(mrb, h, "bandwidth_gb_s",
       gpu_core_bw_last_valid() ? mrb_float_value(mrb, (mrb_float)gpu_core_bw_last_gb_s())
                                : mrb_nil_value());
  hset(mrb, h, "clock", sym(mrb, gpu_core_bw_last_clock_gpu() ? "gpu" : "cpu"));
  return h;
}

static mrb_value gpu_s_measured_bandwidth(mrb_state *mrb, mrb_value self) {
  (void)self;
  return gpu_core_measured_bandwidth_valid()
           ? mrb_float_value(mrb, (mrb_float)gpu_core_measured_bandwidth())
           : mrb_nil_value();
}

/* ---- GPU.counters ---- */

static mrb_value build_counters_hash(mrb_state *mrb, const gpu_core_profile *p) {
  long supported = p ? gpu_core_profile_counters_supported(p) : gpu_core_counters_supported();
  const char *reason = p ? gpu_core_profile_counters_reason(p) : gpu_core_counters_reason();
  long count = p ? gpu_core_profile_counter_count(p) : gpu_core_counters_count();

  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "supported", mrb_bool_value(supported ? TRUE : FALSE));
  hset(mrb, h, "extension", mrb_str_new_lit(mrb, "VK_KHR_performance_query"));
  hset(mrb, h, "sampling", mrb_false_value());
  hset(mrb, h, "reason", reason ? mrb_str_new_cstr(mrb, reason) : mrb_nil_value());
  hset(mrb, h, "count", mrb_fixnum_value((mrb_int)count));

  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value ch = mrb_hash_new(mrb);
    long idx = p ? gpu_core_profile_counter_index(p, i) : gpu_core_counters_index(i);
    const char *name = p ? gpu_core_profile_counter_name(p, i) : gpu_core_counters_name(i);
    const char *cat = p ? gpu_core_profile_counter_category(p, i) : gpu_core_counters_category(i);
    const char *desc = p ? gpu_core_profile_counter_description(p, i) : gpu_core_counters_description(i);
    const char *unit = p ? gpu_core_profile_counter_unit(p, i) : gpu_core_counters_unit(i);
    const char *scope = p ? gpu_core_profile_counter_scope(p, i) : gpu_core_counters_scope(i);
    const char *storage = p ? gpu_core_profile_counter_storage(p, i) : gpu_core_counters_storage(i);

    hset(mrb, ch, "index", mrb_fixnum_value((mrb_int)idx));
    hset(mrb, ch, "name", mrb_str_new_cstr(mrb, name ? name : ""));
    hset(mrb, ch, "category", mrb_str_new_cstr(mrb, cat ? cat : ""));
    hset(mrb, ch, "description", mrb_str_new_cstr(mrb, desc ? desc : ""));
    hset(mrb, ch, "unit", sym(mrb, unit ? unit : "unknown"));
    hset(mrb, ch, "scope", sym(mrb, scope ? scope : "unknown"));
    hset(mrb, ch, "storage", sym(mrb, storage ? storage : "unknown"));
    mrb_ary_push(mrb, ary, ch);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, h, "counters", ary);
  return h;
}

static mrb_value gpu_s_counters(mrb_state *mrb, mrb_value self) {
  (void)self;
  if (gpu_core_counters_query() != 0) gpu_mrb_raise_last(mrb);
  return build_counters_hash(mrb, NULL);
}

/* ---- GPU.profile ---- */

typedef struct {
  mrb_value blk;
} ProfileCall;

static mrb_value profile_body(mrb_state *mrb, void *data) {
  ProfileCall *pc = (ProfileCall *)data;
  mrb_yield_argv(mrb, pc->blk, 0, NULL);
  if (gpu_core_profile_finish_block() != 0) gpu_mrb_raise_last(mrb);
  return mrb_nil_value();
}

static mrb_value gpu_s_profile(mrb_state *mrb, mrb_value self) {
  (void)self;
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

  const long ts_given = !mrb_undef_p(values[0]);
  const long ts_want = ts_given ? (mrb_test(values[0]) ? 1 : 0) : 1;

  if (!mrb_undef_p(values[1]) && mrb_test(values[1]) && !gpu_core_measured_bandwidth_valid()) {
    if (gpu_core_profile_depth() > 0) {
      mrb_raise(mrb, E_ARGUMENT_ERROR,
        "GPU.profile(bandwidth: true) cannot run the bandwidth probe inside another GPU.profile block");
    }
    if (gpu_core_measure_bandwidth(BW_DEFAULT_BYTES, BW_DEFAULT_ITERS, ts_want) != 0) {
      gpu_mrb_raise_last(mrb);
    }
  }

  mrb_state *prev_mrb = g_prof_mrb;
  g_prof_mrb = mrb;
  if (gpu_core_profile_open(ts_given, ts_want) != 0) {
    g_prof_mrb = prev_mrb;
    gpu_mrb_raise_last(mrb);
  }

  ProfileCall pc = { blk };
  mrb_bool failed = FALSE;
  mrb_value result = mrb_protect_error(mrb, profile_body, &pc, &failed);
  gpu_core_profile *r = gpu_core_profile_close(!failed);
  g_prof_mrb = prev_mrb;

  if (failed) mrb_exc_raise(mrb, result);
  if (!r) gpu_mrb_raise_last(mrb);

  struct RClass *cls = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "Profile");
  return mrb_obj_value(mrb_data_object_alloc(mrb, cls, r, &profile_type));
}

static mrb_value gpu_s_profiling(mrb_state *mrb, mrb_value self) {
  (void)mrb; (void)self;
  return mrb_bool_value(gpu_core_profiling() ? TRUE : FALSE);
}

/* ---- GPU.benchmark ---- */

typedef struct {
  long n;
  long warmup;
  mrb_value blk;
} BenchCall;

static mrb_value bench_body(mrb_state *mrb, void *data) {
  BenchCall *bc = (BenchCall *)data;
  for (long i = 0; i < bc->warmup; i++) {
    mrb_yield_argv(mrb, bc->blk, 0, NULL);
    if (gpu_core_bench_warmup_done() != 0) gpu_mrb_raise_last(mrb);
  }
  for (long i = 0; i < bc->n; i++) {
    gpu_core_bench_iter_begin();
    mrb_yield_argv(mrb, bc->blk, 0, NULL);
    if (gpu_core_bench_iter_end(i) != 0) gpu_mrb_raise_last(mrb);
  }
  return mrb_nil_value();
}

static mrb_value bench_stats_hash(mrb_state *mrb, const gpu_core_bench *b, long is_gpu) {
  long count = gpu_core_bench_samples(b, is_gpu);
  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "samples", mrb_fixnum_value((mrb_int)count));
  hset(mrb, h, "mean_us", mrb_float_value(mrb, (mrb_float)gpu_core_bench_mean_us(b, is_gpu)));
  hset(mrb, h, "stddev_us", mrb_float_value(mrb, (mrb_float)gpu_core_bench_stddev_us(b, is_gpu)));
  hset(mrb, h, "min_us", mrb_float_value(mrb, (mrb_float)gpu_core_bench_min_us(b, is_gpu)));
  hset(mrb, h, "median_us", mrb_float_value(mrb, (mrb_float)gpu_core_bench_median_us(b, is_gpu)));
  hset(mrb, h, "max_us", mrb_float_value(mrb, (mrb_float)gpu_core_bench_max_us(b, is_gpu)));
  mrb_value times = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    mrb_ary_push(mrb, times, mrb_float_value(mrb, (mrb_float)gpu_core_bench_time_us_at(b, is_gpu, i)));
  }
  hset(mrb, h, "times_us", times);
  return h;
}

static mrb_value benchmark_to_s(mrb_state *mrb, mrb_value self) {
  mrb_value s = mrb_iv_get(mrb, self, mrb_intern_lit(mrb, "__gpu_bench_summary"));
  if (mrb_string_p(s)) return mrb_str_dup(mrb, s);
  return mrb_inspect(mrb, self);
}

static mrb_value gpu_s_benchmark(mrb_state *mrb, mrb_value self) {
  (void)self;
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

  long n = BENCH_DEFAULT_N;
  long warmup = BENCH_DEFAULT_WARMUP;
  long want_ts = 1;
  if (!mrb_undef_p(values[0])) {
    if (!mrb_integer_p(values[0])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.benchmark: n must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[0]));
    }
    n = (long)mrb_integer(values[0]);
  }
  if (!mrb_undef_p(values[1])) {
    if (!mrb_integer_p(values[1])) {
      mrb_raisef(mrb, E_TYPE_ERROR, "GPU.benchmark: warmup must be an Integer, got %s",
                 mrb_obj_classname(mrb, values[1]));
    }
    warmup = (long)mrb_integer(values[1]);
  }
  if (!mrb_undef_p(values[2])) want_ts = mrb_test(values[2]) ? 1 : 0;

  if (gpu_core_bench_begin(n, warmup, want_ts) != 0) {
    gpu_mrb_raise_last(mrb);
  }

  mrb_state *prev_mrb = g_prof_mrb;
  g_prof_mrb = mrb;
  BenchCall bc = { n, warmup, blk };
  mrb_bool failed = FALSE;
  mrb_value err = mrb_protect_error(mrb, bench_body, &bc, &failed);
  g_prof_mrb = prev_mrb;
  if (failed) {
    gpu_core_bench_abort();
    mrb_exc_raise(mrb, err);
  }

  gpu_core_bench *b = gpu_core_bench_finish();
  if (!b) gpu_mrb_raise_last(mrb);

  const char *summary = gpu_core_bench_to_s(b);
  if (!summary) {
    gpu_core_bench_release(b);
    gpu_mrb_raise_last(mrb);
  }

  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "n", mrb_fixnum_value((mrb_int)gpu_core_bench_n(b)));
  hset(mrb, h, "warmup", mrb_fixnum_value((mrb_int)gpu_core_bench_warmup(b)));
  hset(mrb, h, "device", mrb_str_new_cstr(mrb, gpu_core_bench_device(b)));
  long has_gpu = gpu_core_bench_has_gpu(b);
  hset(mrb, h, "clock", sym(mrb, has_gpu ? "gpu" : "cpu"));
  hset(mrb, h, "cpu", bench_stats_hash(mrb, b, 0));
  hset(mrb, h, "gpu", has_gpu ? bench_stats_hash(mrb, b, 1) : mrb_nil_value());
  mrb_iv_set(mrb, h, mrb_intern_lit(mrb, "__gpu_bench_summary"), mrb_str_new_cstr(mrb, summary));
  gpu_core_bench_release(b);

  mrb_define_singleton_method(mrb, mrb_obj_ptr(h), "to_s", benchmark_to_s, MRB_ARGS_NONE());
  return h;
}

/* ---- GPU::Profile methods ---- */

static mrb_value profile_dispatches(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  long count = gpu_core_profile_dispatch_count(r);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    int ai = mrb_gc_arena_save(mrb);
    long batch = gpu_core_profile_dispatch_batch(r, i);
    const char *src = gpu_core_profile_dispatch_source(r, i);

    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "label", mrb_str_new_cstr(mrb, gpu_core_profile_dispatch_label(r, i)));
    hset(mrb, h, "source", src ? mrb_str_new_cstr(mrb, src) : mrb_nil_value());
    hset(mrb, h, "batch", batch >= 0 ? mrb_fixnum_value((mrb_int)batch) : mrb_nil_value());
    hset(mrb, h, "time_us",
         batch >= 0 ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_dispatch_time_us(r, i))
                    : mrb_nil_value());
    hset(mrb, h, "clock",
         batch >= 0 ? sym(mrb, gpu_core_profile_dispatch_clock_gpu(r, i) ? "gpu" : "cpu")
                    : mrb_nil_value());
    mrb_value g = mrb_ary_new_capa(mrb, 3);
    for (long k = 0; k < 3; k++) {
      mrb_ary_push(mrb, g, mrb_fixnum_value((mrb_int)gpu_core_profile_dispatch_group(r, i, k)));
    }
    hset(mrb, h, "groups", g);
    hset(mrb, h, "bytes", i64_value(mrb, gpu_core_profile_dispatch_bytes(r, i)));
    hset(mrb, h, "bandwidth_gb_s",
         gpu_core_profile_dispatch_has_bandwidth(r, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_dispatch_bandwidth_gb_s(r, i))
           : mrb_nil_value());
    hset(mrb, h, "bandwidth_ratio",
         gpu_core_profile_dispatch_has_bandwidth_ratio(r, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_dispatch_bandwidth_ratio(r, i))
           : mrb_nil_value());
    const char *bn = gpu_core_profile_dispatch_bottleneck(r, i);
    const char *hint = gpu_core_profile_dispatch_hint(r, i);
    hset(mrb, h, "bottleneck", bn ? sym(mrb, bn) : mrb_nil_value());
    hset(mrb, h, "hint", hint ? mrb_str_new_cstr(mrb, hint) : mrb_nil_value());
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

static mrb_value profile_fusion_suggestions(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  long count = gpu_core_profile_fusion_count(r);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    int ai = mrb_gc_arena_save(mrb);
    long start = gpu_core_profile_fusion_start(r, i);
    long len = gpu_core_profile_fusion_len(r, i);
    int64_t bytes = gpu_core_profile_fusion_bytes(r, i);
    const char *src = gpu_core_profile_fusion_source(r, i);

    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "start", mrb_fixnum_value((mrb_int)start));
    hset(mrb, h, "count", mrb_fixnum_value((mrb_int)len));
    mrb_value labels = mrb_ary_new_capa(mrb, (mrb_int)len);
    for (long k = 0; k < len; k++) {
      mrb_ary_push(mrb, labels, mrb_str_new_cstr(mrb, gpu_core_profile_dispatch_label(r, start + k)));
    }
    hset(mrb, h, "labels", labels);
    hset(mrb, h, "batch", mrb_fixnum_value((mrb_int)gpu_core_profile_fusion_batch(r, i)));
    hset(mrb, h, "elements", i64_value(mrb, gpu_core_profile_fusion_elements(r, i)));
    hset(mrb, h, "bytes", bytes > 0 ? i64_value(mrb, bytes) : mrb_nil_value());
    hset(mrb, h, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_fusion_time_us(r, i)));
    hset(mrb, h, "source", src ? mrb_str_new_cstr(mrb, src) : mrb_nil_value());
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

static mrb_value profile_measured_bandwidth(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  return gpu_core_profile_has_bandwidth(r)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_measured_bandwidth(r))
           : mrb_nil_value();
}

static mrb_value profile_counters(mrb_state *mrb, mrb_value self) {
  return build_counters_hash(mrb, get_profile(mrb, self));
}

static mrb_value profile_waits(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  long count = gpu_core_profile_wait_count(r);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "reason", sym(mrb, gpu_core_profile_wait_reason(r, i)));
    hset(mrb, h, "batch", mrb_fixnum_value((mrb_int)i));
    hset(mrb, h, "dispatches", mrb_fixnum_value((mrb_int)gpu_core_profile_wait_dispatches(r, i)));
    hset(mrb, h, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_wait_time_us(r, i)));
    hset(mrb, h, "gpu_us",
         gpu_core_profile_wait_has_gpu_us(r, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_wait_gpu_us(r, i))
           : mrb_nil_value());
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

static mrb_value profile_transfers(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  long count = gpu_core_profile_transfer_count(r);
  mrb_value ary = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value h = mrb_hash_new(mrb);
    hset(mrb, h, "bytes", i64_value(mrb, gpu_core_profile_transfer_bytes(r, i)));
    hset(mrb, h, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_transfer_time_us(r, i)));
    mrb_ary_push(mrb, ary, h);
    mrb_gc_arena_restore(mrb, ai);
  }
  return ary;
}

static mrb_value profile_clock(mrb_state *mrb, mrb_value self) {
  return sym(mrb, gpu_core_profile_clock_gpu(get_profile(mrb, self)) ? "gpu" : "cpu");
}

static mrb_value profile_time_us(mrb_state *mrb, mrb_value self) {
  return mrb_float_value(mrb, (mrb_float)gpu_core_profile_time_us(get_profile(mrb, self)));
}

static mrb_value profile_table(mrb_state *mrb, mrb_value self) {
  const char *s = gpu_core_profile_table(get_profile(mrb, self));
  if (!s) gpu_mrb_raise_last(mrb);
  return mrb_str_new_cstr(mrb, s);
}

static mrb_value profile_trace(mrb_state *mrb, mrb_value self) {
  const char *s = gpu_core_profile_trace(get_profile(mrb, self));
  if (!s) gpu_mrb_raise_last(mrb);
  return mrb_str_new_cstr(mrb, s);
}

static mrb_value profile_write_trace(mrb_state *mrb, mrb_value self) {
  mrb_value path;
  mrb_get_args(mrb, "S", &path);
  const char *p = mrb_string_value_cstr(mrb, &path);
  if (gpu_core_profile_write_trace(get_profile(mrb, self), p) != 0) {
    gpu_mrb_raise_last(mrb);
  }
  return path;
}

static mrb_value profile_html(mrb_state *mrb, mrb_value self) {
  const char *s = gpu_core_profile_html(get_profile(mrb, self));
  if (!s) gpu_mrb_raise_last(mrb);
  return mrb_str_new_cstr(mrb, s);
}

static mrb_value profile_write_html(mrb_state *mrb, mrb_value self) {
  mrb_value path;
  mrb_get_args(mrb, "S", &path);
  const char *p = mrb_string_value_cstr(mrb, &path);
  if (gpu_core_profile_write_html(get_profile(mrb, self), p) != 0) {
    gpu_mrb_raise_last(mrb);
  }
  return path;
}

static mrb_value profile_to_json(mrb_state *mrb, mrb_value self) {
  const char *s = gpu_core_profile_to_json(get_profile(mrb, self));
  if (!s) gpu_mrb_raise_last(mrb);
  return mrb_str_new_cstr(mrb, s);
}

static mrb_value profile_write_json(mrb_state *mrb, mrb_value self) {
  mrb_value path;
  mrb_get_args(mrb, "S", &path);
  const char *p = mrb_string_value_cstr(mrb, &path);
  if (gpu_core_profile_write_json(get_profile(mrb, self), p) != 0) {
    gpu_mrb_raise_last(mrb);
  }
  return path;
}

static mrb_value profile_s_from_json(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  mrb_get_args(mrb, "o", &v);
  if (!mrb_string_p(v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "GPU::Profile.from_json expects a String, got %s",
               mrb_obj_classname(mrb, v));
  }
  gpu_core_profile *r = gpu_core_profile_from_json(RSTRING_PTR(v), (size_t)RSTRING_LEN(v));
  if (!r) gpu_mrb_raise_last(mrb);
  return mrb_obj_value(mrb_data_object_alloc(mrb, mrb_class_ptr(self), r, &profile_type));
}

static mrb_value profile_s_load_json(mrb_state *mrb, mrb_value self) {
  mrb_value v;
  mrb_get_args(mrb, "o", &v);
  if (!mrb_string_p(v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "GPU::Profile.load_json expects a String, got %s",
               mrb_obj_classname(mrb, v));
  }
  const char *p = mrb_string_value_cstr(mrb, &v);
  gpu_core_profile *r = gpu_core_profile_load_json(p);
  if (!r) gpu_mrb_raise_last(mrb);
  return mrb_obj_value(mrb_data_object_alloc(mrb, mrb_class_ptr(self), r, &profile_type));
}

static mrb_value diff_metric_hash(mrb_state *mrb, const gpu_core_profile_diff *d, long metric) {
  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "before_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_metric_before_us(d, metric)));
  hset(mrb, h, "after_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_metric_after_us(d, metric)));
  hset(mrb, h, "delta_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_metric_delta_us(d, metric)));
  hset(mrb, h, "delta_pct",
       gpu_core_diff_metric_has_delta_pct(d, metric)
         ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_metric_delta_pct(d, metric))
         : mrb_nil_value());
  hset(mrb, h, "speedup",
       gpu_core_diff_metric_has_speedup(d, metric)
         ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_metric_speedup(d, metric))
         : mrb_nil_value());
  return h;
}

static mrb_value diff_count_hash(mrb_state *mrb, int64_t before, int64_t after, int64_t delta) {
  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "before", i64_value(mrb, before));
  hset(mrb, h, "after", i64_value(mrb, after));
  hset(mrb, h, "delta", i64_value(mrb, delta));
  return h;
}

static mrb_value diff_to_s(mrb_state *mrb, mrb_value self) {
  mrb_value s = mrb_hash_get(mrb, self, sym(mrb, "table"));
  if (mrb_string_p(s)) return mrb_str_dup(mrb, s);
  return mrb_inspect(mrb, self);
}

static mrb_value profile_s_diff(mrb_state *mrb, mrb_value self) {
  (void)self;
  mrb_value vb, va;
  mrb_get_args(mrb, "oo", &vb, &va);
  gpu_core_profile *pb = (gpu_core_profile *)mrb_data_check_get_ptr(mrb, vb, &profile_type);
  gpu_core_profile *pa = (gpu_core_profile *)mrb_data_check_get_ptr(mrb, va, &profile_type);
  if (!pb || !pa) {
    mrb_raisef(mrb, E_TYPE_ERROR,
      "GPU::Profile.diff expects two GPU::Profile objects, got %s and %s",
      mrb_obj_classname(mrb, vb), mrb_obj_classname(mrb, va));
  }
  gpu_core_profile_diff *d = gpu_core_profile_diff_create(pb, pa);
  if (!d) gpu_mrb_raise_last(mrb);
  const char *table = gpu_core_profile_diff_table(d);
  if (!table) {
    gpu_core_profile_diff_release(d);
    gpu_mrb_raise_last(mrb);
  }

  mrb_value root = mrb_hash_new(mrb);
  mrb_value summary = mrb_hash_new(mrb);
  hset(mrb, summary, "before_device", mrb_str_new_cstr(mrb, gpu_core_diff_before_device(d)));
  hset(mrb, summary, "after_device", mrb_str_new_cstr(mrb, gpu_core_diff_after_device(d)));
  hset(mrb, summary, "before_clock", sym(mrb, gpu_core_diff_before_clock_gpu(d) ? "gpu" : "cpu"));
  hset(mrb, summary, "after_clock", sym(mrb, gpu_core_diff_after_clock_gpu(d) ? "gpu" : "cpu"));
  hset(mrb, summary, "wall_us", diff_metric_hash(mrb, d, 0));
  hset(mrb, summary, "gpu_us", diff_metric_hash(mrb, d, 1));
  hset(mrb, summary, "wait_us", diff_metric_hash(mrb, d, 2));
  hset(mrb, summary, "dispatches",
       diff_count_hash(mrb, gpu_core_diff_count_before(d, 0), gpu_core_diff_count_after(d, 0), gpu_core_diff_count_delta(d, 0)));
  hset(mrb, summary, "waits",
       diff_count_hash(mrb, gpu_core_diff_count_before(d, 1), gpu_core_diff_count_after(d, 1), gpu_core_diff_count_delta(d, 1)));
  mrb_value tr = diff_count_hash(mrb, gpu_core_diff_count_before(d, 2), gpu_core_diff_count_after(d, 2), gpu_core_diff_count_delta(d, 2));
  hset(mrb, tr, "before_bytes", i64_value(mrb, gpu_core_diff_count_before(d, 3)));
  hset(mrb, tr, "after_bytes", i64_value(mrb, gpu_core_diff_count_after(d, 3)));
  hset(mrb, tr, "delta_bytes", i64_value(mrb, gpu_core_diff_count_delta(d, 3)));
  hset(mrb, summary, "transfers", tr);
  hset(mrb, summary, "fusion_suggestions",
       diff_count_hash(mrb, gpu_core_diff_count_before(d, 4), gpu_core_diff_count_after(d, 4), gpu_core_diff_count_delta(d, 4)));
  hset(mrb, root, "summary", summary);

  mrb_value mem = mrb_hash_new(mrb);
  static const char *const mkeys[7] = {
    "peak_bytes", "peak_live_bytes", "allocs", "alloc_bytes", "pool_hits", "pool_misses", "gc_count"
  };
  for (long i = 0; i < 7; i++) {
    hset(mrb, mem, mkeys[i],
         diff_count_hash(mrb, gpu_core_diff_mem_before(d, i), gpu_core_diff_mem_after(d, i), gpu_core_diff_mem_delta(d, i)));
  }
  mrb_value hr = mrb_hash_new(mrb);
  long hb = gpu_core_diff_mem_has_hit_rate_before(d);
  long ha = gpu_core_diff_mem_has_hit_rate_after(d);
  double rb = hb ? gpu_core_diff_mem_hit_rate_before(d) : 0.0;
  double ra = ha ? gpu_core_diff_mem_hit_rate_after(d) : 0.0;
  hset(mrb, hr, "before", hb ? mrb_float_value(mrb, (mrb_float)rb) : mrb_nil_value());
  hset(mrb, hr, "after", ha ? mrb_float_value(mrb, (mrb_float)ra) : mrb_nil_value());
  hset(mrb, hr, "delta", (hb && ha) ? mrb_float_value(mrb, (mrb_float)(ra - rb)) : mrb_nil_value());
  hset(mrb, mem, "pool_hit_rate", hr);
  mrb_value gct = mrb_hash_new(mrb);
  hset(mrb, gct, "before_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_gc_total_before_us(d)));
  hset(mrb, gct, "after_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_gc_total_after_us(d)));
  hset(mrb, gct, "delta_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_gc_total_delta_us(d)));
  hset(mrb, mem, "gc_total_us", gct);
  mrb_value gcm = mrb_hash_new(mrb);
  hset(mrb, gcm, "before_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_gc_max_before_us(d)));
  hset(mrb, gcm, "after_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_gc_max_after_us(d)));
  hset(mrb, gcm, "delta_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_gc_max_delta_us(d)));
  hset(mrb, mem, "gc_max_us", gcm);
  hset(mrb, root, "memory", mem);

  long nops = gpu_core_diff_op_count(d);
  mrb_value ops = mrb_ary_new_capa(mrb, (mrb_int)nops);
  for (long i = 0; i < nops; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value oh = mrb_hash_new(mrb);
    hset(mrb, oh, "label", mrb_str_new_cstr(mrb, gpu_core_diff_op_label(d, i)));
    hset(mrb, oh, "status", sym(mrb, gpu_core_diff_op_status(d, i)));
    hset(mrb, oh, "before_count", mrb_fixnum_value((mrb_int)gpu_core_diff_op_before_count(d, i)));
    hset(mrb, oh, "after_count", mrb_fixnum_value((mrb_int)gpu_core_diff_op_after_count(d, i)));
    hset(mrb, oh, "delta_count", mrb_fixnum_value((mrb_int)gpu_core_diff_op_delta_count(d, i)));
    hset(mrb, oh, "before_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_op_before_us(d, i)));
    hset(mrb, oh, "after_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_op_after_us(d, i)));
    hset(mrb, oh, "delta_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_op_delta_us(d, i)));
    hset(mrb, oh, "delta_pct",
         gpu_core_diff_op_has_delta_pct(d, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_op_delta_pct(d, i))
           : mrb_nil_value());
    hset(mrb, oh, "speedup",
         gpu_core_diff_op_has_speedup(d, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_op_speedup(d, i))
           : mrb_nil_value());
    hset(mrb, oh, "before_bytes", i64_value(mrb, gpu_core_diff_op_before_bytes(d, i)));
    hset(mrb, oh, "after_bytes", i64_value(mrb, gpu_core_diff_op_after_bytes(d, i)));
    hset(mrb, oh, "delta_bytes", i64_value(mrb, gpu_core_diff_op_delta_bytes(d, i)));
    mrb_ary_push(mrb, ops, oh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, root, "operations", ops);

  long nsrcs = gpu_core_diff_source_count(d);
  mrb_value srcs = mrb_ary_new_capa(mrb, (mrb_int)nsrcs);
  for (long i = 0; i < nsrcs; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value sh = mrb_hash_new(mrb);
    const char *sn = gpu_core_diff_source_name(d, i);
    hset(mrb, sh, "source", sn ? mrb_str_new_cstr(mrb, sn) : mrb_nil_value());
    hset(mrb, sh, "status", sym(mrb, gpu_core_diff_source_status(d, i)));
    hset(mrb, sh, "before_count", mrb_fixnum_value((mrb_int)gpu_core_diff_source_before_count(d, i)));
    hset(mrb, sh, "after_count", mrb_fixnum_value((mrb_int)gpu_core_diff_source_after_count(d, i)));
    hset(mrb, sh, "delta_count", mrb_fixnum_value((mrb_int)gpu_core_diff_source_delta_count(d, i)));
    hset(mrb, sh, "before_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_source_before_us(d, i)));
    hset(mrb, sh, "after_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_source_after_us(d, i)));
    hset(mrb, sh, "delta_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_source_delta_us(d, i)));
    hset(mrb, sh, "delta_pct",
         gpu_core_diff_source_has_delta_pct(d, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_source_delta_pct(d, i))
           : mrb_nil_value());
    hset(mrb, sh, "speedup",
         gpu_core_diff_source_has_speedup(d, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_source_speedup(d, i))
           : mrb_nil_value());
    mrb_ary_push(mrb, srcs, sh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, root, "sources", srcs);

  long nw = gpu_core_diff_wait_count(d);
  mrb_value waits = mrb_ary_new_capa(mrb, (mrb_int)nw);
  for (long i = 0; i < nw; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value wh = mrb_hash_new(mrb);
    hset(mrb, wh, "reason", sym(mrb, gpu_core_diff_wait_reason(d, i)));
    hset(mrb, wh, "before_count", mrb_fixnum_value((mrb_int)gpu_core_diff_wait_before_count(d, i)));
    hset(mrb, wh, "after_count", mrb_fixnum_value((mrb_int)gpu_core_diff_wait_after_count(d, i)));
    hset(mrb, wh, "delta_count", mrb_fixnum_value((mrb_int)gpu_core_diff_wait_delta_count(d, i)));
    hset(mrb, wh, "before_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_wait_before_us(d, i)));
    hset(mrb, wh, "after_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_wait_after_us(d, i)));
    hset(mrb, wh, "delta_us", mrb_float_value(mrb, (mrb_float)gpu_core_diff_wait_delta_us(d, i)));
    hset(mrb, wh, "delta_pct",
         gpu_core_diff_wait_has_delta_pct(d, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_diff_wait_delta_pct(d, i))
           : mrb_nil_value());
    mrb_ary_push(mrb, waits, wh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, root, "waits", waits);
  hset(mrb, root, "table", mrb_str_new_cstr(mrb, table));
  gpu_core_profile_diff_release(d);

  mrb_define_singleton_method(mrb, mrb_obj_ptr(root), "to_s", diff_to_s, MRB_ARGS_NONE());
  return root;
}

static mrb_value profile_roofline(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  long avail = gpu_core_profile_roofline_available(r);
  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "available", mrb_bool_value(avail ? TRUE : FALSE));
  hset(mrb, h, "measured_bandwidth_gb_s",
       avail ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_measured_bandwidth(r))
             : mrb_nil_value());
  hset(mrb, h, "measured_bandwidth_clock",
       avail ? sym(mrb, gpu_core_profile_roofline_bw_clock_gpu(r) ? "gpu" : "cpu")
             : mrb_nil_value());

  mrb_value sum = mrb_hash_new(mrb);
  hset(mrb, sum, "memory_bound", mrb_fixnum_value((mrb_int)gpu_core_profile_roofline_count(r, 1)));
  hset(mrb, sum, "launch_bound", mrb_fixnum_value((mrb_int)gpu_core_profile_roofline_count(r, 2)));
  hset(mrb, sum, "compute_bound", mrb_fixnum_value((mrb_int)gpu_core_profile_roofline_count(r, 3)));
  hset(mrb, sum, "unclassified", mrb_fixnum_value((mrb_int)gpu_core_profile_roofline_count(r, 0)));
  hset(mrb, h, "summary", sum);

  long nops = gpu_core_profile_roofline_op_count(r);
  mrb_value ops = mrb_ary_new_capa(mrb, (mrb_int)nops);
  for (long i = 0; i < nops; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value oh = mrb_hash_new(mrb);
    hset(mrb, oh, "label", mrb_str_new_cstr(mrb, gpu_core_profile_roofline_op_label(r, i)));
    hset(mrb, oh, "count", mrb_fixnum_value((mrb_int)gpu_core_profile_roofline_op_calls(r, i)));
    hset(mrb, oh, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_roofline_op_time_us(r, i)));
    hset(mrb, oh, "bytes", i64_value(mrb, gpu_core_profile_roofline_op_bytes(r, i)));
    hset(mrb, oh, "bandwidth_gb_s",
         gpu_core_profile_roofline_op_has_bw(r, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_roofline_op_bw_gb_s(r, i))
           : mrb_nil_value());
    hset(mrb, oh, "bandwidth_ratio",
         gpu_core_profile_roofline_op_has_ratio(r, i)
           ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_roofline_op_ratio(r, i))
           : mrb_nil_value());
    const char *bn = gpu_core_profile_roofline_op_bottleneck(r, i);
    const char *hint = gpu_core_profile_roofline_op_hint(r, i);
    hset(mrb, oh, "bottleneck", bn ? sym(mrb, bn) : mrb_nil_value());
    hset(mrb, oh, "hint", hint ? mrb_str_new_cstr(mrb, hint) : mrb_nil_value());
    mrb_ary_push(mrb, ops, oh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, h, "operations", ops);
  return h;
}

static mrb_value profile_memory(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = get_profile(mrb, self);
  mrb_value h = mrb_hash_new(mrb);
  hset(mrb, h, "start_bytes", i64_value(mrb, gpu_core_profile_mem_start_bytes(r)));
  hset(mrb, h, "end_bytes", i64_value(mrb, gpu_core_profile_mem_end_bytes(r)));
  hset(mrb, h, "start_live_bytes", i64_value(mrb, gpu_core_profile_mem_start_live_bytes(r)));
  hset(mrb, h, "end_live_bytes", i64_value(mrb, gpu_core_profile_mem_end_live_bytes(r)));
  hset(mrb, h, "peak_bytes", i64_value(mrb, gpu_core_profile_mem_peak_bytes(r)));
  hset(mrb, h, "peak_live_bytes", i64_value(mrb, gpu_core_profile_mem_peak_live_bytes(r)));
  hset(mrb, h, "allocs", mrb_fixnum_value((mrb_int)gpu_core_profile_mem_allocs(r)));
  hset(mrb, h, "frees", mrb_fixnum_value((mrb_int)gpu_core_profile_mem_frees(r)));
  hset(mrb, h, "alloc_bytes", i64_value(mrb, gpu_core_profile_mem_alloc_bytes(r)));
  hset(mrb, h, "pool_hits", mrb_fixnum_value((mrb_int)gpu_core_profile_mem_pool_hits(r)));
  hset(mrb, h, "pool_misses", mrb_fixnum_value((mrb_int)gpu_core_profile_mem_pool_misses(r)));
  hset(mrb, h, "pool_hit_rate",
       gpu_core_profile_mem_has_pool_hit_rate(r)
         ? mrb_float_value(mrb, (mrb_float)gpu_core_profile_mem_pool_hit_rate(r))
         : mrb_nil_value());
  hset(mrb, h, "gc_count", mrb_fixnum_value((mrb_int)gpu_core_profile_gc_count(r)));
  hset(mrb, h, "gc_total_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_gc_total_us(r)));
  hset(mrb, h, "gc_max_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_gc_max_us(r)));

  long ng = gpu_core_profile_gc_count(r);
  mrb_value gcs = mrb_ary_new_capa(mrb, (mrb_int)ng);
  for (long i = 0; i < ng; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value gh = mrb_hash_new(mrb);
    hset(mrb, gh, "reason", sym(mrb, gpu_core_profile_gc_reason(r, i)));
    hset(mrb, gh, "start_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_gc_start_us(r, i)));
    hset(mrb, gh, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_gc_time_us(r, i)));
    hset(mrb, gh, "bytes_before", i64_value(mrb, gpu_core_profile_gc_bytes_before(r, i)));
    hset(mrb, gh, "bytes_after", i64_value(mrb, gpu_core_profile_gc_bytes_after(r, i)));
    hset(mrb, gh, "bytes_freed", i64_value(mrb, gpu_core_profile_gc_bytes_freed(r, i)));
    hset(mrb, gh, "buffers_freed", mrb_fixnum_value((mrb_int)gpu_core_profile_gc_buffers_freed(r, i)));
    hset(mrb, gh, "graveyard_bytes", i64_value(mrb, gpu_core_profile_gc_graveyard_bytes(r, i)));
    mrb_ary_push(mrb, gcs, gh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, h, "gc_events", gcs);

  long ns = gpu_core_profile_alloc_site_count(r);
  mrb_value sites = mrb_ary_new_capa(mrb, (mrb_int)ns);
  for (long i = 0; i < ns; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value sh = mrb_hash_new(mrb);
    const char *src = gpu_core_profile_alloc_site_source(r, i);
    hset(mrb, sh, "source", src ? mrb_str_new_cstr(mrb, src) : mrb_nil_value());
    hset(mrb, sh, "count", mrb_fixnum_value((mrb_int)gpu_core_profile_alloc_site_allocs(r, i)));
    hset(mrb, sh, "total_bytes", i64_value(mrb, gpu_core_profile_alloc_site_total_bytes(r, i)));
    hset(mrb, sh, "max_bytes", i64_value(mrb, gpu_core_profile_alloc_site_max_bytes(r, i)));
    hset(mrb, sh, "pool_hits", mrb_fixnum_value((mrb_int)gpu_core_profile_alloc_site_pool_hits(r, i)));
    hset(mrb, sh, "pool_misses", mrb_fixnum_value((mrb_int)gpu_core_profile_alloc_site_pool_misses(r, i)));
    mrb_ary_push(mrb, sites, sh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, h, "alloc_sites", sites);

  long nm = gpu_core_profile_mem_event_count(r);
  mrb_value tl = mrb_ary_new_capa(mrb, (mrb_int)nm);
  for (long i = 0; i < nm; i++) {
    int ai = mrb_gc_arena_save(mrb);
    mrb_value eh = mrb_hash_new(mrb);
    const char *src = gpu_core_profile_mem_event_source(r, i);
    hset(mrb, eh, "time_us", mrb_float_value(mrb, (mrb_float)gpu_core_profile_mem_event_time_us(r, i)));
    hset(mrb, eh, "kind", sym(mrb, gpu_core_profile_mem_event_kind(r, i)));
    hset(mrb, eh, "bytes", i64_value(mrb, gpu_core_profile_mem_event_bytes(r, i)));
    hset(mrb, eh, "live_bytes", i64_value(mrb, gpu_core_profile_mem_event_live_bytes(r, i)));
    hset(mrb, eh, "pool_bytes", i64_value(mrb, gpu_core_profile_mem_event_pool_bytes(r, i)));
    hset(mrb, eh, "total_bytes", i64_value(mrb, gpu_core_profile_mem_event_total_bytes(r, i)));
    hset(mrb, eh, "source", src ? mrb_str_new_cstr(mrb, src) : mrb_nil_value());
    mrb_ary_push(mrb, tl, eh);
    mrb_gc_arena_restore(mrb, ai);
  }
  hset(mrb, h, "timeline", tl);

  long nw = gpu_core_profile_mem_warning_count(r);
  mrb_value warns = mrb_ary_new_capa(mrb, (mrb_int)nw);
  for (long i = 0; i < nw; i++) {
    mrb_ary_push(mrb, warns, mrb_str_new_cstr(mrb, gpu_core_profile_mem_warning(r, i)));
  }
  hset(mrb, h, "warnings", warns);
  return h;
}

static mrb_value profile_inspect(mrb_state *mrb, mrb_value self) {
  gpu_core_profile *r = (gpu_core_profile *)mrb_data_get_ptr(mrb, self, &profile_type);
  if (!r) return mrb_str_new_lit(mrb, "#<GPU::Profile>");
  const char *s = gpu_core_profile_inspect(r);
  if (!s) gpu_mrb_raise_last(mrb);
  return mrb_str_new_cstr(mrb, s);
}

void gpu_profile_define(mrb_state *mrb, struct RClass *gpu) {
  gpu_core_profile_set_source_fn(mrb_capture_source);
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
  mrb_define_class_method(mrb, c, "from_json", profile_s_from_json, MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, c, "load_json", profile_s_load_json, MRB_ARGS_REQ(1));
  mrb_define_class_method(mrb, c, "diff",      profile_s_diff,      MRB_ARGS_REQ(2));
  mrb_define_method(mrb, c, "dispatches",         profile_dispatches,         MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "fusion_suggestions", profile_fusion_suggestions, MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "roofline",           profile_roofline,           MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "memory",             profile_memory,             MRB_ARGS_NONE());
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
  mrb_define_method(mrb, c, "html",               profile_html,               MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "write_html",         profile_write_html,         MRB_ARGS_REQ(1));
  mrb_define_method(mrb, c, "to_json",            profile_to_json,            MRB_ARGS_NONE());
  mrb_define_method(mrb, c, "write_json",         profile_write_json,         MRB_ARGS_REQ(1));
  mrb_define_method(mrb, c, "inspect",            profile_inspect,            MRB_ARGS_NONE());
}
