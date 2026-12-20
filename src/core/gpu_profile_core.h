/* gpu_profile_core.h -- the core profiler of mruby-gpu-runtime, in plain C.
 *
 * Moves profiler recording, timestamp-query math, fusion suggestions,
 * device copy bandwidth measurement, VK_KHR_performance_query inspection,
 * benchmarking, table rendering, and Chrome trace JSON generation into
 * src/core/ with no mruby header and no Spinel header (docs/spinel.md,
 * step 7). Both the binding for mruby (src/gpu_profile.c) and the binding
 * for Spinel (gpu_runtime.rb) call this interface, and plain-C programs on
 * the core can use it too.
 *
 * Kept separate from src/core/gpu_core.h so sibling gems that carry a copy
 * of gpu_core.h (mruby-gpu-narray, -kernel, -image, -camera) do not need
 * profiler declarations or header-copy updates.
 *
 * Conventions follow gpu_core.h:
 *  - Functions that can fail return a handle (NULL on failure) or a status
 *    (0 on success, -1 on failure) and record the reason in gpu_core's
 *    last-error record (gpu_core_last_error_*).
 *  - Every argument and return type is a scalar, C string, or opaque handle
 *    callable through Spinel's ffi_func.
 *  - Formatted strings returned as `const char *` belong to their owning
 *    profile or benchmark handle and stay valid until that handle is
 *    released.
 */
#ifndef GPU_PROFILE_CORE_H
#define GPU_PROFILE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles for a finished profile and a finished benchmark. */
typedef struct gpu_core_profile      gpu_core_profile;
typedef struct gpu_core_bench        gpu_core_bench;
typedef struct gpu_core_profile_diff gpu_core_profile_diff;

/* Optional caller-location hook registered by a binding that has Ruby debug
 * frames (mruby). Writes "file:line" into `buf` (NUL-terminated) and returns
 * 1 when a source location is available, or 0 when none is. NULL clears it. */
typedef int (*gpu_core_profile_source_fn)(char *buf, size_t size);
void gpu_core_profile_set_source_fn(gpu_core_profile_source_fn fn);

/* ---- Profiling lifecycle ---- */

/* 1 while a GPU.profile or GPU.benchmark measurement is active, else 0. */
long gpu_core_profiling(void);

/* Nesting depth of open GPU.profile blocks (0 outside GPU.profile). */
long gpu_core_profile_depth(void);

/* Open a profile block. Starts the device if needed, validates nested
 * timestamps: consistency, flushes prior recorded dispatches, and begins
 * recording. Returns 0 on success, -1 on failure (last error set). */
long gpu_core_profile_open(long timestamps_given, long timestamps_want);

/* Flush any dispatches still pending at the end of a profile block, recorded
 * as a :profile wait. Returns 0 on success, -1 on failure. */
long gpu_core_profile_finish_block(void);

/* Close the innermost open profile block. When `keep` is non-zero, extracts
 * and returns a newly allocated gpu_core_profile * (or NULL on OOM, with
 * GPU_CORE_OUT_OF_MEMORY recorded). When `keep` is 0, discards the block and
 * returns NULL without modifying the last error. Always unwinds nesting and
 * clears gpu_profiling when depth reaches 0. */
gpu_core_profile *gpu_core_profile_close(long keep);

/* Free a profile handle and all memory it owns. NULL is ignored. */
void gpu_core_profile_release(gpu_core_profile *profile);

/* ---- Reading a GPU::Profile ---- */

const char *gpu_core_profile_device(const gpu_core_profile *profile);
long        gpu_core_profile_clock_gpu(const gpu_core_profile *profile);
double      gpu_core_profile_time_us(const gpu_core_profile *profile);
long        gpu_core_profile_has_bandwidth(const gpu_core_profile *profile);
double      gpu_core_profile_measured_bandwidth(const gpu_core_profile *profile);

/* Formatted views, lazily generated and owned by `profile` until release.
 * Return NULL on OOM (with GPU_CORE_OUT_OF_MEMORY recorded). */
const char *gpu_core_profile_table(gpu_core_profile *profile);
const char *gpu_core_profile_trace(gpu_core_profile *profile);
const char *gpu_core_profile_html(gpu_core_profile *profile);
const char *gpu_core_profile_to_json(gpu_core_profile *profile);
const char *gpu_core_profile_inspect(gpu_core_profile *profile);

/* Write Chrome trace JSON, standalone HTML report, or JSON snapshot to `path`.
 * Returns 0 on success, -1 on failure (GPU_CORE_IO with errno, or OOM). */
long gpu_core_profile_write_trace(gpu_core_profile *profile, const char *path);
long gpu_core_profile_write_html(gpu_core_profile *profile, const char *path);
long gpu_core_profile_write_json(gpu_core_profile *profile, const char *path);

/* Deserialize a profile snapshot from JSON string or file. Returns a new
 * gpu_core_profile * (caller releases with gpu_core_profile_release), or
 * NULL on error (GPU_CORE_ARGUMENT for invalid JSON/schema, GPU_CORE_IO for
 * file errors, GPU_CORE_OUT_OF_MEMORY for allocation failures). */
gpu_core_profile *gpu_core_profile_from_json(const char *json, size_t len);
gpu_core_profile *gpu_core_profile_load_json(const char *path);

/* ---- Diff comparison between two profiles (GPU::Profile.diff) ---- */

gpu_core_profile_diff *gpu_core_profile_diff_create(const gpu_core_profile *before,
                                                    const gpu_core_profile *after);
void                   gpu_core_profile_diff_release(gpu_core_profile_diff *diff);
const char            *gpu_core_profile_diff_table(gpu_core_profile_diff *diff);

const char *gpu_core_diff_before_device(const gpu_core_profile_diff *d);
const char *gpu_core_diff_after_device(const gpu_core_profile_diff *d);
long        gpu_core_diff_before_clock_gpu(const gpu_core_profile_diff *d);
long        gpu_core_diff_after_clock_gpu(const gpu_core_profile_diff *d);

/* Metric kinds for summary timing getters: 0 = wall, 1 = gpu (dispatches), 2 = wait. */
double gpu_core_diff_metric_before_us(const gpu_core_profile_diff *d, long metric);
double gpu_core_diff_metric_after_us(const gpu_core_profile_diff *d, long metric);
double gpu_core_diff_metric_delta_us(const gpu_core_profile_diff *d, long metric);
long   gpu_core_diff_metric_has_delta_pct(const gpu_core_profile_diff *d, long metric);
double gpu_core_diff_metric_delta_pct(const gpu_core_profile_diff *d, long metric);
long   gpu_core_diff_metric_has_speedup(const gpu_core_profile_diff *d, long metric);
double gpu_core_diff_metric_speedup(const gpu_core_profile_diff *d, long metric);

/* Count summary fields: 0=dispatches, 1=waits, 2=transfers, 3=transfer_bytes, 4=fusion_suggestions. */
int64_t gpu_core_diff_count_before(const gpu_core_profile_diff *d, long field);
int64_t gpu_core_diff_count_after(const gpu_core_profile_diff *d, long field);
int64_t gpu_core_diff_count_delta(const gpu_core_profile_diff *d, long field);

/* Memory & pool diff fields:
 * 0=peak_bytes, 1=peak_live_bytes, 2=allocs, 3=alloc_bytes,
 * 4=pool_hits, 5=pool_misses, 6=gc_count. */
int64_t gpu_core_diff_mem_before(const gpu_core_profile_diff *d, long field);
int64_t gpu_core_diff_mem_after(const gpu_core_profile_diff *d, long field);
int64_t gpu_core_diff_mem_delta(const gpu_core_profile_diff *d, long field);
long    gpu_core_diff_mem_has_hit_rate_before(const gpu_core_profile_diff *d);
double  gpu_core_diff_mem_hit_rate_before(const gpu_core_profile_diff *d);
long    gpu_core_diff_mem_has_hit_rate_after(const gpu_core_profile_diff *d);
double  gpu_core_diff_mem_hit_rate_after(const gpu_core_profile_diff *d);
double  gpu_core_diff_gc_total_before_us(const gpu_core_profile_diff *d);
double  gpu_core_diff_gc_total_after_us(const gpu_core_profile_diff *d);
double  gpu_core_diff_gc_total_delta_us(const gpu_core_profile_diff *d);
double  gpu_core_diff_gc_max_before_us(const gpu_core_profile_diff *d);
double  gpu_core_diff_gc_max_after_us(const gpu_core_profile_diff *d);
double  gpu_core_diff_gc_max_delta_us(const gpu_core_profile_diff *d);

/* Aligned operations */
long        gpu_core_diff_op_count(const gpu_core_profile_diff *d);
const char *gpu_core_diff_op_label(const gpu_core_profile_diff *d, long i);
const char *gpu_core_diff_op_status(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_op_before_count(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_op_after_count(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_op_delta_count(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_op_before_us(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_op_after_us(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_op_delta_us(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_op_has_delta_pct(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_op_delta_pct(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_op_has_speedup(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_op_speedup(const gpu_core_profile_diff *d, long i);
int64_t     gpu_core_diff_op_before_bytes(const gpu_core_profile_diff *d, long i);
int64_t     gpu_core_diff_op_after_bytes(const gpu_core_profile_diff *d, long i);
int64_t     gpu_core_diff_op_delta_bytes(const gpu_core_profile_diff *d, long i);

/* Aligned Ruby source lines */
long        gpu_core_diff_source_count(const gpu_core_profile_diff *d);
const char *gpu_core_diff_source_name(const gpu_core_profile_diff *d, long i);
const char *gpu_core_diff_source_status(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_source_before_count(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_source_after_count(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_source_delta_count(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_source_before_us(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_source_after_us(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_source_delta_us(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_source_has_delta_pct(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_source_delta_pct(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_source_has_speedup(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_source_speedup(const gpu_core_profile_diff *d, long i);

/* Aligned wait reasons */
long        gpu_core_diff_wait_count(const gpu_core_profile_diff *d);
const char *gpu_core_diff_wait_reason(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_wait_before_count(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_wait_after_count(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_wait_delta_count(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_wait_before_us(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_wait_after_us(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_wait_delta_us(const gpu_core_profile_diff *d, long i);
long        gpu_core_diff_wait_has_delta_pct(const gpu_core_profile_diff *d, long i);
double      gpu_core_diff_wait_delta_pct(const gpu_core_profile_diff *d, long i);

/* Dispatches */
long        gpu_core_profile_dispatch_count(const gpu_core_profile *profile);
const char *gpu_core_profile_dispatch_label(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_dispatch_source(const gpu_core_profile *profile, long index);
long        gpu_core_profile_dispatch_batch(const gpu_core_profile *profile, long index); /* -1 if not run */
double      gpu_core_profile_dispatch_time_us(const gpu_core_profile *profile, long index);
long        gpu_core_profile_dispatch_clock_gpu(const gpu_core_profile *profile, long index);
long        gpu_core_profile_dispatch_group(const gpu_core_profile *profile, long index, long axis);
int64_t     gpu_core_profile_dispatch_bytes(const gpu_core_profile *profile, long index);
long        gpu_core_profile_dispatch_has_bandwidth(const gpu_core_profile *profile, long index);
double      gpu_core_profile_dispatch_bandwidth_gb_s(const gpu_core_profile *profile, long index);
long        gpu_core_profile_dispatch_has_bandwidth_ratio(const gpu_core_profile *profile, long index);
double      gpu_core_profile_dispatch_bandwidth_ratio(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_dispatch_bottleneck(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_dispatch_hint(const gpu_core_profile *profile, long index);

/* Roofline classification summary and per-operation breakdown.
 * `kind`: 0 = unclassified, 1 = memory_bound, 2 = launch_bound, 3 = compute_bound. */
long        gpu_core_profile_roofline_available(const gpu_core_profile *profile);
long        gpu_core_profile_roofline_bw_clock_gpu(const gpu_core_profile *profile);
long        gpu_core_profile_roofline_count(const gpu_core_profile *profile, long kind);
long        gpu_core_profile_roofline_op_count(const gpu_core_profile *profile);
const char *gpu_core_profile_roofline_op_label(const gpu_core_profile *profile, long index);
long        gpu_core_profile_roofline_op_calls(const gpu_core_profile *profile, long index);
double      gpu_core_profile_roofline_op_time_us(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_roofline_op_bytes(const gpu_core_profile *profile, long index);
long        gpu_core_profile_roofline_op_has_bw(const gpu_core_profile *profile, long index);
double      gpu_core_profile_roofline_op_bw_gb_s(const gpu_core_profile *profile, long index);
long        gpu_core_profile_roofline_op_has_ratio(const gpu_core_profile *profile, long index);
double      gpu_core_profile_roofline_op_ratio(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_roofline_op_bottleneck(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_roofline_op_hint(const gpu_core_profile *profile, long index);

/* Memory, buffer pool, and GC spike diagnostics */
int64_t     gpu_core_profile_mem_start_bytes(const gpu_core_profile *profile);
int64_t     gpu_core_profile_mem_end_bytes(const gpu_core_profile *profile);
int64_t     gpu_core_profile_mem_start_live_bytes(const gpu_core_profile *profile);
int64_t     gpu_core_profile_mem_end_live_bytes(const gpu_core_profile *profile);
int64_t     gpu_core_profile_mem_peak_bytes(const gpu_core_profile *profile);
int64_t     gpu_core_profile_mem_peak_live_bytes(const gpu_core_profile *profile);
long        gpu_core_profile_mem_allocs(const gpu_core_profile *profile);
long        gpu_core_profile_mem_frees(const gpu_core_profile *profile);
int64_t     gpu_core_profile_mem_alloc_bytes(const gpu_core_profile *profile);
long        gpu_core_profile_mem_pool_hits(const gpu_core_profile *profile);
long        gpu_core_profile_mem_pool_misses(const gpu_core_profile *profile);
long        gpu_core_profile_mem_has_pool_hit_rate(const gpu_core_profile *profile);
double      gpu_core_profile_mem_pool_hit_rate(const gpu_core_profile *profile);

long        gpu_core_profile_gc_count(const gpu_core_profile *profile);
double      gpu_core_profile_gc_total_us(const gpu_core_profile *profile);
double      gpu_core_profile_gc_max_us(const gpu_core_profile *profile);
const char *gpu_core_profile_gc_reason(const gpu_core_profile *profile, long index);
double      gpu_core_profile_gc_start_us(const gpu_core_profile *profile, long index);
double      gpu_core_profile_gc_time_us(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_gc_bytes_before(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_gc_bytes_after(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_gc_bytes_freed(const gpu_core_profile *profile, long index);
long        gpu_core_profile_gc_buffers_freed(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_gc_graveyard_bytes(const gpu_core_profile *profile, long index);

long        gpu_core_profile_alloc_site_count(const gpu_core_profile *profile);
const char *gpu_core_profile_alloc_site_source(const gpu_core_profile *profile, long index);
long        gpu_core_profile_alloc_site_allocs(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_alloc_site_total_bytes(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_alloc_site_max_bytes(const gpu_core_profile *profile, long index);
long        gpu_core_profile_alloc_site_pool_hits(const gpu_core_profile *profile, long index);
long        gpu_core_profile_alloc_site_pool_misses(const gpu_core_profile *profile, long index);

long        gpu_core_profile_mem_event_count(const gpu_core_profile *profile);
double      gpu_core_profile_mem_event_time_us(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_mem_event_kind(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_mem_event_bytes(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_mem_event_live_bytes(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_mem_event_pool_bytes(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_mem_event_total_bytes(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_mem_event_source(const gpu_core_profile *profile, long index);

long        gpu_core_profile_mem_warning_count(const gpu_core_profile *profile);
const char *gpu_core_profile_mem_warning(const gpu_core_profile *profile, long index);

/* Fusion suggestions */
long        gpu_core_profile_fusion_count(const gpu_core_profile *profile);
long        gpu_core_profile_fusion_start(const gpu_core_profile *profile, long index);
long        gpu_core_profile_fusion_len(const gpu_core_profile *profile, long index);
long        gpu_core_profile_fusion_batch(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_fusion_elements(const gpu_core_profile *profile, long index);
int64_t     gpu_core_profile_fusion_bytes(const gpu_core_profile *profile, long index); /* 0 when mixed */
double      gpu_core_profile_fusion_time_us(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_fusion_source(const gpu_core_profile *profile, long index);

/* Waits */
long        gpu_core_profile_wait_count(const gpu_core_profile *profile);
const char *gpu_core_profile_wait_reason(const gpu_core_profile *profile, long index);
long        gpu_core_profile_wait_dispatches(const gpu_core_profile *profile, long index);
double      gpu_core_profile_wait_time_us(const gpu_core_profile *profile, long index);
long        gpu_core_profile_wait_has_gpu_us(const gpu_core_profile *profile, long index);
double      gpu_core_profile_wait_gpu_us(const gpu_core_profile *profile, long index);

/* Transfers */
long    gpu_core_profile_transfer_count(const gpu_core_profile *profile);
int64_t gpu_core_profile_transfer_bytes(const gpu_core_profile *profile, long index);
double  gpu_core_profile_transfer_time_us(const gpu_core_profile *profile, long index);

/* Hardware counter snapshot on a profile */
long        gpu_core_profile_counters_supported(const gpu_core_profile *profile);
const char *gpu_core_profile_counters_reason(const gpu_core_profile *profile);
long        gpu_core_profile_counter_count(const gpu_core_profile *profile);
long        gpu_core_profile_counter_index(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_counter_name(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_counter_category(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_counter_description(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_counter_unit(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_counter_scope(const gpu_core_profile *profile, long index);
const char *gpu_core_profile_counter_storage(const gpu_core_profile *profile, long index);

/* ---- Device copy bandwidth (GPU.measure_bandwidth / GPU.measured_bandwidth) ---- */

long    gpu_core_measure_bandwidth(int64_t bytes, long iterations, long want_timestamps);
int64_t gpu_core_bw_last_bytes(void);
int64_t gpu_core_bw_last_transferred(void);
long    gpu_core_bw_last_iterations(void);
double  gpu_core_bw_last_time_us(void);
long    gpu_core_bw_last_valid(void);
double  gpu_core_bw_last_gb_s(void);
long    gpu_core_bw_last_clock_gpu(void);

long    gpu_core_measured_bandwidth_valid(void);
double  gpu_core_measured_bandwidth(void);

/* ---- Hardware performance counters (GPU.counters) ---- */

long        gpu_core_counters_query(void);
long        gpu_core_counters_supported(void);
const char *gpu_core_counters_reason(void);
long        gpu_core_counters_count(void);
long        gpu_core_counters_index(long index);
const char *gpu_core_counters_name(long index);
const char *gpu_core_counters_category(long index);
const char *gpu_core_counters_description(long index);
const char *gpu_core_counters_unit(long index);
const char *gpu_core_counters_scope(long index);
const char *gpu_core_counters_storage(long index);

/* ---- Benchmarking (GPU.benchmark) ---- */

long            gpu_core_bench_begin(long n, long warmup, long want_timestamps);
long            gpu_core_bench_warmup_done(void);
void            gpu_core_bench_iter_begin(void);
long            gpu_core_bench_iter_end(long iter_index);
void            gpu_core_bench_abort(void);
gpu_core_bench *gpu_core_bench_finish(void);
void            gpu_core_bench_release(gpu_core_bench *bench);

long        gpu_core_bench_n(const gpu_core_bench *bench);
long        gpu_core_bench_warmup(const gpu_core_bench *bench);
const char *gpu_core_bench_device(const gpu_core_bench *bench);
long        gpu_core_bench_has_gpu(const gpu_core_bench *bench);
const char *gpu_core_bench_to_s(gpu_core_bench *bench);
long        gpu_core_bench_samples(const gpu_core_bench *bench, long is_gpu);
double      gpu_core_bench_mean_us(const gpu_core_bench *bench, long is_gpu);
double      gpu_core_bench_stddev_us(const gpu_core_bench *bench, long is_gpu);
double      gpu_core_bench_min_us(const gpu_core_bench *bench, long is_gpu);
double      gpu_core_bench_median_us(const gpu_core_bench *bench, long is_gpu);
double      gpu_core_bench_max_us(const gpu_core_bench *bench, long is_gpu);
double      gpu_core_bench_time_us_at(const gpu_core_bench *bench, long is_gpu, long index);

/* ---- Test hook (test/capi only) ---- */

int gpu_profile_test_set_timestamps(const uint64_t *ts, uint32_t count,
                                    float period, uint32_t valid_bits);

#ifdef __cplusplus
}
#endif

#endif
