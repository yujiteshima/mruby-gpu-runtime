/* gpu_profile_internal.h -- private types and helpers shared inside src/core/
 * between gpu_profile_core.c, gpu_profile_html.c, and future profiler modules.
 *
 * Plain C only; never included by bindings or sibling gems.
 */
#ifndef GPU_PROFILE_INTERNAL_H
#define GPU_PROFILE_INTERNAL_H

#include "gpu_core_internal.h"
#include "gpu_profile_core.h"

#define PROF_NOT_RUN UINT32_MAX
#define PROF_MAX_BUF_IDS 8
#define PROF_LABEL_MAX 40

typedef enum {
  PROF_MEM_ALLOC_MISS = 0,
  PROF_MEM_ALLOC_HIT  = 1,
  PROF_MEM_FREE_POOL  = 2,
  PROF_MEM_FREE_DEV   = 3,
} ProfMemKind;

typedef enum {
  PROF_BOTTLENECK_NONE = 0,
  PROF_BOTTLENECK_MEMORY_BOUND = 1,
  PROF_BOTTLENECK_LAUNCH_BOUND = 2,
  PROF_BOTTLENECK_COMPUTE_BOUND = 3,
} ProfBottleneck;

typedef struct {
  char  *data;
  size_t len;
  size_t cap;
  int    oom;
} ProfStrBuf;

typedef struct {
  uint32_t label;
  uint32_t source;
  uint32_t batch;
  uint32_t query;
  uint32_t groups[3];
  uint64_t record_start;
  uint64_t record_end;
  uint64_t start, end;
  uint64_t bytes;
  uint64_t elem_count;
  uint64_t elem_bytes;
  uint64_t buf_ids[PROF_MAX_BUF_IDS];
  uint32_t nbuf_ids;
  uint8_t  same_size;
  uint8_t  buf_ids_trunc;
  uint8_t  gpu;
  uint8_t  bottleneck;
  char    *hint;
} ProfDispatch;

typedef struct {
  GpuFlushReason reason;
  uint32_t dispatches;
  uint64_t start, end;
  uint64_t gpu_ns;
  uint8_t  gpu;
  uint8_t  failed;
} ProfBatch;

typedef struct {
  uint64_t bytes;
  uint64_t start, end;
} ProfTransfer;

typedef struct {
  uint64_t time_ns;
  uint64_t size;
  uint64_t allocated;
  uint64_t live_bytes;
  uint64_t pool_bytes;
  uint32_t source;
  uint8_t  kind;
} ProfMemEvent;

typedef struct {
  uint64_t start, end;
  uint64_t bytes_before;
  uint64_t bytes_after;
  uint64_t graveyard_bytes;
  uint32_t buffers_before;
  uint32_t buffers_after;
  uint8_t  retry;
} ProfGcEvent;

typedef struct {
  uint32_t source;
  uint32_t count;
  uint32_t pool_hits;
  uint32_t pool_misses;
  uint64_t total_bytes;
  uint64_t max_bytes;
} ProfAllocSite;

typedef struct {
  uint32_t label;
  uint32_t count;
  uint64_t time_ns;
  uint64_t bytes;
  double   bw_gb_s;
  int      bw_ok;
  double   ratio;
  int      ratio_ok;
  uint8_t  bottleneck;
  char    *hint;
} ProfRooflineOp;

typedef struct {
  uint32_t index;
  char    *name;
  char    *category;
  char    *description;
  const char *unit;
  const char *scope;
  const char *storage;
} ProfCounterInfo;

typedef struct {
  uint32_t start;
  uint32_t count;
  uint32_t batch;
  uint64_t elements;
  uint64_t bytes;
  uint64_t time_ns;
} FusionRun;

struct gpu_core_profile {
  ProfDispatch    *d; uint32_t nd;
  ProfBatch       *b; uint32_t nb;
  ProfTransfer    *t; uint32_t nt;
  ProfMemEvent    *m; uint32_t nm;
  ProfGcEvent     *g; uint32_t ng;
  ProfAllocSite   *sites; uint32_t nsites;
  ProfRooflineOp  *rops;  uint32_t nrops;
  char           **warnings; uint32_t nwarnings;
  char           **l; uint32_t nl;
  char           **src; uint32_t nsrc;
  FusionRun       *f; uint32_t nf;
  uint64_t start, end;
  uint64_t mem_start_live, mem_start_pool;
  uint64_t mem_end_live, mem_end_pool;
  uint64_t mem_peak_total, mem_peak_live;
  uint32_t mem_allocs, mem_frees;
  uint64_t mem_alloc_bytes;
  uint32_t mem_pool_hits, mem_pool_misses;
  uint64_t gc_total_ns, gc_max_ns;
  uint32_t roof_counts[4];
  int      timestamps;
  int      asked;
  float    period;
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
  char *table_cache;
  char *trace_cache;
  char *html_cache;
  char *json_cache;
  char *inspect_cache;
};

/* Helpers exported across profiler core translation units. */
int         gpu_prof_isfinite(double x);
void        gpu_prof_sb_init(ProfStrBuf *sb, size_t initial_cap);
void        gpu_prof_sb_cat(ProfStrBuf *sb, const char *s, size_t n);
void        gpu_prof_sb_cat_cstr(ProfStrBuf *sb, const char *s);
void        gpu_prof_sb_catf(ProfStrBuf *sb, const char *fmt, ...) GPU_CORE_PRINTF(2, 3);
char       *gpu_prof_sb_finish(ProfStrBuf *sb);
void        gpu_prof_sb_json_str(ProfStrBuf *sb, const char *prefix, const char *str);
void        gpu_prof_sb_json_str_or_null(ProfStrBuf *sb, const char *str);
void        gpu_prof_sb_json_float_or_null(ProfStrBuf *sb, double v, int ok);
const char *gpu_prof_us_fmt(char *out, size_t size, uint64_t ns);
const char *gpu_prof_reason_name(GpuFlushReason r);
const char *gpu_prof_bottleneck_name(uint8_t b);
const char *gpu_prof_mem_kind_name(uint8_t k);
const char *gpu_prof_clock_words(const gpu_core_profile *r);
const char *gpu_prof_label_of(const gpu_core_profile *r, const ProfDispatch *d);
const char *gpu_prof_source_of(const gpu_core_profile *r, const ProfDispatch *d);
uint64_t    gpu_prof_since(const gpu_core_profile *r, uint64_t t);
uint32_t    gpu_prof_fusion_group_of(const gpu_core_profile *r, uint32_t idx);
double      gpu_prof_dispatch_bw(const ProfDispatch *d, int *ok_out);
double      gpu_prof_ratio_to_peak(double bw, int bw_ok, const gpu_core_profile *r, int *ok_out);
int         gpu_prof_build_roofline(gpu_core_profile *r);
int         gpu_prof_build_memory_diagnostics(gpu_core_profile *r);
const char *gpu_prof_static_counter_unit(const char *s);
const char *gpu_prof_static_counter_scope(const char *s);
const char *gpu_prof_static_counter_storage(const char *s);

#endif
