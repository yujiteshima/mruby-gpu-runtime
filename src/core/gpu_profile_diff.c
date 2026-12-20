/* gpu_profile_diff.c -- JSON snapshot export/load and GPU::Profile.diff.
 *
 * Provides:
 *  - Versioned JSON snapshot export (#to_json, #write_json) and strict plain-C
 *    deserialization (.from_json, .load_json) reconstructing a full
 *    gpu_core_profile handle so profiles captured in separate runs or on
 *    different devices can be inspected, rendered, and diffed directly.
 *  - GPU::Profile.diff(before, after): aligns operations, Ruby source lines,
 *    wait reasons, and memory/pool/GC statistics, returning both structured
 *    accessors and a readable formatted text diff table.
 *
 * Plain C only; no mruby header, no Spinel header, no <math.h>.
 */
#include "gpu_profile_internal.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define sb_init     gpu_prof_sb_init
#define sb_cat      gpu_prof_sb_cat
#define sb_cat_cstr gpu_prof_sb_cat_cstr
#define sb_catf     gpu_prof_sb_catf
#define sb_finish   gpu_prof_sb_finish

#define SNAPSHOT_SCHEMA "mruby-gpu-profile/1"
#define JSON_MAX_DEPTH  32

static char *dup_str(const char *s) {
  if (!s) return NULL;
  size_t n = strlen(s) + 1;
  char *p = malloc(n);
  if (p) memcpy(p, s, n);
  return p;
}

static int grow_arr(void **p, uint32_t *cap, size_t elem) {
  uint64_t n = *cap ? (uint64_t)*cap * 2 : 32;
  if (n > UINT32_MAX || n > SIZE_MAX / elem) return 0;
  void *q = realloc(*p, (size_t)n * elem);
  if (!q) return 0;
  *p = q;
  *cap = (uint32_t)n;
  return 1;
}
#define ARR_ROOM(arr, len, cap) ((len) < (cap) || grow_arr((void **)&(arr), &(cap), sizeof(*(arr))))

static int64_t clamp_i64(uint64_t v) {
  return v > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)v;
}

static int64_t sub_i64(uint64_t after, uint64_t before) {
  if (after >= before) {
    uint64_t d = after - before;
    return d > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)d;
  }
  uint64_t d = before - after;
  return d > (uint64_t)INT64_MAX ? -INT64_MAX : -(int64_t)d;
}

static uint64_t add_sat(uint64_t a, uint64_t b) {
  return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

/* ---- Snapshot JSON serialization ---- */

static void sb_json_double_exact(ProfStrBuf *sb, double v, int ok) {
  if (ok && gpu_prof_isfinite(v)) sb_catf(sb, "%.17g", v);
  else sb_cat_cstr(sb, "null");
}

const char *gpu_core_profile_to_json(gpu_core_profile *r) {
  if (!r) return "{}";
  if (r->json_cache) return r->json_cache;

  ProfStrBuf sb;
  sb_init(&sb, 2048 + (size_t)(r->nd + r->nb + r->nt + r->nm + r->ng) * 160);

  sb_cat_cstr(&sb, "{\"schema\":\"" SNAPSHOT_SCHEMA "\",\"device\":");
  gpu_prof_sb_json_str(&sb, NULL, r->device);
  sb_catf(&sb, ",\"clock\":\"%s\",\"asked_timestamps\":%s,\"duration_ns\":%llu,\"timestamp_period_ns\":",
          r->timestamps ? "gpu" : "cpu",
          r->asked ? "true" : "false",
          (unsigned long long)(r->end > r->start ? r->end - r->start : 0));
  sb_json_double_exact(&sb, (double)r->period, gpu_prof_isfinite((double)r->period));
  sb_catf(&sb, ",\"timestamp_valid_bits\":%u,\"lost\":%llu,\"measured_bandwidth_gb_s\":",
          (unsigned)r->valid_bits, (unsigned long long)r->lost);
  sb_json_double_exact(&sb, r->bw_gb_s, r->bw_valid && r->bw_gb_s > 0.0);
  sb_cat_cstr(&sb, ",\"measured_bandwidth_clock\":");
  gpu_prof_sb_json_str_or_null(&sb, r->bw_valid ? (r->bw_gpu ? "gpu" : "cpu") : NULL);

  sb_cat_cstr(&sb, ",\"dispatches\":[");
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_cat_cstr(&sb, "{\"label\":");
    gpu_prof_sb_json_str(&sb, NULL, gpu_prof_label_of(r, d));
    sb_cat_cstr(&sb, ",\"source\":");
    gpu_prof_sb_json_str_or_null(&sb, gpu_prof_source_of(r, d));
    if (d->batch == PROF_NOT_RUN) {
      sb_cat_cstr(&sb, ",\"batch\":null,\"clock\":null");
    } else {
      sb_catf(&sb, ",\"batch\":%u,\"clock\":\"%s\"", (unsigned)d->batch, d->gpu ? "gpu" : "cpu");
    }
    sb_catf(&sb, ",\"groups\":[%u,%u,%u],\"bytes\":%llu,\"record_start_ns\":%llu,\"record_end_ns\":%llu,\"start_ns\":%llu,\"end_ns\":%llu}",
            (unsigned)d->groups[0], (unsigned)d->groups[1], (unsigned)d->groups[2],
            (unsigned long long)d->bytes,
            (unsigned long long)gpu_prof_since(r, d->record_start),
            (unsigned long long)gpu_prof_since(r, d->record_end),
            (unsigned long long)(d->batch == PROF_NOT_RUN ? 0 : gpu_prof_since(r, d->start)),
            (unsigned long long)(d->batch == PROF_NOT_RUN ? 0 : gpu_prof_since(r, d->end)));
  }

  sb_cat_cstr(&sb, "],\"waits\":[");
  for (uint32_t i = 0; i < r->nb; i++) {
    const ProfBatch *b = &r->b[i];
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"reason\":\"%s\",\"dispatches\":%u,\"start_ns\":%llu,\"end_ns\":%llu,\"gpu_ns\":",
            gpu_prof_reason_name(b->reason), (unsigned)b->dispatches,
            (unsigned long long)gpu_prof_since(r, b->start),
            (unsigned long long)gpu_prof_since(r, b->end));
    if (b->gpu) sb_catf(&sb, "%llu", (unsigned long long)b->gpu_ns);
    else sb_cat_cstr(&sb, "null");
    sb_catf(&sb, ",\"failed\":%s}", b->failed ? "true" : "false");
  }

  sb_cat_cstr(&sb, "],\"transfers\":[");
  for (uint32_t i = 0; i < r->nt; i++) {
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"bytes\":%llu,\"start_ns\":%llu,\"end_ns\":%llu}",
            (unsigned long long)r->t[i].bytes,
            (unsigned long long)gpu_prof_since(r, r->t[i].start),
            (unsigned long long)gpu_prof_since(r, r->t[i].end));
  }

  sb_cat_cstr(&sb, "],\"fusion_suggestions\":[");
  for (uint32_t i = 0; i < r->nf; i++) {
    const FusionRun *fr = &r->f[i];
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"start\":%u,\"count\":%u,\"batch\":%u,\"elements\":%llu,\"bytes\":",
            (unsigned)fr->start, (unsigned)fr->count, (unsigned)fr->batch,
            (unsigned long long)fr->elements);
    if (fr->bytes > 0) sb_catf(&sb, "%llu", (unsigned long long)fr->bytes);
    else sb_cat_cstr(&sb, "null");
    sb_catf(&sb, ",\"time_ns\":%llu}", (unsigned long long)fr->time_ns);
  }

  sb_catf(&sb, "],\"memory\":{\"start_live_bytes\":%llu,\"start_pool_bytes\":%llu,\"end_live_bytes\":%llu,\"end_pool_bytes\":%llu,\"events\":[",
          (unsigned long long)r->mem_start_live, (unsigned long long)r->mem_start_pool,
          (unsigned long long)r->mem_end_live, (unsigned long long)r->mem_end_pool);
  for (uint32_t i = 0; i < r->nm; i++) {
    const ProfMemEvent *e = &r->m[i];
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"time_ns\":%llu,\"kind\":\"%s\",\"size\":%llu,\"allocated\":%llu,\"live_bytes\":%llu,\"pool_bytes\":%llu,\"source\":",
            (unsigned long long)gpu_prof_since(r, e->time_ns),
            gpu_prof_mem_kind_name(e->kind),
            (unsigned long long)e->size, (unsigned long long)e->allocated,
            (unsigned long long)e->live_bytes, (unsigned long long)e->pool_bytes);
    gpu_prof_sb_json_str_or_null(&sb, e->source < r->nsrc ? r->src[e->source] : NULL);
    sb_cat_cstr(&sb, "}");
  }
  sb_cat_cstr(&sb, "],\"gc_events\":[");
  for (uint32_t i = 0; i < r->ng; i++) {
    const ProfGcEvent *g = &r->g[i];
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"reason\":\"%s\",\"start_ns\":%llu,\"end_ns\":%llu,\"bytes_before\":%llu,\"bytes_after\":%llu,\"graveyard_bytes\":%llu,\"buffers_before\":%u,\"buffers_after\":%u}",
            g->retry ? "oom_retry" : "threshold",
            (unsigned long long)gpu_prof_since(r, g->start),
            (unsigned long long)gpu_prof_since(r, g->end),
            (unsigned long long)g->bytes_before, (unsigned long long)g->bytes_after,
            (unsigned long long)g->graveyard_bytes,
            (unsigned)g->buffers_before, (unsigned)g->buffers_after);
  }

  sb_catf(&sb, "]},\"counters\":{\"supported\":%s,\"reason\":",
          r->counters_supported ? "true" : "false");
  gpu_prof_sb_json_str_or_null(&sb, r->counters_reason);
  sb_cat_cstr(&sb, ",\"counters\":[");
  for (uint32_t i = 0; i < r->ncounters; i++) {
    if (i > 0) sb_cat_cstr(&sb, ",");
    sb_catf(&sb, "{\"index\":%u,\"name\":", (unsigned)r->counters[i].index);
    gpu_prof_sb_json_str_or_null(&sb, r->counters[i].name);
    sb_cat_cstr(&sb, ",\"category\":");
    gpu_prof_sb_json_str_or_null(&sb, r->counters[i].category);
    sb_cat_cstr(&sb, ",\"description\":");
    gpu_prof_sb_json_str_or_null(&sb, r->counters[i].description);
    sb_cat_cstr(&sb, ",\"unit\":");
    gpu_prof_sb_json_str_or_null(&sb, r->counters[i].unit);
    sb_cat_cstr(&sb, ",\"scope\":");
    gpu_prof_sb_json_str_or_null(&sb, r->counters[i].scope);
    sb_cat_cstr(&sb, ",\"storage\":");
    gpu_prof_sb_json_str_or_null(&sb, r->counters[i].storage);
    sb_cat_cstr(&sb, "}");
  }
  sb_cat_cstr(&sb, "]}}\n");

  r->json_cache = sb_finish(&sb);
  if (!r->json_cache) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile#to_json: out of host memory");
    return NULL;
  }
  return r->json_cache;
}

long gpu_core_profile_write_json(gpu_core_profile *r, const char *path) {
  if (!r || !path) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU::Profile#write_json: missing path");
  }
  const char *json = gpu_core_profile_to_json(r);
  if (!json) return -1;
  FILE *f = fopen(path, "wb");
  if (!f) {
    int saved = errno;
    errno = saved;
    return gpu_core_fail(GPU_CORE_IO, "GPU::Profile#write_json(%.400s)", path);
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
    return gpu_core_fail(GPU_CORE_IO, "GPU::Profile#write_json(%.400s)", path);
  }
  return 0;
}

/* ---- Strict plain-C JSON parser for snapshot deserialization ---- */

typedef struct {
  const char *s;
  size_t      len;
  size_t      pos;
  int         depth;
  int         oom;
  char        err[256];
} JsonP;

static void j_err(JsonP *p, const char *msg) {
  if (!p->err[0]) {
    snprintf(p->err, sizeof(p->err), "GPU::Profile.from_json: %s (at byte %zu)", msg, p->pos);
  }
}

static void j_ws(JsonP *p) {
  while (p->pos < p->len) {
    char c = p->s[p->pos];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
    else break;
  }
}

static int j_peek(JsonP *p) {
  j_ws(p);
  return p->pos < p->len ? (unsigned char)p->s[p->pos] : -1;
}

static int j_consume(JsonP *p, char ch) {
  j_ws(p);
  if (p->pos < p->len && p->s[p->pos] == ch) {
    p->pos++;
    return 1;
  }
  return 0;
}

static int hex_val(int c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static int j_hex4(JsonP *p, uint32_t *out) {
  if (p->pos + 4 > p->len) { j_err(p, "truncated \\uXXXX escape"); return 0; }
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    int h = hex_val((unsigned char)p->s[p->pos++]);
    if (h < 0) { j_err(p, "invalid \\uXXXX escape"); return 0; }
    v = (v << 4) | (uint32_t)h;
  }
  *out = v;
  return 1;
}

static void sb_append_utf8(ProfStrBuf *sb, uint32_t cp) {
  char out[4];
  if (cp < 0x80) {
    out[0] = (char)cp;
    sb_cat(sb, out, 1);
  } else if (cp < 0x800) {
    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 0x3F));
    sb_cat(sb, out, 2);
  } else if (cp < 0x10000) {
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    sb_cat(sb, out, 3);
  } else {
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    sb_cat(sb, out, 4);
  }
}

static int j_string(JsonP *p, char **out) {
  *out = NULL;
  if (!j_consume(p, '"')) { j_err(p, "expected string"); return 0; }
  ProfStrBuf sb;
  sb_init(&sb, 64);
  while (p->pos < p->len) {
    unsigned char c = (unsigned char)p->s[p->pos++];
    if (c == '"') {
      char *res = sb_finish(&sb);
      if (!res) { p->oom = 1; return 0; }
      *out = res;
      return 1;
    }
    if (c < 0x20) {
      free(sb_finish(&sb));
      j_err(p, "unescaped control character in string");
      return 0;
    }
    if (c == '\\') {
      if (p->pos >= p->len) { free(sb_finish(&sb)); j_err(p, "unterminated escape"); return 0; }
      char e = p->s[p->pos++];
      switch (e) {
        case '"':  sb_cat(&sb, "\"", 1); break;
        case '\\': sb_cat(&sb, "\\", 1); break;
        case '/':  sb_cat(&sb, "/", 1);  break;
        case 'b':  sb_cat(&sb, "\b", 1); break;
        case 'f':  sb_cat(&sb, "\f", 1); break;
        case 'n':  sb_cat(&sb, "\n", 1); break;
        case 'r':  sb_cat(&sb, "\r", 1); break;
        case 't':  sb_cat(&sb, "\t", 1); break;
        case 'u': {
          uint32_t cp = 0;
          if (!j_hex4(p, &cp)) { free(sb_finish(&sb)); return 0; }
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (p->pos + 2 <= p->len && p->s[p->pos] == '\\' && p->s[p->pos + 1] == 'u') {
              p->pos += 2;
              uint32_t low = 0;
              if (!j_hex4(p, &low)) { free(sb_finish(&sb)); return 0; }
              if (low >= 0xDC00 && low <= 0xDFFF) {
                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
              }
            }
          }
          sb_append_utf8(&sb, cp);
          break;
        }
        default:
          free(sb_finish(&sb));
          j_err(p, "invalid escape sequence");
          return 0;
      }
    } else {
      sb_cat(&sb, (const char *)&c, 1);
    }
    if (sb.oom) { free(sb_finish(&sb)); p->oom = 1; return 0; }
  }
  free(sb_finish(&sb));
  j_err(p, "unterminated string");
  return 0;
}

static int j_null(JsonP *p) {
  j_ws(p);
  if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
    p->pos += 4;
    return 1;
  }
  return 0;
}

static int j_bool(JsonP *p, int *out) {
  j_ws(p);
  if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
    p->pos += 4;
    *out = 1;
    return 1;
  }
  if (p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
    p->pos += 5;
    *out = 0;
    return 1;
  }
  j_err(p, "expected boolean");
  return 0;
}

static int j_str_or_null(JsonP *p, char **out) {
  *out = NULL;
  if (j_null(p)) return 1;
  return j_string(p, out);
}

static int j_scan_number(JsonP *p, size_t *start_out, size_t *end_out, int *is_float_out) {
  j_ws(p);
  size_t start = p->pos;
  int is_float = 0;
  if (p->pos < p->len && p->s[p->pos] == '-') p->pos++;
  if (p->pos >= p->len) { j_err(p, "expected number"); return 0; }
  if (p->s[p->pos] == '0') {
    p->pos++;
  } else if (p->s[p->pos] >= '1' && p->s[p->pos] <= '9') {
    while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') p->pos++;
  } else {
    j_err(p, "invalid number");
    return 0;
  }
  if (p->pos < p->len && p->s[p->pos] == '.') {
    is_float = 1;
    p->pos++;
    if (p->pos >= p->len || p->s[p->pos] < '0' || p->s[p->pos] > '9') {
      j_err(p, "expected digit after decimal point");
      return 0;
    }
    while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') p->pos++;
  }
  if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
    is_float = 1;
    p->pos++;
    if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
    if (p->pos >= p->len || p->s[p->pos] < '0' || p->s[p->pos] > '9') {
      j_err(p, "expected digit in exponent");
      return 0;
    }
    while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') p->pos++;
  }
  *start_out = start;
  *end_out = p->pos;
  *is_float_out = is_float;
  return 1;
}

static int j_u64(JsonP *p, uint64_t *out) {
  size_t s = 0, e = 0;
  int is_fl = 0;
  if (!j_scan_number(p, &s, &e, &is_fl)) return 0;
  if (p->s[s] == '-' || is_fl) { j_err(p, "expected non-negative integer"); return 0; }
  uint64_t v = 0;
  for (size_t i = s; i < e; i++) {
    uint64_t d = (uint64_t)(p->s[i] - '0');
    if (v > (UINT64_MAX - d) / 10) { j_err(p, "integer overflow"); return 0; }
    v = v * 10 + d;
  }
  *out = v;
  return 1;
}

static int j_double(JsonP *p, double *out) {
  size_t s = 0, e = 0;
  int is_fl = 0;
  if (!j_scan_number(p, &s, &e, &is_fl)) return 0;
  char buf[128];
  size_t n = e - s;
  if (n >= sizeof(buf)) { j_err(p, "number too long"); return 0; }
  memcpy(buf, p->s + s, n);
  buf[n] = '\0';
  char *endp = NULL;
  double v = strtod(buf, &endp);
  if (!endp || *endp != '\0' || !gpu_prof_isfinite(v)) {
    j_err(p, "invalid floating-point number");
    return 0;
  }
  *out = v;
  return 1;
}

static int j_skip_value(JsonP *p);

static int j_skip_value(JsonP *p) {
  int c = j_peek(p);
  if (c < 0) { j_err(p, "unexpected end of input"); return 0; }
  if (c == '"') {
    char *tmp = NULL;
    if (!j_string(p, &tmp)) return 0;
    free(tmp);
    return 1;
  }
  if (c == 't' || c == 'f') {
    int b = 0;
    return j_bool(p, &b);
  }
  if (c == 'n') {
    if (!j_null(p)) { j_err(p, "invalid literal"); return 0; }
    return 1;
  }
  if (c == '-' || (c >= '0' && c <= '9')) {
    size_t s, e; int f;
    return j_scan_number(p, &s, &e, &f);
  }
  if (c == '[') {
    if (++p->depth > JSON_MAX_DEPTH) { j_err(p, "nesting too deep"); return 0; }
    p->pos++;
    if (j_consume(p, ']')) { p->depth--; return 1; }
    for (;;) {
      if (!j_skip_value(p)) return 0;
      if (j_consume(p, ',')) continue;
      if (j_consume(p, ']')) { p->depth--; return 1; }
      j_err(p, "expected ',' or ']'");
      return 0;
    }
  }
  if (c == '{') {
    if (++p->depth > JSON_MAX_DEPTH) { j_err(p, "nesting too deep"); return 0; }
    p->pos++;
    if (j_consume(p, '}')) { p->depth--; return 1; }
    for (;;) {
      char *k = NULL;
      if (!j_string(p, &k)) return 0;
      free(k);
      if (!j_consume(p, ':')) { j_err(p, "expected ':'"); return 0; }
      if (!j_skip_value(p)) return 0;
      if (j_consume(p, ',')) continue;
      if (j_consume(p, '}')) { p->depth--; return 1; }
      j_err(p, "expected ',' or '}'");
      return 0;
    }
  }
  j_err(p, "unexpected token");
  return 0;
}

typedef struct {
  gpu_core_profile *r;
  uint32_t cd, cb, ct, cf, cm, cg, cl, csrc, cc;
} ProfBuilder;

static uint32_t pb_intern(char ***arr, uint32_t *len, uint32_t *cap, const char *s, int *oom) {
  if (!s) return PROF_NOT_RUN;
  for (uint32_t i = 0; i < *len; i++) {
    if (strcmp((*arr)[i], s) == 0) return i;
  }
  if (!ARR_ROOM(*arr, *len, *cap)) { *oom = 1; return PROF_NOT_RUN; }
  char *cp = dup_str(s);
  if (!cp) { *oom = 1; return PROF_NOT_RUN; }
  (*arr)[*len] = cp;
  return (*len)++;
}

static GpuFlushReason parse_reason(const char *s) {
  if (!s) return GPU_FLUSH_SYNC;
  for (unsigned i = 0; i < GPU_FLUSH_REASON_COUNT; i++) {
    if (strcmp(s, gpu_prof_reason_name((GpuFlushReason)i)) == 0) return (GpuFlushReason)i;
  }
  return GPU_FLUSH_SYNC;
}

static uint8_t parse_mem_kind(const char *s) {
  if (!s) return PROF_MEM_ALLOC_MISS;
  if (strcmp(s, "alloc_hit") == 0) return PROF_MEM_ALLOC_HIT;
  if (strcmp(s, "free_pool") == 0) return PROF_MEM_FREE_POOL;
  if (strcmp(s, "free_device") == 0) return PROF_MEM_FREE_DEV;
  return PROF_MEM_ALLOC_MISS;
}

static int parse_dispatches_arr(JsonP *p, ProfBuilder *pb) {
  if (!j_consume(p, '[')) { j_err(p, "dispatches must be an array"); return 0; }
  if (j_consume(p, ']')) return 1;
  for (;;) {
    if (!j_consume(p, '{')) { j_err(p, "dispatch entry must be an object"); return 0; }
    if (!ARR_ROOM(pb->r->d, pb->r->nd, pb->cd)) { p->oom = 1; return 0; }
    ProfDispatch *d = &pb->r->d[pb->r->nd++];
    memset(d, 0, sizeof(*d));
    d->label = PROF_NOT_RUN;
    d->source = PROF_NOT_RUN;
    d->batch = PROF_NOT_RUN;
    if (!j_consume(p, '}')) {
      for (;;) {
        char *k = NULL;
        if (!j_string(p, &k)) return 0;
        if (!j_consume(p, ':')) { free(k); j_err(p, "expected ':'"); return 0; }
        int ok = 1;
        if (strcmp(k, "label") == 0) {
          char *v = NULL;
          ok = j_string(p, &v);
          if (ok) d->label = pb_intern(&pb->r->l, &pb->r->nl, &pb->cl, v, &p->oom);
          free(v);
        } else if (strcmp(k, "source") == 0) {
          char *v = NULL;
          ok = j_str_or_null(p, &v);
          if (ok && v) d->source = pb_intern(&pb->r->src, &pb->r->nsrc, &pb->csrc, v, &p->oom);
          free(v);
        } else if (strcmp(k, "batch") == 0) {
          if (j_null(p)) { d->batch = PROF_NOT_RUN; }
          else { uint64_t v = 0; ok = j_u64(p, &v); d->batch = (uint32_t)v; }
        } else if (strcmp(k, "clock") == 0) {
          char *v = NULL;
          ok = j_str_or_null(p, &v);
          if (ok && v && strcmp(v, "gpu") == 0) d->gpu = 1;
          free(v);
        } else if (strcmp(k, "groups") == 0) {
          ok = j_consume(p, '[');
          for (int g = 0; ok && g < 3; g++) {
            uint64_t v = 0;
            if (g > 0 && !j_consume(p, ',')) { ok = 0; j_err(p, "groups needs 3 ints"); break; }
            ok = j_u64(p, &v);
            d->groups[g] = (uint32_t)v;
          }
          if (ok && !j_consume(p, ']')) { ok = 0; j_err(p, "expected ']' after groups"); }
        } else if (strcmp(k, "bytes") == 0) {
          ok = j_u64(p, &d->bytes);
        } else if (strcmp(k, "record_start_ns") == 0) {
          ok = j_u64(p, &d->record_start);
        } else if (strcmp(k, "record_end_ns") == 0) {
          ok = j_u64(p, &d->record_end);
        } else if (strcmp(k, "start_ns") == 0) {
          ok = j_u64(p, &d->start);
        } else if (strcmp(k, "end_ns") == 0) {
          ok = j_u64(p, &d->end);
        } else {
          ok = j_skip_value(p);
        }
        free(k);
        if (!ok || p->oom) return 0;
        if (j_consume(p, ',')) continue;
        if (j_consume(p, '}')) break;
        j_err(p, "expected ',' or '}' in dispatch");
        return 0;
      }
    }
    if (d->label == PROF_NOT_RUN) {
      d->label = pb_intern(&pb->r->l, &pb->r->nl, &pb->cl, "unnamed", &p->oom);
      if (p->oom) return 0;
    }
    if (d->end < d->start) d->end = d->start;
    if (d->record_end < d->record_start) d->record_end = d->record_start;
    if (j_consume(p, ',')) continue;
    if (j_consume(p, ']')) return 1;
    j_err(p, "expected ',' or ']' in dispatches");
    return 0;
  }
}

static int parse_waits_arr(JsonP *p, ProfBuilder *pb) {
  if (!j_consume(p, '[')) { j_err(p, "waits must be an array"); return 0; }
  if (j_consume(p, ']')) return 1;
  for (;;) {
    if (!j_consume(p, '{')) { j_err(p, "wait entry must be an object"); return 0; }
    if (!ARR_ROOM(pb->r->b, pb->r->nb, pb->cb)) { p->oom = 1; return 0; }
    ProfBatch *b = &pb->r->b[pb->r->nb++];
    memset(b, 0, sizeof(*b));
    if (!j_consume(p, '}')) {
      for (;;) {
        char *k = NULL;
        if (!j_string(p, &k)) return 0;
        if (!j_consume(p, ':')) { free(k); j_err(p, "expected ':'"); return 0; }
        int ok = 1;
        if (strcmp(k, "reason") == 0) {
          char *v = NULL;
          ok = j_string(p, &v);
          if (ok) b->reason = parse_reason(v);
          free(v);
        } else if (strcmp(k, "dispatches") == 0) {
          uint64_t v = 0; ok = j_u64(p, &v); b->dispatches = (uint32_t)v;
        } else if (strcmp(k, "start_ns") == 0) {
          ok = j_u64(p, &b->start);
        } else if (strcmp(k, "end_ns") == 0) {
          ok = j_u64(p, &b->end);
        } else if (strcmp(k, "gpu_ns") == 0) {
          if (j_null(p)) { b->gpu = 0; b->gpu_ns = 0; }
          else { ok = j_u64(p, &b->gpu_ns); b->gpu = 1; }
        } else if (strcmp(k, "failed") == 0) {
          int v = 0; ok = j_bool(p, &v); b->failed = v ? 1 : 0;
        } else {
          ok = j_skip_value(p);
        }
        free(k);
        if (!ok || p->oom) return 0;
        if (j_consume(p, ',')) continue;
        if (j_consume(p, '}')) break;
        j_err(p, "expected ',' or '}' in wait");
        return 0;
      }
    }
    if (b->end < b->start) b->end = b->start;
    if (j_consume(p, ',')) continue;
    if (j_consume(p, ']')) return 1;
    j_err(p, "expected ',' or ']' in waits");
    return 0;
  }
}

static int parse_transfers_arr(JsonP *p, ProfBuilder *pb) {
  if (!j_consume(p, '[')) { j_err(p, "transfers must be an array"); return 0; }
  if (j_consume(p, ']')) return 1;
  for (;;) {
    if (!j_consume(p, '{')) { j_err(p, "transfer entry must be an object"); return 0; }
    if (!ARR_ROOM(pb->r->t, pb->r->nt, pb->ct)) { p->oom = 1; return 0; }
    ProfTransfer *t = &pb->r->t[pb->r->nt++];
    memset(t, 0, sizeof(*t));
    if (!j_consume(p, '}')) {
      for (;;) {
        char *k = NULL;
        if (!j_string(p, &k)) return 0;
        if (!j_consume(p, ':')) { free(k); j_err(p, "expected ':'"); return 0; }
        int ok = 1;
        if (strcmp(k, "bytes") == 0) ok = j_u64(p, &t->bytes);
        else if (strcmp(k, "start_ns") == 0) ok = j_u64(p, &t->start);
        else if (strcmp(k, "end_ns") == 0) ok = j_u64(p, &t->end);
        else ok = j_skip_value(p);
        free(k);
        if (!ok || p->oom) return 0;
        if (j_consume(p, ',')) continue;
        if (j_consume(p, '}')) break;
        j_err(p, "expected ',' or '}' in transfer");
        return 0;
      }
    }
    if (t->end < t->start) t->end = t->start;
    if (j_consume(p, ',')) continue;
    if (j_consume(p, ']')) return 1;
    j_err(p, "expected ',' or ']' in transfers");
    return 0;
  }
}

static int parse_fusions_arr(JsonP *p, ProfBuilder *pb) {
  if (!j_consume(p, '[')) { j_err(p, "fusion_suggestions must be an array"); return 0; }
  if (j_consume(p, ']')) return 1;
  for (;;) {
    if (!j_consume(p, '{')) { j_err(p, "fusion entry must be an object"); return 0; }
    if (!ARR_ROOM(pb->r->f, pb->r->nf, pb->cf)) { p->oom = 1; return 0; }
    FusionRun *fr = &pb->r->f[pb->r->nf++];
    memset(fr, 0, sizeof(*fr));
    if (!j_consume(p, '}')) {
      for (;;) {
        char *k = NULL;
        if (!j_string(p, &k)) return 0;
        if (!j_consume(p, ':')) { free(k); j_err(p, "expected ':'"); return 0; }
        int ok = 1;
        if (strcmp(k, "start") == 0) { uint64_t v = 0; ok = j_u64(p, &v); fr->start = (uint32_t)v; }
        else if (strcmp(k, "count") == 0) { uint64_t v = 0; ok = j_u64(p, &v); fr->count = (uint32_t)v; }
        else if (strcmp(k, "batch") == 0) { uint64_t v = 0; ok = j_u64(p, &v); fr->batch = (uint32_t)v; }
        else if (strcmp(k, "elements") == 0) ok = j_u64(p, &fr->elements);
        else if (strcmp(k, "bytes") == 0) {
          if (j_null(p)) fr->bytes = 0;
          else ok = j_u64(p, &fr->bytes);
        } else if (strcmp(k, "time_ns") == 0) ok = j_u64(p, &fr->time_ns);
        else ok = j_skip_value(p);
        free(k);
        if (!ok || p->oom) return 0;
        if (j_consume(p, ',')) continue;
        if (j_consume(p, '}')) break;
        j_err(p, "expected ',' or '}' in fusion_suggestion");
        return 0;
      }
    }
    if (j_consume(p, ',')) continue;
    if (j_consume(p, ']')) return 1;
    j_err(p, "expected ',' or ']' in fusion_suggestions");
    return 0;
  }
}

static int parse_memory_obj(JsonP *p, ProfBuilder *pb) {
  if (!j_consume(p, '{')) { j_err(p, "memory must be an object"); return 0; }
  if (j_consume(p, '}')) return 1;
  for (;;) {
    char *k = NULL;
    if (!j_string(p, &k)) return 0;
    if (!j_consume(p, ':')) { free(k); j_err(p, "expected ':'"); return 0; }
    int ok = 1;
    if (strcmp(k, "start_live_bytes") == 0) ok = j_u64(p, &pb->r->mem_start_live);
    else if (strcmp(k, "start_pool_bytes") == 0) ok = j_u64(p, &pb->r->mem_start_pool);
    else if (strcmp(k, "end_live_bytes") == 0) ok = j_u64(p, &pb->r->mem_end_live);
    else if (strcmp(k, "end_pool_bytes") == 0) ok = j_u64(p, &pb->r->mem_end_pool);
    else if (strcmp(k, "events") == 0) {
      if (!j_consume(p, '[')) { free(k); j_err(p, "memory.events must be an array"); return 0; }
      if (!j_consume(p, ']')) {
        for (;;) {
          if (!j_consume(p, '{')) { free(k); j_err(p, "memory event must be an object"); return 0; }
          if (!ARR_ROOM(pb->r->m, pb->r->nm, pb->cm)) { free(k); p->oom = 1; return 0; }
          ProfMemEvent *e = &pb->r->m[pb->r->nm++];
          memset(e, 0, sizeof(*e));
          e->source = PROF_NOT_RUN;
          if (!j_consume(p, '}')) {
            for (;;) {
              char *ek = NULL;
              if (!j_string(p, &ek)) { free(k); return 0; }
              if (!j_consume(p, ':')) { free(ek); free(k); j_err(p, "expected ':'"); return 0; }
              int eok = 1;
              if (strcmp(ek, "time_ns") == 0) eok = j_u64(p, &e->time_ns);
              else if (strcmp(ek, "kind") == 0) {
                char *v = NULL; eok = j_string(p, &v);
                if (eok) e->kind = parse_mem_kind(v);
                free(v);
              } else if (strcmp(ek, "size") == 0) eok = j_u64(p, &e->size);
              else if (strcmp(ek, "allocated") == 0) eok = j_u64(p, &e->allocated);
              else if (strcmp(ek, "live_bytes") == 0) eok = j_u64(p, &e->live_bytes);
              else if (strcmp(ek, "pool_bytes") == 0) eok = j_u64(p, &e->pool_bytes);
              else if (strcmp(ek, "source") == 0) {
                char *v = NULL; eok = j_str_or_null(p, &v);
                if (eok && v) e->source = pb_intern(&pb->r->src, &pb->r->nsrc, &pb->csrc, v, &p->oom);
                free(v);
              } else eok = j_skip_value(p);
              free(ek);
              if (!eok || p->oom) { free(k); return 0; }
              if (j_consume(p, ',')) continue;
              if (j_consume(p, '}')) break;
              free(k); j_err(p, "expected ',' or '}' in memory event"); return 0;
            }
          }
          if (j_consume(p, ',')) continue;
          if (j_consume(p, ']')) break;
          free(k); j_err(p, "expected ',' or ']' in memory.events"); return 0;
        }
      }
    } else if (strcmp(k, "gc_events") == 0) {
      if (!j_consume(p, '[')) { free(k); j_err(p, "memory.gc_events must be an array"); return 0; }
      if (!j_consume(p, ']')) {
        for (;;) {
          if (!j_consume(p, '{')) { free(k); j_err(p, "gc event must be an object"); return 0; }
          if (!ARR_ROOM(pb->r->g, pb->r->ng, pb->cg)) { free(k); p->oom = 1; return 0; }
          ProfGcEvent *g = &pb->r->g[pb->r->ng++];
          memset(g, 0, sizeof(*g));
          if (!j_consume(p, '}')) {
            for (;;) {
              char *gk = NULL;
              if (!j_string(p, &gk)) { free(k); return 0; }
              if (!j_consume(p, ':')) { free(gk); free(k); j_err(p, "expected ':'"); return 0; }
              int gok = 1;
              if (strcmp(gk, "reason") == 0) {
                char *v = NULL; gok = j_string(p, &v);
                if (gok && v && strcmp(v, "oom_retry") == 0) g->retry = 1;
                free(v);
              } else if (strcmp(gk, "start_ns") == 0) gok = j_u64(p, &g->start);
              else if (strcmp(gk, "end_ns") == 0) gok = j_u64(p, &g->end);
              else if (strcmp(gk, "bytes_before") == 0) gok = j_u64(p, &g->bytes_before);
              else if (strcmp(gk, "bytes_after") == 0) gok = j_u64(p, &g->bytes_after);
              else if (strcmp(gk, "graveyard_bytes") == 0) gok = j_u64(p, &g->graveyard_bytes);
              else if (strcmp(gk, "buffers_before") == 0) { uint64_t v = 0; gok = j_u64(p, &v); g->buffers_before = (uint32_t)v; }
              else if (strcmp(gk, "buffers_after") == 0) { uint64_t v = 0; gok = j_u64(p, &v); g->buffers_after = (uint32_t)v; }
              else gok = j_skip_value(p);
              free(gk);
              if (!gok || p->oom) { free(k); return 0; }
              if (j_consume(p, ',')) continue;
              if (j_consume(p, '}')) break;
              free(k); j_err(p, "expected ',' or '}' in gc event"); return 0;
            }
          }
          if (g->end < g->start) g->end = g->start;
          if (j_consume(p, ',')) continue;
          if (j_consume(p, ']')) break;
          free(k); j_err(p, "expected ',' or ']' in memory.gc_events"); return 0;
        }
      }
    } else {
      ok = j_skip_value(p);
    }
    free(k);
    if (!ok || p->oom) return 0;
    if (j_consume(p, ',')) continue;
    if (j_consume(p, '}')) return 1;
    j_err(p, "expected ',' or '}' in memory");
    return 0;
  }
}

static int parse_counters_obj(JsonP *p, ProfBuilder *pb) {
  if (!j_consume(p, '{')) { j_err(p, "counters must be an object"); return 0; }
  if (j_consume(p, '}')) return 1;
  for (;;) {
    char *k = NULL;
    if (!j_string(p, &k)) return 0;
    if (!j_consume(p, ':')) { free(k); j_err(p, "expected ':'"); return 0; }
    int ok = 1;
    if (strcmp(k, "supported") == 0) ok = j_bool(p, &pb->r->counters_supported);
    else if (strcmp(k, "reason") == 0) {
      free(pb->r->counters_reason);
      pb->r->counters_reason = NULL;
      ok = j_str_or_null(p, &pb->r->counters_reason);
    } else if (strcmp(k, "counters") == 0) {
      if (!j_consume(p, '[')) { free(k); j_err(p, "counters.counters must be an array"); return 0; }
      if (!j_consume(p, ']')) {
        for (;;) {
          if (!j_consume(p, '{')) { free(k); j_err(p, "counter entry must be an object"); return 0; }
          if (!ARR_ROOM(pb->r->counters, pb->r->ncounters, pb->cc)) { free(k); p->oom = 1; return 0; }
          ProfCounterInfo *ci = &pb->r->counters[pb->r->ncounters++];
          memset(ci, 0, sizeof(*ci));
          ci->unit = "unknown";
          ci->scope = "unknown";
          ci->storage = "unknown";
          if (!j_consume(p, '}')) {
            for (;;) {
              char *ck = NULL;
              if (!j_string(p, &ck)) { free(k); return 0; }
              if (!j_consume(p, ':')) { free(ck); free(k); j_err(p, "expected ':'"); return 0; }
              int cok = 1;
              if (strcmp(ck, "index") == 0) { uint64_t v = 0; cok = j_u64(p, &v); ci->index = (uint32_t)v; }
              else if (strcmp(ck, "name") == 0) { free(ci->name); ci->name = NULL; cok = j_str_or_null(p, &ci->name); }
              else if (strcmp(ck, "category") == 0) { free(ci->category); ci->category = NULL; cok = j_str_or_null(p, &ci->category); }
              else if (strcmp(ck, "description") == 0) { free(ci->description); ci->description = NULL; cok = j_str_or_null(p, &ci->description); }
              else if (strcmp(ck, "unit") == 0) {
                char *v = NULL; cok = j_str_or_null(p, &v);
                if (cok) ci->unit = gpu_prof_static_counter_unit(v);
                free(v);
              } else if (strcmp(ck, "scope") == 0) {
                char *v = NULL; cok = j_str_or_null(p, &v);
                if (cok) ci->scope = gpu_prof_static_counter_scope(v);
                free(v);
              } else if (strcmp(ck, "storage") == 0) {
                char *v = NULL; cok = j_str_or_null(p, &v);
                if (cok) ci->storage = gpu_prof_static_counter_storage(v);
                free(v);
              } else cok = j_skip_value(p);
              free(ck);
              if (!cok || p->oom) { free(k); return 0; }
              if (j_consume(p, ',')) continue;
              if (j_consume(p, '}')) break;
              free(k); j_err(p, "expected ',' or '}' in counter"); return 0;
            }
          }
          if (j_consume(p, ',')) continue;
          if (j_consume(p, ']')) break;
          free(k); j_err(p, "expected ',' or ']' in counters.counters"); return 0;
        }
      }
    } else {
      ok = j_skip_value(p);
    }
    free(k);
    if (!ok || p->oom) return 0;
    if (j_consume(p, ',')) continue;
    if (j_consume(p, '}')) return 1;
    j_err(p, "expected ',' or '}' in counters");
    return 0;
  }
}

gpu_core_profile *gpu_core_profile_from_json(const char *json, size_t len) {
  if (!json) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "GPU::Profile.from_json: missing JSON input");
    return NULL;
  }
  gpu_core_profile *r = calloc(1, sizeof(*r));
  if (!r) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.from_json: out of host memory");
    return NULL;
  }
  r->asked = 1;

  JsonP p;
  memset(&p, 0, sizeof(p));
  p.s = json;
  p.len = len;
  ProfBuilder pb;
  memset(&pb, 0, sizeof(pb));
  pb.r = r;

  int has_schema = 0;
  int ok = j_consume(&p, '{');
  if (!ok) {
    j_err(&p, "expected top-level JSON object");
  } else if (!j_consume(&p, '}')) {
    for (;;) {
      char *k = NULL;
      if (!j_string(&p, &k)) { ok = 0; break; }
      if (!j_consume(&p, ':')) { free(k); j_err(&p, "expected ':'"); ok = 0; break; }
      if (strcmp(k, "schema") == 0) {
        char *v = NULL;
        ok = j_string(&p, &v);
        if (ok) {
          if (strcmp(v, SNAPSHOT_SCHEMA) != 0) {
            j_err(&p, "unsupported profile snapshot schema (expected \"" SNAPSHOT_SCHEMA "\")");
            ok = 0;
          } else {
            has_schema = 1;
          }
        }
        free(v);
      } else if (strcmp(k, "device") == 0) {
        char *v = NULL;
        ok = j_string(&p, &v);
        if (ok) snprintf(r->device, sizeof(r->device), "%s", v);
        free(v);
      } else if (strcmp(k, "clock") == 0) {
        char *v = NULL;
        ok = j_string(&p, &v);
        if (ok) r->timestamps = strcmp(v, "gpu") == 0 ? 1 : 0;
        free(v);
      } else if (strcmp(k, "asked_timestamps") == 0) {
        ok = j_bool(&p, &r->asked);
      } else if (strcmp(k, "duration_ns") == 0) {
        ok = j_u64(&p, &r->end);
      } else if (strcmp(k, "timestamp_period_ns") == 0) {
        if (j_null(&p)) r->period = 0.0f;
        else { double v = 0.0; ok = j_double(&p, &v); r->period = (float)v; }
      } else if (strcmp(k, "timestamp_valid_bits") == 0) {
        uint64_t v = 0; ok = j_u64(&p, &v); r->valid_bits = (uint32_t)v;
      } else if (strcmp(k, "lost") == 0) {
        ok = j_u64(&p, &r->lost);
      } else if (strcmp(k, "measured_bandwidth_gb_s") == 0) {
        if (j_null(&p)) { r->bw_valid = 0; r->bw_gb_s = 0.0; }
        else { ok = j_double(&p, &r->bw_gb_s); r->bw_valid = (ok && r->bw_gb_s > 0.0) ? 1 : 0; }
      } else if (strcmp(k, "measured_bandwidth_clock") == 0) {
        char *v = NULL;
        ok = j_str_or_null(&p, &v);
        if (ok && v && strcmp(v, "gpu") == 0) r->bw_gpu = 1;
        free(v);
      } else if (strcmp(k, "dispatches") == 0) {
        ok = parse_dispatches_arr(&p, &pb);
      } else if (strcmp(k, "waits") == 0) {
        ok = parse_waits_arr(&p, &pb);
      } else if (strcmp(k, "transfers") == 0) {
        ok = parse_transfers_arr(&p, &pb);
      } else if (strcmp(k, "fusion_suggestions") == 0) {
        ok = parse_fusions_arr(&p, &pb);
      } else if (strcmp(k, "memory") == 0) {
        ok = parse_memory_obj(&p, &pb);
      } else if (strcmp(k, "counters") == 0) {
        ok = parse_counters_obj(&p, &pb);
      } else {
        ok = j_skip_value(&p);
      }
      free(k);
      if (!ok || p.oom) { ok = 0; break; }
      if (j_consume(&p, ',')) continue;
      if (j_consume(&p, '}')) break;
      j_err(&p, "expected ',' or '}' in root object");
      ok = 0;
      break;
    }
  }

  if (ok) {
    if (j_peek(&p) != -1) {
      j_err(&p, "unexpected trailing content after JSON object");
      ok = 0;
    } else if (!has_schema) {
      j_err(&p, "missing \"schema\" field (expected \"" SNAPSHOT_SCHEMA "\")");
      ok = 0;
    }
  }

  /* Validate fusion indices against parsed dispatches. */
  if (ok) {
    for (uint32_t i = 0; i < r->nf; i++) {
      if (r->f[i].start > r->nd || r->f[i].count > r->nd - r->f[i].start) {
        j_err(&p, "fusion_suggestion range exceeds dispatch count");
        ok = 0;
        break;
      }
    }
  }

  if (!ok || p.oom) {
    gpu_core_profile_release(r);
    if (p.oom) {
      gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.from_json: out of host memory");
    } else {
      gpu_core_fail(GPU_CORE_ARGUMENT, "%s", p.err[0] ? p.err : "GPU::Profile.from_json: invalid JSON");
    }
    return NULL;
  }

  if (!gpu_prof_build_roofline(r) || !gpu_prof_build_memory_diagnostics(r)) {
    gpu_core_profile_release(r);
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.from_json: out of host memory");
    return NULL;
  }
  return r;
}

gpu_core_profile *gpu_core_profile_load_json(const char *path) {
  if (!path) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "GPU::Profile.load_json: missing path");
    return NULL;
  }
  FILE *f = fopen(path, "rb");
  if (!f) {
    int saved = errno;
    errno = saved;
    gpu_core_fail(GPU_CORE_IO, "GPU::Profile.load_json(%.400s)", path);
    return NULL;
  }
  ProfStrBuf sb;
  sb_init(&sb, 4096);
  char chunk[4096];
  for (;;) {
    size_t n = fread(chunk, 1, sizeof(chunk), f);
    if (n > 0) sb_cat(&sb, chunk, n);
    if (sb.oom) break;
    if (n < sizeof(chunk)) break;
  }
  int io_err = ferror(f);
  int saved = errno;
  fclose(f);
  if (sb.oom) {
    free(sb_finish(&sb));
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.load_json: out of host memory");
    return NULL;
  }
  if (io_err) {
    free(sb_finish(&sb));
    errno = saved;
    gpu_core_fail(GPU_CORE_IO, "GPU::Profile.load_json(%.400s)", path);
    return NULL;
  }
  size_t len = sb.len;
  char *buf = sb_finish(&sb);
  gpu_core_profile *prof = gpu_core_profile_from_json(buf, len);
  free(buf);
  return prof;
}

/* ---- Profile Diff (GPU::Profile.diff) ---- */

typedef struct {
  double before_us;
  double after_us;
  double delta_us;
  double delta_pct;
  int    has_pct;
  double speedup;
  int    has_speedup;
} DiffMetric;

typedef struct {
  char      *name;
  uint32_t   before_count;
  uint32_t   after_count;
  uint64_t   before_ns;
  uint64_t   after_ns;
  uint64_t   before_bytes;
  uint64_t   after_bytes;
  DiffMetric timing;
  const char *status;
} DiffEntry;

typedef struct {
  GpuFlushReason reason;
  uint32_t       before_count;
  uint32_t       after_count;
  uint64_t       before_ns;
  uint64_t       after_ns;
  DiffMetric     timing;
} DiffWait;

struct gpu_core_profile_diff {
  char before_device[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  char after_device[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
  int  before_gpu;
  int  after_gpu;

  DiffMetric metrics[3];      /* 0=wall, 1=gpu(dispatches), 2=wait */
  int64_t    cnt_before[5];   /* dispatches, waits, transfers, transfer_bytes, fusions */
  int64_t    cnt_after[5];
  int64_t    cnt_delta[5];

  int64_t    mem_before[7];   /* peak, peak_live, allocs, alloc_bytes, hits, misses, gc_count */
  int64_t    mem_after[7];
  int64_t    mem_delta[7];
  int        has_hr_before, has_hr_after;
  double     hr_before, hr_after;
  double     gc_total_before_us, gc_total_after_us;
  double     gc_max_before_us, gc_max_after_us;

  DiffEntry *ops;  uint32_t nops;
  DiffEntry *srcs; uint32_t nsrcs;
  DiffWait  *waits; uint32_t nwaits;
  char      *table_cache;
};

static void compute_metric(uint64_t before_ns, uint64_t after_ns, DiffMetric *m) {
  memset(m, 0, sizeof(*m));
  m->before_us = (double)before_ns / 1000.0;
  m->after_us = (double)after_ns / 1000.0;
  m->delta_us = m->after_us - m->before_us;
  if (before_ns > 0) {
    m->delta_pct = (m->delta_us / m->before_us) * 100.0;
    m->has_pct = gpu_prof_isfinite(m->delta_pct);
    if (after_ns > 0) {
      m->speedup = m->before_us / m->after_us;
      m->has_speedup = gpu_prof_isfinite(m->speedup);
    }
  }
}

static const char *entry_status(uint32_t bc, uint32_t ac, const DiffMetric *m) {
  if (bc == 0 && ac > 0) return "added";
  if (bc > 0 && ac == 0) return "removed";
  if (m->delta_us < -0.0005 && m->before_us > 0.0) return "faster";
  if (m->delta_us > 0.0005 && m->after_us > 0.0) return "slower";
  return "unchanged";
}

static DiffEntry *find_or_add_entry(DiffEntry **arr, uint32_t *len, uint32_t *cap, const char *name) {
  for (uint32_t i = 0; i < *len; i++) {
    if (!name && !(*arr)[i].name) return &(*arr)[i];
    if (name && (*arr)[i].name && strcmp((*arr)[i].name, name) == 0) return &(*arr)[i];
  }
  if (!ARR_ROOM(*arr, *len, *cap)) return NULL;
  DiffEntry *e = &(*arr)[(*len)++];
  memset(e, 0, sizeof(*e));
  if (name) {
    e->name = dup_str(name);
    if (!e->name) { (*len)--; return NULL; }
  }
  return e;
}

static DiffWait *find_or_add_wait(DiffWait **arr, uint32_t *len, uint32_t *cap, GpuFlushReason r) {
  for (uint32_t i = 0; i < *len; i++) {
    if ((*arr)[i].reason == r) return &(*arr)[i];
  }
  if (!ARR_ROOM(*arr, *len, *cap)) return NULL;
  DiffWait *w = &(*arr)[(*len)++];
  memset(w, 0, sizeof(*w));
  w->reason = r;
  return w;
}

void gpu_core_profile_diff_release(gpu_core_profile_diff *d) {
  if (!d) return;
  for (uint32_t i = 0; i < d->nops; i++) free(d->ops[i].name);
  for (uint32_t i = 0; i < d->nsrcs; i++) free(d->srcs[i].name);
  free(d->ops);
  free(d->srcs);
  free(d->waits);
  free(d->table_cache);
  free(d);
}

static uint64_t total_disp_ns(const gpu_core_profile *p) {
  uint64_t s = 0;
  for (uint32_t i = 0; i < p->nd; i++) {
    if (p->d[i].batch != PROF_NOT_RUN && p->d[i].end > p->d[i].start) {
      s = add_sat(s, p->d[i].end - p->d[i].start);
    }
  }
  return s;
}

static uint64_t total_wait_ns(const gpu_core_profile *p) {
  uint64_t s = 0;
  for (uint32_t i = 0; i < p->nb; i++) s = add_sat(s, p->b[i].end - p->b[i].start);
  return s;
}

static uint64_t total_transfer_bytes(const gpu_core_profile *p) {
  uint64_t s = 0;
  for (uint32_t i = 0; i < p->nt; i++) s = add_sat(s, p->t[i].bytes);
  return s;
}

gpu_core_profile_diff *gpu_core_profile_diff_create(const gpu_core_profile *before,
                                                    const gpu_core_profile *after) {
  if (!before || !after) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "GPU::Profile.diff expects two GPU::Profile objects");
    return NULL;
  }
  gpu_core_profile_diff *d = calloc(1, sizeof(*d));
  if (!d) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.diff: out of host memory");
    return NULL;
  }

  snprintf(d->before_device, sizeof(d->before_device), "%s", before->device);
  snprintf(d->after_device, sizeof(d->after_device), "%s", after->device);
  d->before_gpu = before->timestamps ? 1 : 0;
  d->after_gpu = after->timestamps ? 1 : 0;

  compute_metric(before->end > before->start ? before->end - before->start : 0,
                 after->end > after->start ? after->end - after->start : 0,
                 &d->metrics[0]);
  compute_metric(total_disp_ns(before), total_disp_ns(after), &d->metrics[1]);
  compute_metric(total_wait_ns(before), total_wait_ns(after), &d->metrics[2]);

  uint64_t cb[5] = { before->nd, before->nb, before->nt, total_transfer_bytes(before), before->nf };
  uint64_t ca[5] = { after->nd,  after->nb,  after->nt,  total_transfer_bytes(after),  after->nf };
  for (int i = 0; i < 5; i++) {
    d->cnt_before[i] = clamp_i64(cb[i]);
    d->cnt_after[i] = clamp_i64(ca[i]);
    d->cnt_delta[i] = sub_i64(ca[i], cb[i]);
  }

  uint64_t mb[7] = {
    before->mem_peak_total, before->mem_peak_live, before->mem_allocs, before->mem_alloc_bytes,
    before->mem_pool_hits, before->mem_pool_misses, before->ng
  };
  uint64_t ma[7] = {
    after->mem_peak_total, after->mem_peak_live, after->mem_allocs, after->mem_alloc_bytes,
    after->mem_pool_hits, after->mem_pool_misses, after->ng
  };
  for (int i = 0; i < 7; i++) {
    d->mem_before[i] = clamp_i64(mb[i]);
    d->mem_after[i] = clamp_i64(ma[i]);
    d->mem_delta[i] = sub_i64(ma[i], mb[i]);
  }
  uint32_t pb_ops = before->mem_pool_hits + before->mem_pool_misses;
  uint32_t pa_ops = after->mem_pool_hits + after->mem_pool_misses;
  if (pb_ops > 0) { d->has_hr_before = 1; d->hr_before = (double)before->mem_pool_hits / (double)pb_ops; }
  if (pa_ops > 0) { d->has_hr_after = 1; d->hr_after = (double)after->mem_pool_hits / (double)pa_ops; }
  d->gc_total_before_us = (double)before->gc_total_ns / 1000.0;
  d->gc_total_after_us = (double)after->gc_total_ns / 1000.0;
  d->gc_max_before_us = (double)before->gc_max_ns / 1000.0;
  d->gc_max_after_us = (double)after->gc_max_ns / 1000.0;

  /* Align operations and Ruby source lines across before & after. */
  uint32_t ops_cap = 0, srcs_cap = 0, waits_cap = 0;
  for (uint32_t i = 0; i < before->nd; i++) {
    const ProfDispatch *disp = &before->d[i];
    uint64_t ns = (disp->batch != PROF_NOT_RUN && disp->end > disp->start) ? (disp->end - disp->start) : 0;
    DiffEntry *op = find_or_add_entry(&d->ops, &d->nops, &ops_cap, gpu_prof_label_of(before, disp));
    if (!op) goto oom;
    op->before_count++;
    op->before_ns = add_sat(op->before_ns, ns);
    op->before_bytes = add_sat(op->before_bytes, disp->bytes);

    DiffEntry *se = find_or_add_entry(&d->srcs, &d->nsrcs, &srcs_cap, gpu_prof_source_of(before, disp));
    if (!se) goto oom;
    se->before_count++;
    se->before_ns = add_sat(se->before_ns, ns);
  }
  for (uint32_t i = 0; i < after->nd; i++) {
    const ProfDispatch *disp = &after->d[i];
    uint64_t ns = (disp->batch != PROF_NOT_RUN && disp->end > disp->start) ? (disp->end - disp->start) : 0;
    DiffEntry *op = find_or_add_entry(&d->ops, &d->nops, &ops_cap, gpu_prof_label_of(after, disp));
    if (!op) goto oom;
    op->after_count++;
    op->after_ns = add_sat(op->after_ns, ns);
    op->after_bytes = add_sat(op->after_bytes, disp->bytes);

    DiffEntry *se = find_or_add_entry(&d->srcs, &d->nsrcs, &srcs_cap, gpu_prof_source_of(after, disp));
    if (!se) goto oom;
    se->after_count++;
    se->after_ns = add_sat(se->after_ns, ns);
  }

  for (uint32_t i = 0; i < d->nops; i++) {
    compute_metric(d->ops[i].before_ns, d->ops[i].after_ns, &d->ops[i].timing);
    d->ops[i].status = entry_status(d->ops[i].before_count, d->ops[i].after_count, &d->ops[i].timing);
  }
  for (uint32_t i = 0; i < d->nsrcs; i++) {
    compute_metric(d->srcs[i].before_ns, d->srcs[i].after_ns, &d->srcs[i].timing);
    d->srcs[i].status = entry_status(d->srcs[i].before_count, d->srcs[i].after_count, &d->srcs[i].timing);
  }

  /* Align waits by reason. */
  for (uint32_t i = 0; i < before->nb; i++) {
    DiffWait *w = find_or_add_wait(&d->waits, &d->nwaits, &waits_cap, before->b[i].reason);
    if (!w) goto oom;
    w->before_count++;
    w->before_ns = add_sat(w->before_ns, before->b[i].end - before->b[i].start);
  }
  for (uint32_t i = 0; i < after->nb; i++) {
    DiffWait *w = find_or_add_wait(&d->waits, &d->nwaits, &waits_cap, after->b[i].reason);
    if (!w) goto oom;
    w->after_count++;
    w->after_ns = add_sat(w->after_ns, after->b[i].end - after->b[i].start);
  }
  for (uint32_t i = 0; i < d->nwaits; i++) {
    compute_metric(d->waits[i].before_ns, d->waits[i].after_ns, &d->waits[i].timing);
  }

  return d;

oom:
  gpu_core_profile_diff_release(d);
  gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.diff: out of host memory");
  return NULL;
}

/* ---- Diff table formatting ---- */

static const char *fmt_pct(char *buf, size_t sz, double v, int ok) {
  if (!ok) return "-";
  snprintf(buf, sz, "%+.1f%%", v);
  return buf;
}

static const char *fmt_speedup(char *buf, size_t sz, double v, int ok) {
  if (!ok) return "-";
  snprintf(buf, sz, "%.2fx", v);
  return buf;
}

const char *gpu_core_profile_diff_table(gpu_core_profile_diff *d) {
  if (!d) return "";
  if (d->table_cache) return d->table_cache;

  ProfStrBuf sb;
  sb_init(&sb, 2048);
  char p1[24], s1[24];

  sb_catf(&sb, "GPU::Profile.diff\n  before: %s (%s clock)\n  after:  %s (%s clock)\n",
          d->before_device[0] ? d->before_device : "unknown", d->before_gpu ? "gpu" : "cpu",
          d->after_device[0] ? d->after_device : "unknown", d->after_gpu ? "gpu" : "cpu");
  if (strcmp(d->before_device, d->after_device) != 0 || d->before_gpu != d->after_gpu) {
    sb_cat_cstr(&sb, "  note: comparing across different devices or clock modes\n");
  }

  sb_catf(&sb, "\n%-22s %14s %14s %14s %10s %8s\n",
          "summary", "before", "after", "delta", "change", "speedup");
  static const char *const mnames[3] = { "wall time (us)", "dispatch time (us)", "wait time (us)" };
  for (int i = 0; i < 3; i++) {
    const DiffMetric *m = &d->metrics[i];
    sb_catf(&sb, "%-22s %14.3f %14.3f %+14.3f %10s %8s\n",
            mnames[i], m->before_us, m->after_us, m->delta_us,
            fmt_pct(p1, sizeof(p1), m->delta_pct, m->has_pct),
            fmt_speedup(s1, sizeof(s1), m->speedup, m->has_speedup));
  }
  static const char *const cnames[5] = {
    "dispatches", "waits", "transfers", "transfer bytes", "fusion suggestions"
  };
  for (int i = 0; i < 5; i++) {
    sb_catf(&sb, "%-22s %14lld %14lld %+14lld %10s %8s\n",
            cnames[i], (long long)d->cnt_before[i], (long long)d->cnt_after[i],
            (long long)d->cnt_delta[i], "-", "-");
  }

  sb_catf(&sb, "\n%-22s %14s %14s %14s\n", "memory & GC", "before", "after", "delta");
  static const char *const memnames[7] = {
    "peak bytes", "peak live bytes", "allocs", "alloc bytes",
    "pool hits", "pool misses", "GC count"
  };
  for (int i = 0; i < 7; i++) {
    sb_catf(&sb, "%-22s %14lld %14lld %+14lld\n",
            memnames[i], (long long)d->mem_before[i], (long long)d->mem_after[i],
            (long long)d->mem_delta[i]);
  }
  if (d->has_hr_before || d->has_hr_after) {
    char b_hr[24], a_hr[24], d_hr[24];
    if (d->has_hr_before) snprintf(b_hr, sizeof(b_hr), "%.1f%%", d->hr_before * 100.0);
    else snprintf(b_hr, sizeof(b_hr), "-");
    if (d->has_hr_after) snprintf(a_hr, sizeof(a_hr), "%.1f%%", d->hr_after * 100.0);
    else snprintf(a_hr, sizeof(a_hr), "-");
    if (d->has_hr_before && d->has_hr_after) {
      snprintf(d_hr, sizeof(d_hr), "%+.1fpp", (d->hr_after - d->hr_before) * 100.0);
    } else {
      snprintf(d_hr, sizeof(d_hr), "-");
    }
    sb_catf(&sb, "%-22s %14s %14s %14s\n", "pool hit rate", b_hr, a_hr, d_hr);
  }
  sb_catf(&sb, "%-22s %14.3f %14.3f %+14.3f\n",
          "GC total (us)", d->gc_total_before_us, d->gc_total_after_us,
          d->gc_total_after_us - d->gc_total_before_us);

  if (d->nops > 0) {
    int w = 9;
    for (uint32_t i = 0; i < d->nops; i++) {
      int l = d->ops[i].name ? (int)strlen(d->ops[i].name) : 7;
      if (l > w) w = l > PROF_LABEL_MAX ? PROF_LABEL_MAX : l;
    }
    sb_catf(&sb, "\n%-*s %6s %12s %6s %12s %13s %9s %8s  %s\n",
            w, "operation", "b.cnt", "before (us)", "a.cnt", "after (us)",
            "delta (us)", "change", "speedup", "status");
    for (uint32_t i = 0; i < d->nops; i++) {
      const DiffEntry *e = &d->ops[i];
      sb_catf(&sb, "%-*.*s %6u %12.3f %6u %12.3f %+13.3f %9s %8s  %s\n",
              w, PROF_LABEL_MAX, e->name ? e->name : "unnamed",
              (unsigned)e->before_count, e->timing.before_us,
              (unsigned)e->after_count, e->timing.after_us,
              e->timing.delta_us,
              fmt_pct(p1, sizeof(p1), e->timing.delta_pct, e->timing.has_pct),
              fmt_speedup(s1, sizeof(s1), e->timing.speedup, e->timing.has_speedup),
              e->status);
    }
  }

  int any_named_src = 0;
  for (uint32_t i = 0; i < d->nsrcs; i++) {
    if (d->srcs[i].name) { any_named_src = 1; break; }
  }
  if (any_named_src) {
    int w = 12;
    for (uint32_t i = 0; i < d->nsrcs; i++) {
      int l = d->srcs[i].name ? (int)strlen(d->srcs[i].name) : 11;
      if (l > w) w = l > 44 ? 44 : l;
    }
    sb_catf(&sb, "\n%-*s %6s %12s %6s %12s %13s %9s  %s\n",
            w, "source line", "b.cnt", "before (us)", "a.cnt", "after (us)",
            "delta (us)", "change", "status");
    for (uint32_t i = 0; i < d->nsrcs; i++) {
      const DiffEntry *e = &d->srcs[i];
      sb_catf(&sb, "%-*.*s %6u %12.3f %6u %12.3f %+13.3f %9s  %s\n",
              w, 44, e->name ? e->name : "(no source)",
              (unsigned)e->before_count, e->timing.before_us,
              (unsigned)e->after_count, e->timing.after_us,
              e->timing.delta_us,
              fmt_pct(p1, sizeof(p1), e->timing.delta_pct, e->timing.has_pct),
              e->status);
    }
  }

  if (d->nwaits > 0) {
    sb_catf(&sb, "\n%-18s %6s %12s %6s %12s %13s %9s\n",
            "wait reason", "b.cnt", "before (us)", "a.cnt", "after (us)", "delta (us)", "change");
    for (uint32_t i = 0; i < d->nwaits; i++) {
      const DiffWait *w = &d->waits[i];
      sb_catf(&sb, "%-18s %6u %12.3f %6u %12.3f %+13.3f %9s\n",
              gpu_prof_reason_name(w->reason),
              (unsigned)w->before_count, w->timing.before_us,
              (unsigned)w->after_count, w->timing.after_us,
              w->timing.delta_us,
              fmt_pct(p1, sizeof(p1), w->timing.delta_pct, w->timing.has_pct));
    }
  }

  d->table_cache = sb_finish(&sb);
  if (!d->table_cache) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile.diff: out of host memory");
    return NULL;
  }
  return d->table_cache;
}

/* ---- Diff accessors ---- */

const char *gpu_core_diff_before_device(const gpu_core_profile_diff *d) { return d ? d->before_device : ""; }
const char *gpu_core_diff_after_device(const gpu_core_profile_diff *d)  { return d ? d->after_device : ""; }
long        gpu_core_diff_before_clock_gpu(const gpu_core_profile_diff *d) { return d ? d->before_gpu : 0; }
long        gpu_core_diff_after_clock_gpu(const gpu_core_profile_diff *d)  { return d ? d->after_gpu : 0; }

static const DiffMetric *metric_at(const gpu_core_profile_diff *d, long m) {
  if (!d || m < 0 || m >= 3) return NULL;
  return &d->metrics[m];
}
double gpu_core_diff_metric_before_us(const gpu_core_profile_diff *d, long m)     { const DiffMetric *x = metric_at(d, m); return x ? x->before_us : 0.0; }
double gpu_core_diff_metric_after_us(const gpu_core_profile_diff *d, long m)      { const DiffMetric *x = metric_at(d, m); return x ? x->after_us : 0.0; }
double gpu_core_diff_metric_delta_us(const gpu_core_profile_diff *d, long m)      { const DiffMetric *x = metric_at(d, m); return x ? x->delta_us : 0.0; }
long   gpu_core_diff_metric_has_delta_pct(const gpu_core_profile_diff *d, long m) { const DiffMetric *x = metric_at(d, m); return (x && x->has_pct) ? 1 : 0; }
double gpu_core_diff_metric_delta_pct(const gpu_core_profile_diff *d, long m)     { const DiffMetric *x = metric_at(d, m); return (x && x->has_pct) ? x->delta_pct : 0.0; }
long   gpu_core_diff_metric_has_speedup(const gpu_core_profile_diff *d, long m)   { const DiffMetric *x = metric_at(d, m); return (x && x->has_speedup) ? 1 : 0; }
double gpu_core_diff_metric_speedup(const gpu_core_profile_diff *d, long m)       { const DiffMetric *x = metric_at(d, m); return (x && x->has_speedup) ? x->speedup : 0.0; }

int64_t gpu_core_diff_count_before(const gpu_core_profile_diff *d, long f) { return (d && f >= 0 && f < 5) ? d->cnt_before[f] : 0; }
int64_t gpu_core_diff_count_after(const gpu_core_profile_diff *d, long f)  { return (d && f >= 0 && f < 5) ? d->cnt_after[f] : 0; }
int64_t gpu_core_diff_count_delta(const gpu_core_profile_diff *d, long f)  { return (d && f >= 0 && f < 5) ? d->cnt_delta[f] : 0; }

int64_t gpu_core_diff_mem_before(const gpu_core_profile_diff *d, long f) { return (d && f >= 0 && f < 7) ? d->mem_before[f] : 0; }
int64_t gpu_core_diff_mem_after(const gpu_core_profile_diff *d, long f)  { return (d && f >= 0 && f < 7) ? d->mem_after[f] : 0; }
int64_t gpu_core_diff_mem_delta(const gpu_core_profile_diff *d, long f)  { return (d && f >= 0 && f < 7) ? d->mem_delta[f] : 0; }
long    gpu_core_diff_mem_has_hit_rate_before(const gpu_core_profile_diff *d) { return (d && d->has_hr_before) ? 1 : 0; }
double  gpu_core_diff_mem_hit_rate_before(const gpu_core_profile_diff *d)     { return (d && d->has_hr_before) ? d->hr_before : 0.0; }
long    gpu_core_diff_mem_has_hit_rate_after(const gpu_core_profile_diff *d)  { return (d && d->has_hr_after) ? 1 : 0; }
double  gpu_core_diff_mem_hit_rate_after(const gpu_core_profile_diff *d)      { return (d && d->has_hr_after) ? d->hr_after : 0.0; }
double  gpu_core_diff_gc_total_before_us(const gpu_core_profile_diff *d) { return d ? d->gc_total_before_us : 0.0; }
double  gpu_core_diff_gc_total_after_us(const gpu_core_profile_diff *d)  { return d ? d->gc_total_after_us : 0.0; }
double  gpu_core_diff_gc_total_delta_us(const gpu_core_profile_diff *d)  { return d ? (d->gc_total_after_us - d->gc_total_before_us) : 0.0; }
double  gpu_core_diff_gc_max_before_us(const gpu_core_profile_diff *d)   { return d ? d->gc_max_before_us : 0.0; }
double  gpu_core_diff_gc_max_after_us(const gpu_core_profile_diff *d)    { return d ? d->gc_max_after_us : 0.0; }
double  gpu_core_diff_gc_max_delta_us(const gpu_core_profile_diff *d)    { return d ? (d->gc_max_after_us - d->gc_max_before_us) : 0.0; }

static const DiffEntry *op_at(const gpu_core_profile_diff *d, long i) {
  return (d && i >= 0 && (uint64_t)i < d->nops) ? &d->ops[i] : NULL;
}
long        gpu_core_diff_op_count(const gpu_core_profile_diff *d) { return d ? (long)d->nops : 0; }
const char *gpu_core_diff_op_label(const gpu_core_profile_diff *d, long i)         { const DiffEntry *e = op_at(d, i); return (e && e->name) ? e->name : "unnamed"; }
const char *gpu_core_diff_op_status(const gpu_core_profile_diff *d, long i)        { const DiffEntry *e = op_at(d, i); return e ? e->status : "unchanged"; }
long        gpu_core_diff_op_before_count(const gpu_core_profile_diff *d, long i)  { const DiffEntry *e = op_at(d, i); return e ? (long)e->before_count : 0; }
long        gpu_core_diff_op_after_count(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = op_at(d, i); return e ? (long)e->after_count : 0; }
long        gpu_core_diff_op_delta_count(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = op_at(d, i); return e ? (long)e->after_count - (long)e->before_count : 0; }
double      gpu_core_diff_op_before_us(const gpu_core_profile_diff *d, long i)     { const DiffEntry *e = op_at(d, i); return e ? e->timing.before_us : 0.0; }
double      gpu_core_diff_op_after_us(const gpu_core_profile_diff *d, long i)      { const DiffEntry *e = op_at(d, i); return e ? e->timing.after_us : 0.0; }
double      gpu_core_diff_op_delta_us(const gpu_core_profile_diff *d, long i)      { const DiffEntry *e = op_at(d, i); return e ? e->timing.delta_us : 0.0; }
long        gpu_core_diff_op_has_delta_pct(const gpu_core_profile_diff *d, long i) { const DiffEntry *e = op_at(d, i); return (e && e->timing.has_pct) ? 1 : 0; }
double      gpu_core_diff_op_delta_pct(const gpu_core_profile_diff *d, long i)     { const DiffEntry *e = op_at(d, i); return (e && e->timing.has_pct) ? e->timing.delta_pct : 0.0; }
long        gpu_core_diff_op_has_speedup(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = op_at(d, i); return (e && e->timing.has_speedup) ? 1 : 0; }
double      gpu_core_diff_op_speedup(const gpu_core_profile_diff *d, long i)       { const DiffEntry *e = op_at(d, i); return (e && e->timing.has_speedup) ? e->timing.speedup : 0.0; }
int64_t     gpu_core_diff_op_before_bytes(const gpu_core_profile_diff *d, long i)  { const DiffEntry *e = op_at(d, i); return e ? clamp_i64(e->before_bytes) : 0; }
int64_t     gpu_core_diff_op_after_bytes(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = op_at(d, i); return e ? clamp_i64(e->after_bytes) : 0; }
int64_t     gpu_core_diff_op_delta_bytes(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = op_at(d, i); return e ? sub_i64(e->after_bytes, e->before_bytes) : 0; }

static const DiffEntry *src_at(const gpu_core_profile_diff *d, long i) {
  return (d && i >= 0 && (uint64_t)i < d->nsrcs) ? &d->srcs[i] : NULL;
}
long        gpu_core_diff_source_count(const gpu_core_profile_diff *d) { return d ? (long)d->nsrcs : 0; }
const char *gpu_core_diff_source_name(const gpu_core_profile_diff *d, long i)          { const DiffEntry *e = src_at(d, i); return e ? e->name : NULL; }
const char *gpu_core_diff_source_status(const gpu_core_profile_diff *d, long i)        { const DiffEntry *e = src_at(d, i); return e ? e->status : "unchanged"; }
long        gpu_core_diff_source_before_count(const gpu_core_profile_diff *d, long i)  { const DiffEntry *e = src_at(d, i); return e ? (long)e->before_count : 0; }
long        gpu_core_diff_source_after_count(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = src_at(d, i); return e ? (long)e->after_count : 0; }
long        gpu_core_diff_source_delta_count(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = src_at(d, i); return e ? (long)e->after_count - (long)e->before_count : 0; }
double      gpu_core_diff_source_before_us(const gpu_core_profile_diff *d, long i)     { const DiffEntry *e = src_at(d, i); return e ? e->timing.before_us : 0.0; }
double      gpu_core_diff_source_after_us(const gpu_core_profile_diff *d, long i)      { const DiffEntry *e = src_at(d, i); return e ? e->timing.after_us : 0.0; }
double      gpu_core_diff_source_delta_us(const gpu_core_profile_diff *d, long i)      { const DiffEntry *e = src_at(d, i); return e ? e->timing.delta_us : 0.0; }
long        gpu_core_diff_source_has_delta_pct(const gpu_core_profile_diff *d, long i) { const DiffEntry *e = src_at(d, i); return (e && e->timing.has_pct) ? 1 : 0; }
double      gpu_core_diff_source_delta_pct(const gpu_core_profile_diff *d, long i)     { const DiffEntry *e = src_at(d, i); return (e && e->timing.has_pct) ? e->timing.delta_pct : 0.0; }
long        gpu_core_diff_source_has_speedup(const gpu_core_profile_diff *d, long i)   { const DiffEntry *e = src_at(d, i); return (e && e->timing.has_speedup) ? 1 : 0; }
double      gpu_core_diff_source_speedup(const gpu_core_profile_diff *d, long i)       { const DiffEntry *e = src_at(d, i); return (e && e->timing.has_speedup) ? e->timing.speedup : 0.0; }

static const DiffWait *dwait_at(const gpu_core_profile_diff *d, long i) {
  return (d && i >= 0 && (uint64_t)i < d->nwaits) ? &d->waits[i] : NULL;
}
long        gpu_core_diff_wait_count(const gpu_core_profile_diff *d) { return d ? (long)d->nwaits : 0; }
const char *gpu_core_diff_wait_reason(const gpu_core_profile_diff *d, long i)        { const DiffWait *w = dwait_at(d, i); return w ? gpu_prof_reason_name(w->reason) : "unknown"; }
long        gpu_core_diff_wait_before_count(const gpu_core_profile_diff *d, long i)  { const DiffWait *w = dwait_at(d, i); return w ? (long)w->before_count : 0; }
long        gpu_core_diff_wait_after_count(const gpu_core_profile_diff *d, long i)   { const DiffWait *w = dwait_at(d, i); return w ? (long)w->after_count : 0; }
long        gpu_core_diff_wait_delta_count(const gpu_core_profile_diff *d, long i)   { const DiffWait *w = dwait_at(d, i); return w ? (long)w->after_count - (long)w->before_count : 0; }
double      gpu_core_diff_wait_before_us(const gpu_core_profile_diff *d, long i)     { const DiffWait *w = dwait_at(d, i); return w ? w->timing.before_us : 0.0; }
double      gpu_core_diff_wait_after_us(const gpu_core_profile_diff *d, long i)      { const DiffWait *w = dwait_at(d, i); return w ? w->timing.after_us : 0.0; }
double      gpu_core_diff_wait_delta_us(const gpu_core_profile_diff *d, long i)      { const DiffWait *w = dwait_at(d, i); return w ? w->timing.delta_us : 0.0; }
long        gpu_core_diff_wait_has_delta_pct(const gpu_core_profile_diff *d, long i) { const DiffWait *w = dwait_at(d, i); return (w && w->timing.has_pct) ? 1 : 0; }
double      gpu_core_diff_wait_delta_pct(const gpu_core_profile_diff *d, long i)     { const DiffWait *w = dwait_at(d, i); return (w && w->timing.has_pct) ? w->timing.delta_pct : 0.0; }
