/* gpu_profile_html.c -- standalone single-file HTML report for GPU::Profile.
 *
 * Generates a self-contained HTML5 report (zero external CDN/font/script
 * dependencies) with:
 *  - KPI summary cards (device, clock, wall/GPU time, memory, pool hit rate, GC)
 *  - Interactive CPU / Wait / GPU timeline (SVG with zoom & tooltips)
 *  - Per-Ruby-line cost breakdown table
 *  - Roofline classification scatter plot & per-operation hints
 *  - Concrete GPU.fuse suggestions with estimated saved buffer traffic
 *  - Memory / buffer pool timeline SVG, peak allocation sites & GC diagnostics
 *
 * Plain C only; no mruby headers, no <math.h>.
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

/* ---- HTML and script-safe JSON escaping ---- */

static void sb_html_esc(ProfStrBuf *sb, const char *s) {
  if (!s) return;
  for (const char *p = s; *p; p++) {
    switch (*p) {
      case '&':  sb_cat_cstr(sb, "&amp;");  break;
      case '<':  sb_cat_cstr(sb, "&lt;");   break;
      case '>':  sb_cat_cstr(sb, "&gt;");   break;
      case '"':  sb_cat_cstr(sb, "&quot;"); break;
      case '\'': sb_cat_cstr(sb, "&#39;");  break;
      default:   sb_cat(sb, p, 1);          break;
    }
  }
}

/* JSON string safe inside <script>...</script>: also escapes '/' after '<'
 * so "</script>" can never close the enclosing script tag. */
static void sb_script_json_str(ProfStrBuf *sb, const char *str) {
  if (!str) {
    sb_cat_cstr(sb, "null");
    return;
  }
  sb_cat_cstr(sb, "\"");
  unsigned char prev = 0;
  for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
    char esc[8];
    if (*p == '"' || *p == '\\') {
      esc[0] = '\\'; esc[1] = (char)*p;
      sb_cat(sb, esc, 2);
    } else if (*p == '/' && prev == '<') {
      sb_cat(sb, "\\/", 2);
    } else if (*p < 0x20) {
      snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
      sb_cat_cstr(sb, esc);
    } else {
      sb_cat(sb, (const char *)p, 1);
    }
    prev = *p;
  }
  sb_cat_cstr(sb, "\"");
}

static const char *fmt_bytes(char *out, size_t size, uint64_t bytes) {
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

static const char *fmt_us_human(char *out, size_t size, double us) {
  if (us >= 1000000.0) {
    snprintf(out, size, "%.3f s", us / 1000000.0);
  } else if (us >= 1000.0) {
    snprintf(out, size, "%.3f ms", us / 1000.0);
  } else {
    snprintf(out, size, "%.2f us", us);
  }
  return out;
}

/* ---- Per-Ruby-line aggregation ---- */

typedef struct {
  uint32_t source;    /* index in r->src, or PROF_NOT_RUN */
  uint32_t count;
  uint64_t time_ns;
  uint64_t bytes;
  uint32_t first_label;
  uint32_t extra_labels;
} SourceCost;

static int cmp_source_cost_desc(const void *a, const void *b) {
  const SourceCost *x = (const SourceCost *)a;
  const SourceCost *y = (const SourceCost *)b;
  if (x->time_ns != y->time_ns) return (x->time_ns < y->time_ns) ? 1 : -1;
  if (x->count != y->count) return (x->count < y->count) ? 1 : -1;
  return (x->source > y->source) - (x->source < y->source);
}

static SourceCost *build_source_costs(const gpu_core_profile *r, uint32_t *out_n) {
  *out_n = 0;
  if (r->nd == 0) return NULL;
  uint32_t cap = r->nsrc + 2;
  SourceCost *arr = calloc(cap, sizeof(*arr));
  if (!arr) return NULL;
  uint32_t n = 0;

  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    SourceCost *sc = NULL;
    for (uint32_t k = 0; k < n; k++) {
      if (arr[k].source == d->source) { sc = &arr[k]; break; }
    }
    if (!sc) {
      if (n >= cap) break;
      sc = &arr[n++];
      sc->source = d->source;
      sc->first_label = d->label;
    } else if (sc->first_label != d->label) {
      int seen = 0;
      for (uint32_t j = 0; j < i; j++) {
        if (r->d[j].source == d->source && r->d[j].label == d->label) { seen = 1; break; }
      }
      if (!seen) sc->extra_labels++;
    }
    sc->count++;
    if (d->bytes <= UINT64_MAX - sc->bytes) sc->bytes += d->bytes;
    else sc->bytes = UINT64_MAX;
    if (d->batch != PROF_NOT_RUN && d->end > d->start) {
      sc->time_ns += d->end - d->start;
    }
  }
  if (n > 1) qsort(arr, n, sizeof(*arr), cmp_source_cost_desc);
  *out_n = n;
  return arr;
}

/* ---- Embedded JSON data for interactive SVG charts ---- */

static void emit_report_json(ProfStrBuf *sb, const gpu_core_profile *r) {
  const double total_us = (double)(r->end - r->start) / 1000.0;
  sb_catf(sb, "{\"total_us\":%.3f,\"clock\":%s,\"measured_bw\":",
          total_us, r->timestamps ? "\"gpu\"" : "\"cpu\"");
  gpu_prof_sb_json_float_or_null(sb, r->bw_gb_s, r->bw_valid && r->bw_gb_s > 0.0);

  sb_cat_cstr(sb, ",\"records\":[");
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    double ts = (double)gpu_prof_since(r, d->record_start) / 1000.0;
    double te = (double)gpu_prof_since(r, d->record_end) / 1000.0;
    if (i > 0) sb_cat_cstr(sb, ",");
    sb_cat_cstr(sb, "{\"label\":");
    sb_script_json_str(sb, gpu_prof_label_of(r, d));
    sb_catf(sb, ",\"ts\":%.3f,\"dur\":%.3f}", ts, te > ts ? te - ts : 0.0);
  }

  sb_cat_cstr(sb, "],\"transfers\":[");
  for (uint32_t i = 0; i < r->nt; i++) {
    double ts = (double)gpu_prof_since(r, r->t[i].start) / 1000.0;
    double te = (double)gpu_prof_since(r, r->t[i].end) / 1000.0;
    if (i > 0) sb_cat_cstr(sb, ",");
    sb_catf(sb, "{\"ts\":%.3f,\"dur\":%.3f,\"bytes\":%llu}",
            ts, te > ts ? te - ts : 0.0, (unsigned long long)r->t[i].bytes);
  }

  sb_cat_cstr(sb, "],\"gcs\":[");
  for (uint32_t i = 0; i < r->ng; i++) {
    const ProfGcEvent *g = &r->g[i];
    double ts = (double)gpu_prof_since(r, g->start) / 1000.0;
    double te = (double)gpu_prof_since(r, g->end) / 1000.0;
    uint64_t freed = g->bytes_before > g->bytes_after ? g->bytes_before - g->bytes_after : 0;
    if (i > 0) sb_cat_cstr(sb, ",");
    sb_catf(sb, "{\"reason\":\"%s\",\"ts\":%.3f,\"dur\":%.3f,\"freed\":%llu}",
            g->retry ? "oom_retry" : "threshold",
            ts, te > ts ? te - ts : 0.0, (unsigned long long)freed);
  }

  sb_cat_cstr(sb, "],\"waits\":[");
  for (uint32_t i = 0; i < r->nb; i++) {
    const ProfBatch *b = &r->b[i];
    double ts = (double)gpu_prof_since(r, b->start) / 1000.0;
    double te = (double)gpu_prof_since(r, b->end) / 1000.0;
    if (i > 0) sb_cat_cstr(sb, ",");
    sb_catf(sb, "{\"batch\":%u,\"reason\":\"%s\",\"dispatches\":%u,\"ts\":%.3f,\"dur\":%.3f,\"gpu_us\":",
            (unsigned)i, gpu_prof_reason_name(b->reason), (unsigned)b->dispatches,
            ts, te > ts ? te - ts : 0.0);
    gpu_prof_sb_json_float_or_null(sb, (double)b->gpu_ns / 1000.0, b->gpu);
    sb_cat_cstr(sb, "}");
  }

  sb_cat_cstr(sb, "],\"dispatches\":[");
  int first_d = 1;
  for (uint32_t i = 0; i < r->nd; i++) {
    const ProfDispatch *d = &r->d[i];
    if (d->batch == PROF_NOT_RUN) continue;
    double ts = (double)gpu_prof_since(r, d->start) / 1000.0;
    double te = (double)gpu_prof_since(r, d->end) / 1000.0;
    int bw_ok = 0, ratio_ok = 0;
    double bw = gpu_prof_dispatch_bw(d, &bw_ok);
    double ratio = gpu_prof_ratio_to_peak(bw, bw_ok, r, &ratio_ok);
    uint32_t fg = gpu_prof_fusion_group_of(r, i);
    if (!first_d) sb_cat_cstr(sb, ",");
    first_d = 0;
    sb_cat_cstr(sb, "{\"label\":");
    sb_script_json_str(sb, gpu_prof_label_of(r, d));
    sb_cat_cstr(sb, ",\"source\":");
    sb_script_json_str(sb, gpu_prof_source_of(r, d));
    sb_catf(sb, ",\"batch\":%u,\"ts\":%.3f,\"dur\":%.3f,\"bytes\":%llu,\"bw\":",
            (unsigned)d->batch, ts, te > ts ? te - ts : 0.0, (unsigned long long)d->bytes);
    gpu_prof_sb_json_float_or_null(sb, bw, bw_ok);
    sb_cat_cstr(sb, ",\"ratio\":");
    gpu_prof_sb_json_float_or_null(sb, ratio, ratio_ok);
    sb_cat_cstr(sb, ",\"bn\":");
    sb_script_json_str(sb, gpu_prof_bottleneck_name(d->bottleneck));
    if (fg != PROF_NOT_RUN) sb_catf(sb, ",\"fg\":%u}", (unsigned)fg);
    else sb_cat_cstr(sb, ",\"fg\":null}");
  }

  sb_cat_cstr(sb, "],\"memory\":[");
  sb_catf(sb, "{\"ts\":0.000,\"live\":%llu,\"pool\":%llu,\"kind\":\"start\"}",
          (unsigned long long)r->mem_start_live, (unsigned long long)r->mem_start_pool);
  for (uint32_t i = 0; i < r->nm; i++) {
    const ProfMemEvent *e = &r->m[i];
    double ts = (double)gpu_prof_since(r, e->time_ns) / 1000.0;
    sb_catf(sb, ",{\"ts\":%.3f,\"live\":%llu,\"pool\":%llu,\"kind\":\"%s\"}",
            ts, (unsigned long long)e->live_bytes, (unsigned long long)e->pool_bytes,
            gpu_prof_mem_kind_name(e->kind));
  }
  sb_catf(sb, ",{\"ts\":%.3f,\"live\":%llu,\"pool\":%llu,\"kind\":\"end\"}]}",
          total_us, (unsigned long long)r->mem_end_live, (unsigned long long)r->mem_end_pool);
}

/* ---- Standalone HTML CSS & JS (zero external dependencies) ---- */

static const char HTML_STYLE[] =
  ":root{--bg:#0f172a;--card:#1e293b;--border:#334155;--fg:#e2e8f0;--muted:#94a3b8;"
  "--accent:#38bdf8;--green:#34d399;--amber:#fbbf24;--red:#f87171;--purple:#a78bfa;}\n"
  "@media(prefers-color-scheme:light){:root{--bg:#f8fafc;--card:#ffffff;--border:#e2e8f0;"
  "--fg:#0f172a;--muted:#475569;--accent:#0284c7;--green:#059669;--amber:#d97706;"
  "--red:#dc2626;--purple:#7c3aed;}}\n"
  "*{box-sizing:border-box;}\n"
  "body{margin:0;padding:24px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
  "background:var(--bg);color:var(--fg);line-height:1.5;}\n"
  "main{max-width:1200px;margin:0 auto;}\n"
  "h1{margin:0 0 6px;font-size:1.5rem;}\n"
  "h2{margin:28px 0 12px;font-size:1.15rem;border-bottom:1px solid var(--border);padding-bottom:6px;}\n"
  ".sub{color:var(--muted);font-size:.9rem;margin-bottom:18px;}\n"
  ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0;}\n"
  ".card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px;}\n"
  ".k{font-size:.75rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);}\n"
  ".v{font-size:1.25rem;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums;}\n"
  ".v-sm{font-size:.82rem;color:var(--muted);margin-top:2px;}\n"
  ".panel{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px;margin:12px 0;overflow-x:auto;}\n"
  "table{width:100%;border-collapse:collapse;font-size:.86rem;font-variant-numeric:tabular-nums;}\n"
  "th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--border);vertical-align:top;}\n"
  "th{color:var(--muted);font-weight:600;white-space:nowrap;}\n"
  "td.num,th.num{text-align:right;}\n"
  "code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.83rem;}\n"
  ".badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.74rem;font-weight:600;}\n"
  ".b-mem{background:rgba(56,189,248,.18);color:var(--accent);}\n"
  ".b-launch{background:rgba(251,191,36,.2);color:var(--amber);}\n"
  ".b-comp{background:rgba(167,139,250,.2);color:var(--purple);}\n"
  ".b-none{background:rgba(148,163,184,.18);color:var(--muted);}\n"
  ".warn{background:rgba(248,113,113,.14);border:1px solid var(--red);border-radius:8px;padding:10px 14px;margin:8px 0;font-size:.9rem;}\n"
  ".fuse-card{background:var(--card);border:1px solid var(--border);border-left:4px solid var(--green);"
  "border-radius:8px;padding:12px 14px;margin:10px 0;}\n"
  ".bar-wrap{width:120px;height:8px;background:var(--border);border-radius:4px;overflow:hidden;display:inline-block;vertical-align:middle;margin-right:6px;}\n"
  ".bar{height:100%;background:var(--accent);}\n"
  ".controls{display:flex;gap:8px;align-items:center;margin-bottom:8px;flex-wrap:wrap;}\n"
  "button{background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:4px 10px;cursor:pointer;font-size:.82rem;}\n"
  "button:hover{border-color:var(--accent);}\n"
  ".tip{position:fixed;pointer-events:none;background:#020617;color:#f8fafc;border:1px solid #475569;"
  "border-radius:6px;padding:8px 10px;font-size:.78rem;max-width:340px;z-index:99;display:none;white-space:pre-line;}\n"
  ".legend{display:flex;gap:14px;font-size:.8rem;color:var(--muted);margin-top:8px;flex-wrap:wrap;}\n"
  ".dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:middle;}\n"
  "svg text{fill:var(--fg);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;}\n";

static const char HTML_SCRIPT[] =
  "(function(){\n"
  "const D=JSON.parse(document.getElementById('profile-data').textContent);\n"
  "const tip=document.getElementById('tip');\n"
  "function showTip(e,t){tip.textContent=t;tip.style.display='block';moveTip(e);}\n"
  "function moveTip(e){tip.style.left=Math.min(e.clientX+14,window.innerWidth-360)+'px';tip.style.top=Math.min(e.clientY+14,window.innerHeight-140)+'px';}\n"
  "function hideTip(){tip.style.display='none';}\n"
  "const NS='http://www.w3.org/2000/svg';\n"
  "function el(tag,attrs,text){const n=document.createElementNS(NS,tag);for(const k in attrs)n.setAttribute(k,attrs[k]);if(text!==undefined)n.textContent=text;return n;}\n"
  "const bnColor={memory_bound:'#38bdf8',launch_bound:'#fbbf24',compute_bound:'#a78bfa'};\n"
  "let zoom=1;\n"
  "function fmtB(b){if(b>=1073741824)return(b/1073741824).toFixed(2)+' GiB';if(b>=1048576)return(b/1048576).toFixed(2)+' MiB';if(b>=1024)return(b/1024).toFixed(1)+' KiB';return b+' B';}\n"
  "function drawTimeline(){\n"
  "  const box=document.getElementById('timeline-svg');box.innerHTML='';\n"
  "  const W=Math.max(880,Math.round(880*zoom)),padL=90,padR=24,plotW=W-padL-padR,H=195;\n"
  "  const maxT=Math.max(D.total_us,0.001);\n"
  "  const sx=t=>padL+(t/maxT)*plotW;\n"
  "  const sw=d=>Math.max(2,(d/maxT)*plotW);\n"
  "  const svg=el('svg',{width:W,height:H,viewBox:'0 0 '+W+' '+H});\n"
  "  const tracks=[{y:28,h:34,name:'Host / GC'},{y:76,h:34,name:'Wait'},{y:124,h:38,name:'GPU ('+D.clock+')'}];\n"
  "  tracks.forEach(tr=>{\n"
  "    svg.appendChild(el('rect',{x:padL,y:tr.y,width:plotW,height:tr.h,fill:'rgba(148,163,184,0.08)',rx:4}));\n"
  "    svg.appendChild(el('text',{x:padL-8,y:tr.y+tr.h/2+4,'text-anchor':'end','font-size':11,opacity:.8},tr.name));\n"
  "  });\n"
  "  for(let i=0;i<=5;i++){\n"
  "    const t=maxT*i/5,x=sx(t);\n"
  "    svg.appendChild(el('line',{x1:x,y1:22,x2:x,y2:168,stroke:'rgba(148,163,184,0.2)','stroke-dasharray':'2,3'}));\n"
  "    svg.appendChild(el('text',{x:x,y:184,'text-anchor':'middle','font-size':10,opacity:.7},t.toFixed(1)+' us'));\n"
  "  }\n"
  "  function addSlice(x,y,w,h,fill,info){\n"
  "    const r=el('rect',{x:x,y:y,width:w,height:h,fill:fill,rx:2,opacity:.9});\n"
  "    r.addEventListener('mouseenter',e=>showTip(e,info));\n"
  "    r.addEventListener('mousemove',moveTip);\n"
  "    r.addEventListener('mouseleave',hideTip);\n"
  "    svg.appendChild(r);\n"
  "  }\n"
  "  D.records.forEach(r=>addSlice(sx(r.ts),30,sw(r.dur),14,'#64748b','record '+r.label+'\\n'+r.dur.toFixed(2)+' us @ '+r.ts.toFixed(1)+' us'));\n"
  "  D.transfers.forEach(t=>addSlice(sx(t.ts),46,sw(t.dur),14,'#2dd4bf','transfer (map)\\n'+fmtB(t.bytes)+', '+t.dur.toFixed(2)+' us'));\n"
  "  D.gcs.forEach(g=>addSlice(sx(g.ts),28,Math.max(4,sw(g.dur)),34,'#f87171','GC ('+g.reason+')\\n'+g.dur.toFixed(2)+' us, freed '+fmtB(g.freed)));\n"
  "  D.waits.forEach(w=>addSlice(sx(w.ts),78,sw(w.dur),30,'#fb923c','wait ('+w.reason+') batch '+w.batch+'\\n'+w.dispatches+' dispatches, host '+w.dur.toFixed(2)+' us'+(w.gpu_us!==null?', GPU '+w.gpu_us.toFixed(2)+' us':'')));\n"
  "  D.dispatches.forEach(d=>{\n"
  "    const col=bnColor[d.bn]||'#34d399';\n"
  "    const info=d.label+(d.source?' ['+d.source+']':'')+'\\n'+d.dur.toFixed(2)+' us, '+fmtB(d.bytes)\n"
  "      +(d.bw!==null?'\\n'+d.bw.toFixed(3)+' GB/s'+(d.ratio!==null?' ('+(d.ratio*100).toFixed(1)+'% peak)':''):'')\n"
  "      +(d.bn?'\\nbottleneck: '+d.bn:'')+(d.fg!==null?'\\nfusion group #'+d.fg:'');\n"
  "    addSlice(sx(d.ts),126,sw(d.dur),34,col,info);\n"
  "  });\n"
  "  box.appendChild(svg);\n"
  "}\n"
  "function drawMemory(){\n"
  "  const box=document.getElementById('memory-svg');if(!box)return;box.innerHTML='';\n"
  "  const W=880,H=180,padL=76,padR=24,padT=18,padB=30,plotW=W-padL-padR,plotH=H-padT-padB;\n"
  "  const maxT=Math.max(D.total_us,0.001);\n"
  "  let maxB=1;D.memory.forEach(m=>{if(m.live+m.pool>maxB)maxB=m.live+m.pool;});\n"
  "  const sx=t=>padL+(t/maxT)*plotW,sy=b=>padT+plotH-(b/maxB)*plotH;\n"
  "  const svg=el('svg',{width:'100%',viewBox:'0 0 '+W+' '+H});\n"
  "  for(let i=0;i<=4;i++){\n"
  "    const b=maxB*i/4,y=sy(b);\n"
  "    svg.appendChild(el('line',{x1:padL,y1:y,x2:W-padR,y2:y,stroke:'rgba(148,163,184,0.2)'}));\n"
  "    svg.appendChild(el('text',{x:padL-8,y:y+4,'text-anchor':'end','font-size':10,opacity:.75},fmtB(b)));\n"
  "  }\n"
  "  if(D.memory.length>=2){\n"
  "    let pTot='M '+sx(D.memory[0].ts)+' '+sy(D.memory[0].live+D.memory[0].pool);\n"
  "    let pLive='M '+sx(D.memory[0].ts)+' '+sy(D.memory[0].live);\n"
  "    for(let i=1;i<D.memory.length;i++){\n"
  "      const pr=D.memory[i-1],cu=D.memory[i];\n"
  "      pTot+=' L '+sx(cu.ts)+' '+sy(pr.live+pr.pool)+' L '+sx(cu.ts)+' '+sy(cu.live+cu.pool);\n"
  "      pLive+=' L '+sx(cu.ts)+' '+sy(pr.live)+' L '+sx(cu.ts)+' '+sy(cu.live);\n"
  "    }\n"
  "    svg.appendChild(el('path',{d:pTot,fill:'none',stroke:'#2dd4bf','stroke-width':2}));\n"
  "    svg.appendChild(el('path',{d:pLive,fill:'none',stroke:'#38bdf8','stroke-width':2.2}));\n"
  "  }\n"
  "  D.gcs.forEach(g=>{\n"
  "    const x=sx(g.ts);\n"
  "    const ln=el('line',{x1:x,y1:padT,x2:x,y2:padT+plotH,stroke:'#f87171','stroke-width':2,'stroke-dasharray':'4,2'});\n"
  "    ln.addEventListener('mouseenter',e=>showTip(e,'GC ('+g.reason+'): '+g.dur.toFixed(2)+' us, freed '+fmtB(g.freed)));\n"
  "    ln.addEventListener('mousemove',moveTip);ln.addEventListener('mouseleave',hideTip);\n"
  "    svg.appendChild(ln);\n"
  "  });\n"
  "  svg.appendChild(el('text',{x:padL,y:H-8,'font-size':10,opacity:.7},'0 us'));\n"
  "  svg.appendChild(el('text',{x:W-padR,y:H-8,'text-anchor':'end','font-size':10,opacity:.7},maxT.toFixed(1)+' us'));\n"
  "  box.appendChild(svg);\n"
  "}\n"
  "function drawRoofline(){\n"
  "  const box=document.getElementById('roofline-svg');if(!box)return;box.innerHTML='';\n"
  "  const pts=D.dispatches.filter(d=>d.bytes>0&&d.bw!==null&&d.bw>0);\n"
  "  if(!pts.length){box.textContent='No timed dispatches with byte counts.';return;}\n"
  "  const W=880,H=200,padL=76,padR=24,padT=20,padB=34,plotW=W-padL-padR,plotH=H-padT-padB;\n"
  "  let minX=Infinity,maxX=1,maxY=D.measured_bw||0.001;\n"
  "  pts.forEach(p=>{if(p.bytes<minX)minX=p.bytes;if(p.bytes>maxX)maxX=p.bytes;if(p.bw>maxY)maxY=p.bw;});\n"
  "  const lmin=Math.log10(Math.max(1,minX)),lmax=Math.max(lmin+1,Math.log10(maxX*2));\n"
  "  maxY*=1.15;\n"
  "  const sx=b=>padL+((Math.log10(Math.max(1,b))-lmin)/(lmax-lmin))*plotW;\n"
  "  const sy=y=>padT+plotH-(y/maxY)*plotH;\n"
  "  const svg=el('svg',{width:'100%',viewBox:'0 0 '+W+' '+H});\n"
  "  for(let i=0;i<=4;i++){\n"
  "    const yv=maxY*i/4,y=sy(yv);\n"
  "    svg.appendChild(el('line',{x1:padL,y1:y,x2:W-padR,y2:y,stroke:'rgba(148,163,184,0.2)'}));\n"
  "    svg.appendChild(el('text',{x:padL-8,y:y+4,'text-anchor':'end','font-size':10,opacity:.75},yv.toFixed(2)+' GB/s'));\n"
  "  }\n"
  "  if(D.measured_bw){\n"
  "    const y=sy(D.measured_bw);\n"
  "    svg.appendChild(el('line',{x1:padL,y1:y,x2:W-padR,y2:y,stroke:'#f87171','stroke-width':1.5,'stroke-dasharray':'6,4'}));\n"
  "    svg.appendChild(el('text',{x:W-padR-4,y:y-5,'text-anchor':'end','font-size':10,fill:'#f87171'},'Measured Copy BW: '+D.measured_bw.toFixed(2)+' GB/s'));\n"
  "  }\n"
  "  pts.forEach(p=>{\n"
  "    const c=el('circle',{cx:sx(p.bytes),cy:sy(p.bw),r:5,fill:bnColor[p.bn]||'#34d399',opacity:.85});\n"
  "    c.addEventListener('mouseenter',e=>showTip(e,p.label+'\\n'+fmtB(p.bytes)+', '+p.bw.toFixed(3)+' GB/s'+(p.bn?' ('+p.bn+')':'')));\n"
  "    c.addEventListener('mousemove',moveTip);c.addEventListener('mouseleave',hideTip);\n"
  "    svg.appendChild(c);\n"
  "  });\n"
  "  svg.appendChild(el('text',{x:padL+plotW/2,y:H-8,'text-anchor':'middle','font-size':10,opacity:.75},'Bound Buffer Bytes (log10 scale)'));\n"
  "  box.appendChild(svg);\n"
  "}\n"
  "document.getElementById('z-in').onclick=()=>{zoom=Math.min(8,zoom*1.5);drawTimeline();};\n"
  "document.getElementById('z-out').onclick=()=>{zoom=Math.max(1,zoom/1.5);drawTimeline();};\n"
  "document.getElementById('z-reset').onclick=()=>{zoom=1;drawTimeline();};\n"
  "drawTimeline();drawRoofline();drawMemory();\n"
  "})();\n";

static const char *badge_class(uint8_t bn) {
  switch (bn) {
    case PROF_BOTTLENECK_MEMORY_BOUND:  return "b-mem";
    case PROF_BOTTLENECK_LAUNCH_BOUND:  return "b-launch";
    case PROF_BOTTLENECK_COMPUTE_BOUND: return "b-comp";
    default:                            return "b-none";
  }
}

const char *gpu_core_profile_html(gpu_core_profile *r) {
  if (!r) return "";
  if (r->html_cache) return r->html_cache;

  ProfStrBuf sb;
  sb_init(&sb, 16384);
  char b1[32], b2[32], u1[32], u2[32];

  uint64_t total_disp_ns = 0;
  for (uint32_t i = 0; i < r->nd; i++) {
    if (r->d[i].batch != PROF_NOT_RUN && r->d[i].end > r->d[i].start) {
      total_disp_ns += r->d[i].end - r->d[i].start;
    }
  }
  uint64_t total_wait_ns = 0;
  for (uint32_t i = 0; i < r->nb; i++) {
    total_wait_ns += r->b[i].end - r->b[i].start;
  }
  const double wall_us = (double)(r->end - r->start) / 1000.0;
  const double gpu_us = (double)total_disp_ns / 1000.0;
  const uint32_t pool_ops = r->mem_pool_hits + r->mem_pool_misses;

  sb_cat_cstr(&sb, "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
  sb_cat_cstr(&sb, "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n");
  sb_cat_cstr(&sb, "<title>GPU.profile Report - ");
  sb_html_esc(&sb, r->device);
  sb_cat_cstr(&sb, "</title>\n<style>\n");
  sb_cat_cstr(&sb, HTML_STYLE);
  sb_cat_cstr(&sb, "</style>\n</head>\n<body>\n<main>\n");

  /* Header */
  sb_cat_cstr(&sb, "<h1>GPU.profile Report</h1>\n<div class=\"sub\">Device: <strong>");
  sb_html_esc(&sb, r->device);
  sb_cat_cstr(&sb, "</strong> &middot; ");
  sb_html_esc(&sb, gpu_prof_clock_words(r));
  sb_cat_cstr(&sb, "</div>\n");

  /* Warnings banner if any */
  for (uint32_t i = 0; i < r->nwarnings; i++) {
    sb_cat_cstr(&sb, "<div class=\"warn\"><strong>Diagnostic warning:</strong> ");
    sb_html_esc(&sb, r->warnings[i]);
    sb_cat_cstr(&sb, "</div>\n");
  }

  /* KPI Grid */
  sb_cat_cstr(&sb, "<div class=\"grid\">\n");
  sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Wall Time</div><div class=\"v\">%s</div><div class=\"v-sm\">%.3f us</div></div>\n",
          fmt_us_human(u1, sizeof(u1), wall_us), wall_us);
  sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Dispatch Time (%s)</div><div class=\"v\">%s</div><div class=\"v-sm\">wait: %s</div></div>\n",
          r->timestamps ? "GPU" : "CPU",
          fmt_us_human(u1, sizeof(u1), gpu_us),
          fmt_us_human(u2, sizeof(u2), (double)total_wait_ns / 1000.0));
  sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Dispatches / Waits</div><div class=\"v\">%u / %u</div><div class=\"v-sm\">%u transfers, %u fuse hints</div></div>\n",
          (unsigned)r->nd, (unsigned)r->nb, (unsigned)r->nt, (unsigned)r->nf);
  if (r->bw_valid && r->bw_gb_s > 0.0) {
    sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Device Copy BW</div><div class=\"v\">%.2f GB/s</div><div class=\"v-sm\">%s clock</div></div>\n",
            r->bw_gb_s, r->bw_gpu ? "GPU" : "CPU");
  } else {
    sb_cat_cstr(&sb, "<div class=\"card\"><div class=\"k\">Device Copy BW</div><div class=\"v\">-</div><div class=\"v-sm\">call GPU.measure_bandwidth</div></div>\n");
  }
  sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Peak GPU Memory</div><div class=\"v\">%s</div><div class=\"v-sm\">live peak: %s</div></div>\n",
          fmt_bytes(b1, sizeof(b1), r->mem_peak_total),
          fmt_bytes(b2, sizeof(b2), r->mem_peak_live));
  if (pool_ops > 0) {
    sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Buffer Pool Hit Rate</div><div class=\"v\">%.1f%%</div><div class=\"v-sm\">%u hits / %u misses</div></div>\n",
            100.0 * (double)r->mem_pool_hits / (double)pool_ops,
            (unsigned)r->mem_pool_hits, (unsigned)r->mem_pool_misses);
  } else {
    sb_cat_cstr(&sb, "<div class=\"card\"><div class=\"k\">Buffer Pool Hit Rate</div><div class=\"v\">-</div><div class=\"v-sm\">0 allocations</div></div>\n");
  }
  sb_catf(&sb, "<div class=\"card\"><div class=\"k\">Runtime GC Pauses</div><div class=\"v\">%u</div><div class=\"v-sm\">total %s (max %s)</div></div>\n",
          (unsigned)r->ng,
          fmt_us_human(u1, sizeof(u1), (double)r->gc_total_ns / 1000.0),
          fmt_us_human(u2, sizeof(u2), (double)r->gc_max_ns / 1000.0));
  sb_cat_cstr(&sb, "</div>\n");

  /* 1. CPU / Wait / GPU Timeline */
  sb_cat_cstr(&sb, "<h2>CPU / Wait / GPU Timeline</h2>\n<div class=\"panel\">\n");
  sb_cat_cstr(&sb, "<div class=\"controls\"><button id=\"z-in\">Zoom +</button><button id=\"z-out\">Zoom -</button><button id=\"z-reset\">Reset</button></div>\n");
  sb_cat_cstr(&sb, "<div id=\"timeline-svg\"></div>\n");
  sb_cat_cstr(&sb, "<div class=\"legend\">"
                   "<span><i class=\"dot\" style=\"background:#64748b\"></i>Record</span>"
                   "<span><i class=\"dot\" style=\"background:#2dd4bf\"></i>Transfer</span>"
                   "<span><i class=\"dot\" style=\"background:#f87171\"></i>GC pause</span>"
                   "<span><i class=\"dot\" style=\"background:#fb923c\"></i>Wait</span>"
                   "<span><i class=\"dot\" style=\"background:#38bdf8\"></i>Memory-bound</span>"
                   "<span><i class=\"dot\" style=\"background:#fbbf24\"></i>Launch-bound</span>"
                   "<span><i class=\"dot\" style=\"background:#a78bfa\"></i>Compute-bound</span>"
                   "<span><i class=\"dot\" style=\"background:#34d399\"></i>Unclassified GPU</span>"
                   "</div>\n</div>\n");

  /* 2. Per-Ruby-line cost breakdown */
  sb_cat_cstr(&sb, "<h2>Per-Ruby-Line Cost Breakdown</h2>\n<div class=\"panel\">\n");
  uint32_t nsc = 0;
  SourceCost *sc = build_source_costs(r, &nsc);
  if (nsc == 0) {
    sb_cat_cstr(&sb, "<div class=\"sub\">No dispatches recorded in this profile.</div>\n");
  } else {
    sb_cat_cstr(&sb, "<table><thead><tr><th>Ruby Source</th><th>Operations</th><th class=\"num\">Dispatches</th>"
                     "<th class=\"num\">Time (us)</th><th>Share</th><th class=\"num\">Bytes</th><th class=\"num\">GB/s</th></tr></thead><tbody>\n");
    for (uint32_t i = 0; i < nsc; i++) {
      const char *src = sc[i].source < r->nsrc ? r->src[sc[i].source] : "(no source info)";
      const char *lbl = sc[i].first_label < r->nl ? r->l[sc[i].first_label] : "unnamed";
      double us = (double)sc[i].time_ns / 1000.0;
      double share = total_disp_ns > 0 ? 100.0 * (double)sc[i].time_ns / (double)total_disp_ns : 0.0;
      sb_cat_cstr(&sb, "<tr><td><code>");
      sb_html_esc(&sb, src);
      sb_cat_cstr(&sb, "</code></td><td><code>");
      sb_html_esc(&sb, lbl);
      sb_cat_cstr(&sb, "</code>");
      if (sc[i].extra_labels > 0) sb_catf(&sb, " (+%u)", (unsigned)sc[i].extra_labels);
      sb_catf(&sb, "</td><td class=\"num\">%u</td><td class=\"num\">%.3f</td>"
                   "<td><span class=\"bar-wrap\"><span class=\"bar\" style=\"width:%.1f%%\"></span></span>%.1f%%</td>"
                   "<td class=\"num\">%s</td><td class=\"num\">",
              (unsigned)sc[i].count, us, share > 100.0 ? 100.0 : share, share,
              fmt_bytes(b1, sizeof(b1), sc[i].bytes));
      if (sc[i].bytes > 0 && sc[i].time_ns > 0) {
        sb_catf(&sb, "%.3f", (double)sc[i].bytes / (double)sc[i].time_ns);
      } else {
        sb_cat_cstr(&sb, "-");
      }
      sb_cat_cstr(&sb, "</td></tr>\n");
    }
    sb_cat_cstr(&sb, "</tbody></table>\n");
  }
  free(sc);
  sb_cat_cstr(&sb, "</div>\n");

  /* 3. Roofline classification & Operations */
  sb_cat_cstr(&sb, "<h2>Roofline Classification &amp; Operations</h2>\n<div class=\"panel\">\n");
  if (!r->bw_valid || !(r->bw_gb_s > 0.0)) {
    sb_cat_cstr(&sb, "<div class=\"sub\">Run <code>GPU.measure_bandwidth</code> (or <code>GPU.profile(bandwidth: true)</code>) to enable automatic roofline classification against measured device copy bandwidth.</div>\n");
  } else {
    sb_catf(&sb, "<div class=\"sub\">Dispatches: "
                 "<span class=\"badge b-mem\">memory_bound: %u</span> "
                 "<span class=\"badge b-launch\">launch_bound: %u</span> "
                 "<span class=\"badge b-comp\">compute_bound: %u</span> "
                 "<span class=\"badge b-none\">unclassified: %u</span></div>\n",
            (unsigned)r->roof_counts[PROF_BOTTLENECK_MEMORY_BOUND],
            (unsigned)r->roof_counts[PROF_BOTTLENECK_LAUNCH_BOUND],
            (unsigned)r->roof_counts[PROF_BOTTLENECK_COMPUTE_BOUND],
            (unsigned)r->roof_counts[PROF_BOTTLENECK_NONE]);
  }
  sb_cat_cstr(&sb, "<div id=\"roofline-svg\"></div>\n");
  if (r->nrops > 0) {
    sb_cat_cstr(&sb, "<table><thead><tr><th>Operation</th><th class=\"num\">Count</th><th class=\"num\">Time (us)</th>"
                     "<th class=\"num\">Bytes</th><th class=\"num\">GB/s</th><th class=\"num\">% Peak</th>"
                     "<th>Bottleneck</th><th>Hint</th></tr></thead><tbody>\n");
    for (uint32_t i = 0; i < r->nrops; i++) {
      const ProfRooflineOp *op = &r->rops[i];
      const char *bn = gpu_prof_bottleneck_name(op->bottleneck);
      sb_cat_cstr(&sb, "<tr><td><code>");
      sb_html_esc(&sb, op->label < r->nl ? r->l[op->label] : "unnamed");
      sb_catf(&sb, "</code></td><td class=\"num\">%u</td><td class=\"num\">%.3f</td><td class=\"num\">%s</td><td class=\"num\">",
              (unsigned)op->count, (double)op->time_ns / 1000.0, fmt_bytes(b1, sizeof(b1), op->bytes));
      if (op->bw_ok) sb_catf(&sb, "%.3f", op->bw_gb_s);
      else sb_cat_cstr(&sb, "-");
      sb_cat_cstr(&sb, "</td><td class=\"num\">");
      if (op->ratio_ok) sb_catf(&sb, "%.1f%%", op->ratio * 100.0);
      else sb_cat_cstr(&sb, "-");
      sb_catf(&sb, "</td><td><span class=\"badge %s\">%s</span></td><td>",
              badge_class(op->bottleneck), bn ? bn : "unclassified");
      sb_html_esc(&sb, op->hint ? op->hint : "-");
      sb_cat_cstr(&sb, "</td></tr>\n");
    }
    sb_cat_cstr(&sb, "</tbody></table>\n");
  }
  sb_cat_cstr(&sb, "</div>\n");

  /* 4. Concrete GPU.fuse suggestions */
  sb_cat_cstr(&sb, "<h2>Concrete GPU.fuse Suggestions</h2>\n");
  if (r->nf == 0) {
    sb_cat_cstr(&sb, "<div class=\"panel\"><div class=\"sub\">No fusible element-wise dispatch chains detected.</div></div>\n");
  } else {
    for (uint32_t i = 0; i < r->nf; i++) {
      const FusionRun *fr = &r->f[i];
      uint64_t saved_bytes = (fr->bytes > 0 && fr->count > 1)
                               ? (uint64_t)(fr->count - 1) * 2ULL * fr->bytes
                               : 0;
      sb_catf(&sb, "<div class=\"fuse-card\"><strong>Fusion Group #%u</strong> (batch %u, %u dispatches, %llu elements, %.3f us)",
              (unsigned)i, (unsigned)fr->batch, (unsigned)fr->count,
              (unsigned long long)fr->elements, (double)fr->time_ns / 1000.0);
      sb_cat_cstr(&sb, "<div style=\"margin-top:6px\">Chain: <code>");
      for (uint32_t k = 0; k < fr->count; k++) {
        if (k > 0) sb_cat_cstr(&sb, " -&gt; ");
        sb_html_esc(&sb, gpu_prof_label_of(r, &r->d[fr->start + k]));
      }
      sb_cat_cstr(&sb, "</code></div>");
      const char *src = fr->start < r->nd ? gpu_prof_source_of(r, &r->d[fr->start]) : NULL;
      if (src) {
        sb_cat_cstr(&sb, "<div class=\"v-sm\">Starts at <code>");
        sb_html_esc(&sb, src);
        sb_cat_cstr(&sb, "</code></div>");
      }
      if (saved_bytes > 0) {
        sb_catf(&sb, "<div class=\"v-sm\">Fusing eliminates ~%u intermediate buffer round-trip(s) (~%s of global memory traffic) and %u dispatch barrier(s).</div>",
                (unsigned)(fr->count - 1), fmt_bytes(b1, sizeof(b1), saved_bytes),
                (unsigned)(fr->count - 1));
      }
      sb_cat_cstr(&sb, "<div class=\"v-sm\">Hint: combine into <code>k = GPU.fuse { |x, ...| ... }; k.(...)</code></div></div>\n");
    }
  }

  /* 5. Memory, Buffer Pool & GC Timeline */
  sb_cat_cstr(&sb, "<h2>Memory, Buffer Pool &amp; GC Diagnostics</h2>\n<div class=\"panel\">\n");
  sb_cat_cstr(&sb, "<div id=\"memory-svg\"></div>\n");
  sb_cat_cstr(&sb, "<div class=\"legend\">"
                   "<span><i class=\"dot\" style=\"background:#38bdf8\"></i>Live GPU bytes</span>"
                   "<span><i class=\"dot\" style=\"background:#2dd4bf\"></i>Live + Pool bytes</span>"
                   "<span><i class=\"dot\" style=\"background:#f87171\"></i>Runtime GC pause</span>"
                   "</div>\n");

  if (r->ng > 0) {
    sb_cat_cstr(&sb, "<h3>Runtime GC Pause Events</h3>\n<table><thead><tr><th>#</th><th>Reason</th>"
                     "<th class=\"num\">Start (us)</th><th class=\"num\">Duration (us)</th>"
                     "<th class=\"num\">Before</th><th class=\"num\">After</th><th class=\"num\">Freed</th>"
                     "<th class=\"num\">Graveyard</th></tr></thead><tbody>\n");
    for (uint32_t i = 0; i < r->ng; i++) {
      const ProfGcEvent *g = &r->g[i];
      uint64_t freed = g->bytes_before > g->bytes_after ? g->bytes_before - g->bytes_after : 0;
      sb_catf(&sb, "<tr><td>%u</td><td><code>%s</code></td><td class=\"num\">%.3f</td><td class=\"num\">%.3f</td>"
                   "<td class=\"num\">%s</td><td class=\"num\">%s</td><td class=\"num\">%s</td><td class=\"num\">%s</td></tr>\n",
              (unsigned)i, g->retry ? "oom_retry" : "threshold",
              (double)gpu_prof_since(r, g->start) / 1000.0,
              (double)(g->end - g->start) / 1000.0,
              fmt_bytes(b1, sizeof(b1), g->bytes_before),
              fmt_bytes(b2, sizeof(b2), g->bytes_after),
              fmt_bytes(u1, sizeof(u1), freed),
              fmt_bytes(u2, sizeof(u2), g->graveyard_bytes));
    }
    sb_cat_cstr(&sb, "</tbody></table>\n");
  }

  if (r->nsites > 0) {
    sb_cat_cstr(&sb, "<h3>Peak Memory Contributors (Allocation Sites)</h3>\n<table><thead><tr><th>Allocation Site</th>"
                     "<th class=\"num\">Allocs</th><th class=\"num\">Total Allocated</th><th class=\"num\">Max Single</th>"
                     "<th class=\"num\">Pool Hits</th><th class=\"num\">Pool Misses</th></tr></thead><tbody>\n");
    for (uint32_t i = 0; i < r->nsites; i++) {
      const ProfAllocSite *s = &r->sites[i];
      const char *src = s->source < r->nsrc ? r->src[s->source] : "(no source info)";
      sb_cat_cstr(&sb, "<tr><td><code>");
      sb_html_esc(&sb, src);
      sb_catf(&sb, "</code></td><td class=\"num\">%u</td><td class=\"num\">%s</td><td class=\"num\">%s</td>"
                   "<td class=\"num\">%u</td><td class=\"num\">%u</td></tr>\n",
              (unsigned)s->count, fmt_bytes(b1, sizeof(b1), s->total_bytes),
              fmt_bytes(b2, sizeof(b2), s->max_bytes),
              (unsigned)s->pool_hits, (unsigned)s->pool_misses);
    }
    sb_cat_cstr(&sb, "</tbody></table>\n");
  } else {
    sb_cat_cstr(&sb, "<div class=\"sub\" style=\"margin-top:10px\">No buffer allocations occurred inside this profile block.</div>\n");
  }
  sb_cat_cstr(&sb, "</div>\n");

  sb_cat_cstr(&sb, "</main>\n<div id=\"tip\" class=\"tip\"></div>\n<script id=\"profile-data\" type=\"application/json\">");
  emit_report_json(&sb, r);
  sb_cat_cstr(&sb, "</script>\n<script>\n");
  sb_cat_cstr(&sb, HTML_SCRIPT);
  sb_cat_cstr(&sb, "</script>\n</body>\n</html>\n");

  r->html_cache = sb_finish(&sb);
  if (!r->html_cache) {
    gpu_core_fail(GPU_CORE_OUT_OF_MEMORY, "GPU::Profile#html: out of host memory");
    return NULL;
  }
  return r->html_cache;
}

long gpu_core_profile_write_html(gpu_core_profile *r, const char *path) {
  if (!r || !path) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU::Profile#write_html: missing path");
  }
  const char *html = gpu_core_profile_html(r);
  if (!html) return -1;
  FILE *f = fopen(path, "wb");
  if (!f) {
    int saved = errno;
    errno = saved;
    return gpu_core_fail(GPU_CORE_IO, "GPU::Profile#write_html(%.400s)", path);
  }
  size_t n = strlen(html);
  int ok = fwrite(html, 1, n, f) == n;
  int saved = errno;
  if (fclose(f) != 0 && ok) {
    ok = 0;
    saved = errno;
  }
  if (!ok) {
    errno = saved;
    return gpu_core_fail(GPU_CORE_IO, "GPU::Profile#write_html(%.400s)", path);
  }
  return 0;
}
