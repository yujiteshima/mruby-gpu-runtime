/* memory_adjust_test.c -- what the core tells the binding's GC of the buffers.
 *
 * A binding registers a hook (gpu_core_set_memory_adjust, gpu_core_internal.h)
 * that is told +n before the core asks for the memory of a buffer of n bytes,
 * and -n when the buffer is released or cannot be created. The binding for
 * mruby passes this on to mruby's GC, which may run then and there: the buffers
 * that it frees are released inside the call. test/runtime_test.rb tests that
 * with the real GC, where mruby has it.
 *
 * Here the hook and the collector are functions of this program. They write
 * down each call, so that the tests see the order too, and what happens when
 * a creation fails. Plain C, with no mruby and no Spinel. CI runs it like
 * restart_test.c, which also says what a scenario is: each starts with the
 * core down and leaves it down.
 *
 *   memory_adjust_test                 runs every scenario
 *   memory_adjust_test -l              lists them
 *   memory_adjust_test <name> ...      runs these
 *
 * They all hold with GPU_CORE_GC_STRESS=1 too.
 */
#include "gpu_core_internal.h"     /* gpu_core.h, and the hook */
#include "../capi/src/inc_spv.h"   /* a[i] += 1 for i < n: storage buffer 0, push constant n */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/* ---- Checks ---- */

static int passed = 0;
static int failed = 0;
static const char *scenario = "";

static void report(int ok, const char *format, ...) GPU_CORE_PRINTF(2, 3);
static void report(int ok, const char *format, ...) {
  if (ok) {
    passed++;
    return;
  }
  failed++;
  printf("FAIL %s: ", scenario);
  va_list ap;
  va_start(ap, format);
  vprintf(format, ap);
  va_end(ap);
  printf("\n");
}

static void equal(const char *what, int64_t actual, int64_t expected) {
  report(actual == expected, "%s: %lld, expected %lld", what, (long long)actual,
         (long long)expected);
}

/* ---- The GC of this program ---- */

static char calls[1024];           /* "+4096 -4096 gc ": what the core has called */
static int64_t counted = 0;        /* the sum of what the hook was told */
static int64_t least = 0;          /* the least it has been */
static int stress = 0;             /* the core has GPU_CORE_GC_STRESS on */

/* Buffers that nothing reaches any more. A GC releases them. */
static gpu_core_buffer *garbage[4];
static int garbage_count = 0;
static int adjust_collects = 0;    /* the GC runs when it is told +n, as mruby's may */

static void note(const char *format, ...) GPU_CORE_PRINTF(1, 2);
static void note(const char *format, ...) {
  const size_t used = strlen(calls);
  va_list ap;
  va_start(ap, format);
  vsnprintf(calls + used, sizeof(calls) - used, format, ap);
  va_end(ap);
}

static void release_garbage(void) {
  while (garbage_count > 0) gpu_core_buffer_release(garbage[--garbage_count]);
}

static void adjust(int64_t delta) {
  note("%+lld ", (long long)delta);
  counted += delta;
  if (counted < least) least = counted;
  if (delta > 0 && adjust_collects) release_garbage();
}

static int collect(void) {
  note("gc ");
  release_garbage();
  return 1;
}

/* The calls since the last time. `gc` stands for one of the core's own: with
 * the stress switch the core also runs one before each creation, once the
 * collect hook is registered. */
static void called(const char *when, const char *expected) {
  report(strcmp(calls, expected) == 0, "%s: the core called \"%s\", expected \"%s\"", when, calls,
         expected);
  calls[0] = '\0';
}

/* ---- The core, in the few words that the scenarios need ---- */

#define COUNT 1024                          /* floats in a buffer */
#define SIZE  (COUNT * sizeof(float))       /* 4096 bytes */

static gpu_core_buffer *buffer(size_t size, uint32_t usage, long dtype) {
  return gpu_core_buffer_create(size, usage, dtype, 0, 0, 0, 0, 0);
}

static gpu_core_buffer *floats(void) {
  gpu_core_buffer *b = buffer(SIZE, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32);
  report(b != NULL, "creating a buffer: %s", gpu_core_last_error_message());
  return b;
}

static void make_garbage(void) {
  gpu_core_buffer *b = floats();   /* may run a GC, which empties the list */
  garbage[garbage_count++] = b;
}

/* What the device gave for one of these: at least its size. */
static int64_t bytes_of_one(void) {
  const int64_t before = gpu_core_memory(GPU_CORE_MEMORY_BYTES);
  gpu_core_buffer *b = floats();
  const int64_t bytes = gpu_core_memory(GPU_CORE_MEMORY_BYTES) - before;
  gpu_core_buffer_release(b);
  return bytes;
}

static void start(void) {
  report(gpu_core_start() == 0, "the core does not start: %s", gpu_core_last_error_message());
}

/* Forget what was called up to here. */
static void listen(void) {
  calls[0] = '\0';
}

/* ---- Scenarios ---- */

static void created_and_released(void) {
  start();
  gpu_core_buffer *b = floats();
  called("creating a buffer", "+4096 ");
  gpu_core_buffer_release(b);
  called("releasing it", "-4096 ");
  equal("buffers in the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_BUFFERS), 1);

  b = floats();
  equal("buffers taken from the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS), 1);
  called("creating one with memory from the pool", "+4096 ");
  gpu_core_buffer_release(b);
  called("releasing that", "-4096 ");
  gpu_core_set_pool_limit(0);
  called("giving the pool back to the device", "");
  gpu_core_shutdown();
  called("the shutdown", "");
}

/* What is reported is what was asked for, not what the device gives for it. */
static void sizes(void) {
  start();
  gpu_core_buffer *b = buffer(5, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_UINT8);
  called("5 bytes, which take 8", "+5 ");
  gpu_core_buffer_release(b);
  called("releasing them", "-5 ");
  b = buffer(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32);
  report(b != NULL, "an empty buffer: %s", gpu_core_last_error_message());
  gpu_core_buffer_release(b);
  called("an empty buffer, which takes 4", "");
  b = buffer(64, GPU_CORE_BUFFER_UNIFORM, GPU_CORE_DTYPE_FLOAT32);
  gpu_core_buffer_release(b);
  called("a uniform buffer", "+64 -64 ");
  gpu_core_shutdown();
}

/* A buffer that the batch still uses keeps its memory when it is released,
 * but nothing owns it any more. */
static void released_with_a_batch_recorded(void) {
  start();
  gpu_core_pipeline *p = gpu_core_pipeline_create(inc_spv, sizeof(inc_spv), 1, 4, 0, "inc");
  report(p != NULL, "creating a pipeline: %s", gpu_core_last_error_message());
  gpu_core_buffer *b = floats();
  listen();
  const uint32_t n = COUNT;
  gpu_core_dispatch_desc d = {
    .pipeline = p, .buffers = &b, .buffer_count = 1,
    .push_constants = &n, .push_constant_size = sizeof(n), .groups = { COUNT / 256 }
  };
  equal("recording a dispatch", gpu_core_dispatch(&d), 0);
  gpu_core_buffer_release(b);
  called("releasing a buffer that the batch uses", "-4096 ");
  equal("buffers that hold memory", gpu_core_memory(GPU_CORE_MEMORY_BUFFERS), 1);
  equal("running the batch", gpu_core_sync(), 0);
  called("the batch, which gives the memory up", "");
  equal("buffers that hold memory then", gpu_core_memory(GPU_CORE_MEMORY_BUFFERS), 0);

  /* And one whose batch never runs. */
  b = floats();
  equal("recording another", gpu_core_dispatch(&d), 0);
  gpu_core_buffer_release(b);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
  called("with a shutdown before the batch", "+4096 -4096 ");
}

static void refused(void) {
  start();
  gpu_core_test_limit_storage_buffers(1024);
  gpu_core_buffer *b[5] = {
    buffer(SIZE, 0, GPU_CORE_DTYPE_FLOAT32),                        /* no usage */
    buffer(SIZE, GPU_CORE_BUFFER_STORAGE, 99),                      /* no dtype */
    buffer(3, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32),     /* no whole number of floats */
    buffer(SIZE, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32),  /* past the largest storage buffer */
    gpu_core_buffer_create(0, GPU_CORE_BUFFER_UNIFORM, GPU_CORE_DTYPE_UINT8, 3,
                           4294967295u, 641, 6700417, 0),           /* 2^64 - 1 bytes */
  };
  for (int i = 0; i < 5; i++) {
    report(b[i] == NULL, "description %d is not refused", i);
    gpu_core_buffer_release(b[i]);
  }
  called("five descriptions that are refused", "");
  gpu_core_shutdown();
}

/* No memory, and the GC has nothing to free. */
static void no_memory(void) {
  start();
  gpu_core_buffer *a = floats();
  gpu_core_set_memory_limit(gpu_core_memory(GPU_CORE_MEMORY_BYTES));
  listen();
  gpu_core_buffer *b = buffer(SIZE, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32);
  report(b == NULL, "a buffer past the limit is created");
  called("without a collector", "+4096 -4096 +4096 -4096 ");

  gpu_core_set_collect(collect);
  b = buffer(SIZE, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32);
  report(b == NULL, "a buffer past the limit is created after a GC");
  called("with one, which runs between the two tries",
         stress ? "gc +4096 -4096 gc +4096 -4096 " : "+4096 -4096 gc +4096 -4096 ");
  /* Taking the report back leaves the failure as it was recorded. */
  report(gpu_core_last_error_kind() == GPU_CORE_OUT_OF_MEMORY &&
         strstr(gpu_core_last_error_message(), "GPU.memory_limit is") != NULL,
         "the error is kind %ld, \"%s\"", gpu_core_last_error_kind(), gpu_core_last_error_message());
  gpu_core_set_collect(NULL);
  gpu_core_buffer_release(a);
  called("the buffer that is there", "-4096 ");
  gpu_core_shutdown();
}

/* No memory, until the GC between the two tries frees a buffer. */
static void memory_after_a_gc(void) {
  start();
  make_garbage();
  gpu_core_set_memory_limit(gpu_core_memory(GPU_CORE_MEMORY_BYTES));
  gpu_core_set_collect(collect);
  listen();
  gpu_core_buffer *b = floats();
  /* The stress switch frees it before the first try, which then succeeds. */
  called("creating a buffer", stress ? "gc -4096 +4096 " : "+4096 -4096 gc -4096 +4096 ");
  equal("GCs after a failure", gpu_core_memory(GPU_CORE_MEMORY_GC_RETRIES), stress ? 0 : 1);
  gpu_core_set_collect(NULL);
  gpu_core_buffer_release(b);
  called("releasing it", "-4096 ");
  gpu_core_shutdown();
}

/* mruby's GC may run inside the report. What it frees is released there, and
 * the creation that is under way can have its memory. */
static void a_gc_inside_the_report(void) {
  start();
  make_garbage();
  make_garbage();
  gpu_core_set_memory_limit(gpu_core_memory(GPU_CORE_MEMORY_BYTES));   /* full */
  adjust_collects = 1;
  listen();
  gpu_core_buffer *b = floats();
  called("creating a buffer", "+4096 -4096 -4096 ");
  equal("garbage", garbage_count, 0);
  equal("buffers taken from the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS), 1);
  equal("buffers in use", gpu_core_memory(GPU_CORE_MEMORY_BUFFERS), 1);
  equal("the count", counted, SIZE);
  float *v = gpu_core_buffer_map(b);
  report(v != NULL, "mapping it: %s", gpu_core_last_error_message());
  if (v) {
    for (int i = 0; i < COUNT; i++) v[i] = 1.0f;
    gpu_core_buffer_unmap(b);
  }
  adjust_collects = 0;
  gpu_core_buffer_release(b);
  gpu_core_shutdown();
}

/* The core's early GC comes after the report, and sees what a GC inside the
 * report has left. */
static void the_early_gc_behind_it(void) {
  start();
  gpu_core_set_gc_threshold(4 * bytes_of_one());
  gpu_core_set_collect(collect);
  for (int collects = 0; collects <= 1; collects++) {
    for (int i = 0; i < 4; i++) make_garbage();   /* a threshold's worth */
    listen();
    adjust_collects = collects;
    gpu_core_buffer *b = floats();                /* one more is past it */
    adjust_collects = 0;
    if (stress) {   /* the switch has freed all but the last before, and now that one */
      called("creating a buffer past the threshold", "gc -4096 +4096 ");
    } else if (collects) {
      called("creating a buffer past the threshold, when the hook frees the garbage",
             "+4096 -4096 -4096 -4096 -4096 ");
    } else {
      called("creating a buffer past the threshold, when the hook frees nothing",
             "+4096 gc -4096 -4096 -4096 -4096 ");
    }
    gpu_core_buffer_release(b);
  }
  equal("GCs of the core", gpu_core_memory(GPU_CORE_MEMORY_GC_RUNS), stress ? 0 : 1);
  gpu_core_set_collect(NULL);
  gpu_core_shutdown();
}

/* With the stress switch the core collects before the report. What a GC inside
 * the report frees goes to the pool, and what the switch frees must not. */
static void the_stress_switch_before_it(void) {
  start();
  make_garbage();
  gpu_core_set_collect(collect);
  adjust_collects = 1;
  listen();
  gpu_core_buffer *b = floats();
  called("creating a buffer", stress ? "gc -4096 +4096 " : "+4096 -4096 ");
  equal("buffers taken from the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS), stress ? 0 : 1);
  adjust_collects = 0;
  gpu_core_set_collect(NULL);
  gpu_core_buffer_release(b);
  listen();
  gpu_core_shutdown();
}

/* The device may go before the buffer. Its owner still has it, so it counts
 * until it is released, while the core is down or on another device. */
static void released_after_a_shutdown(void) {
  gpu_core_buffer *b[3];
  for (int i = 0; i < 3; i++) {
    start();
    b[i] = floats();
    gpu_core_shutdown();
  }
  called("three buffers, and the shutdowns", "+4096 +4096 +4096 ");
  gpu_core_buffer_release(b[1]);
  called("releasing one while the core is down", "-4096 ");
  start();
  gpu_core_buffer_release(b[0]);
  gpu_core_buffer_release(b[2]);
  called("releasing two on the fourth device", "-4096 -4096 ");
  gpu_core_shutdown();
}

/* A binding may register the hook and take it away between the two. What was
 * not reported is not taken back, and there is no one to tell without a hook. */
static void with_and_without_the_hook(void) {
  start();
  gpu_core_buffer *reported = floats();
  called("creating a buffer with the hook", "+4096 ");
  gpu_core_set_memory_adjust(NULL);
  gpu_core_buffer *unreported = floats();
  called("creating one without it", "");
  gpu_core_set_memory_adjust(adjust);
  gpu_core_buffer_release(unreported);
  called("releasing the one that was not reported", "");
  gpu_core_buffer_release(reported);
  called("releasing the one that was", "-4096 ");

  reported = floats();
  called("creating another", "+4096 ");
  gpu_core_set_memory_adjust(NULL);
  gpu_core_buffer_release(reported);
  called("releasing it when the hook is gone", "");
  counted = 0;   /* so nobody took that one back */
  gpu_core_set_memory_adjust(adjust);
  gpu_core_shutdown();
}

/* ---- Running them ---- */

static const struct {
  const char *name;
  void (*run)(void);
} scenarios[] = {
#define SCENARIO(name) { #name, name }
  SCENARIO(created_and_released),
  SCENARIO(sizes),
  SCENARIO(released_with_a_batch_recorded),
  SCENARIO(refused),
  SCENARIO(no_memory),
  SCENARIO(memory_after_a_gc),
  SCENARIO(a_gc_inside_the_report),
  SCENARIO(the_early_gc_behind_it),
  SCENARIO(the_stress_switch_before_it),
  SCENARIO(released_after_a_shutdown),
  SCENARIO(with_and_without_the_hook),
#undef SCENARIO
};
#define SCENARIOS (sizeof(scenarios) / sizeof(scenarios[0]))

static void run(size_t i) {
  const int before = failed;
  scenario = scenarios[i].name;
  listen();
  counted = least = 0;
  scenarios[i].run();
  /* Every scenario releases what it creates. */
  equal("the count at the end", counted, 0);
  equal("the least it has been", least, 0);
  if (failed == before) printf("PASS %s\n", scenario);
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IONBF, 0);   /* a crash must not swallow what came before it */
  if (argc > 1 && strcmp(argv[1], "-l") == 0) {
    for (size_t i = 0; i < SCENARIOS; i++) printf("%s\n", scenarios[i].name);
    return 0;
  }
  if (gpu_core_start() != 0) {
    printf("no device: %s\n", gpu_core_last_error_message());
    return 2;
  }
  stress = gpu_core_memory(GPU_CORE_MEMORY_GC_STRESS) == 1;
  printf("device: %s (%s)%s\n", gpu_core_device_name(),
         gpu_core_device_type_name(gpu_core_device_type()),
         stress ? ", with GPU_CORE_GC_STRESS=1" : "");
  gpu_core_shutdown();

  gpu_core_set_memory_adjust(adjust);
  for (size_t i = 0; argc == 1 && i < SCENARIOS; i++) run(i);
  for (int a = 1; a < argc; a++) {
    size_t i = 0;
    while (i < SCENARIOS && strcmp(scenarios[i].name, argv[a]) != 0) i++;
    if (i == SCENARIOS) {
      printf("no scenario has the name %s\n", argv[a]);
      return 2;
    }
    run(i);
  }
  printf("%d tests, %d passed, %d failed\n", passed + failed, passed, failed);
  if (failed == 0) printf("ALL TESTS PASSED\n");
  return failed == 0 ? 0 : 1;
}
