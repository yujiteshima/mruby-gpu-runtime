/* restart_test.c -- buffers and pipelines that outlive their device.
 *
 * gpu_core_shutdown() destroys the device, and gpu_core_start() may start a
 * new one after it. A buffer or a pipeline made before the shutdown is still
 * its owner's then, and a GC releases it when it gets to it: while the core
 * is down, or after it has started again. Nothing of such a handle may reach
 * the new device: not its pool, not its counts, and no Vulkan call.
 *
 * This is plain C over gpu_core.h, with no mruby and no Spinel, and CI runs
 * it on lavapipe (CORE_TESTS in .github/workflows/ci.yml, which also says how
 * it is built). Each scenario starts with the core down and leaves it down.
 *
 *   restart_test                 runs every scenario
 *   restart_test -l              lists them
 *   restart_test <name> ...      runs these
 *
 * They all hold with GPU_CORE_GC_STRESS=1 too, and one needs it.
 */
#include "gpu_core.h"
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

static void check(const char *what, int ok) {
  report(ok, "%s", what);
}

static void equal(const char *what, int64_t actual, int64_t expected) {
  report(actual == expected, "%s: %lld, expected %lld", what, (long long)actual,
         (long long)expected);
}

/* The error record keeps a failure until the next one. So each check of it
 * leaves a failure there that no function of the core reports. */
static void forget_error(void) {
  gpu_core_fail(GPU_CORE_RUNTIME, "nothing has failed since");
}

/* The last call failed (`did_fail`, from its result), with GPU_CORE_ERROR and
 * this message. */
static void refused(const char *what, int did_fail, const char *message) {
  report(did_fail, "%s: it did not fail", what);
  report(gpu_core_last_error_kind() == GPU_CORE_ERROR &&
         strcmp(gpu_core_last_error_message(), message) == 0,
         "%s: the error is kind %ld, \"%s\", expected kind %d, \"%s\"", what,
         gpu_core_last_error_kind(), gpu_core_last_error_message(), GPU_CORE_ERROR, message);
  forget_error();
}

static void not_refused(const char *what) {
  report(gpu_core_last_error_kind() == GPU_CORE_RUNTIME, "%s: failed with kind %ld, \"%s\"", what,
         gpu_core_last_error_kind(), gpu_core_last_error_message());
  forget_error();
}

/* ---- The core, in the few words that the scenarios need ---- */

#define COUNT 1024                          /* floats in a buffer */
#define SIZE  (COUNT * sizeof(float))

static void start(void) {
  report(gpu_core_start() == 0, "the core does not start: %s", gpu_core_last_error_message());
  forget_error();
}

static gpu_core_buffer *buffer(void) {
  gpu_core_buffer *b = gpu_core_buffer_create(SIZE, GPU_CORE_BUFFER_STORAGE,
                                              GPU_CORE_DTYPE_FLOAT32, 0, 0, 0, 0, 0);
  report(b != NULL, "creating a buffer: %s", gpu_core_last_error_message());
  return b;
}

static gpu_core_pipeline *pipeline(void) {
  gpu_core_pipeline *p = gpu_core_pipeline_create(inc_spv, sizeof(inc_spv), 1, 4, 0, "inc");
  report(p != NULL, "creating a pipeline: %s", gpu_core_last_error_message());
  return p;
}

/* Record b[i] += 1. */
static long inc(gpu_core_pipeline *p, gpu_core_buffer *b) {
  const uint32_t n = COUNT;
  gpu_core_dispatch_desc d = {
    .pipeline = p, .buffers = &b, .buffer_count = 1,
    .push_constants = &n, .push_constant_size = sizeof(n), .groups = { COUNT / 256 }
  };
  return gpu_core_dispatch(&d);
}

static void fill(gpu_core_buffer *b, float value) {
  float *v = gpu_core_buffer_map(b);
  report(v != NULL, "mapping a buffer to write it: %s", gpu_core_last_error_message());
  if (!v) return;
  for (int i = 0; i < COUNT; i++) v[i] = value;
  gpu_core_buffer_unmap(b);
}

static void holds(const char *what, gpu_core_buffer *b, float value) {
  const float *v = gpu_core_buffer_map(b);
  report(v != NULL, "%s: mapping it to read it: %s", what, gpu_core_last_error_message());
  if (!v) return;
  int wrong = 0;
  while (wrong < COUNT && v[wrong] == value) wrong++;
  report(wrong == COUNT, "%s: element %d is %g, expected %g", what, wrong,
         wrong < COUNT ? (double)v[wrong] : 0.0, (double)value);
  gpu_core_buffer_unmap(b);
}

/* A buffer and a pipeline of the device that runs work: the host writes, a
 * dispatch adds 1, and the host reads. */
static void works(const char *what, gpu_core_pipeline *p, gpu_core_buffer *b) {
  fill(b, 41.0f);
  report(inc(p, b) == 0, "%s: the dispatch fails: %s", what, gpu_core_last_error_message());
  holds(what, b, 42.0f);
}

/* What the core counts: the buffers in use, those that wait in the pool, and
 * the pipelines. A count that went below 0 shows as a very large one. */
static void counts(const char *when, int64_t buffers, int64_t pooled, long pipelines) {
  char what[128];
  snprintf(what, sizeof(what), "%s, the buffers in use", when);
  equal(what, gpu_core_memory(GPU_CORE_MEMORY_BUFFERS), buffers);
  snprintf(what, sizeof(what), "%s, the buffers in the pool", when);
  equal(what, gpu_core_memory(GPU_CORE_MEMORY_POOL_BUFFERS), pooled);
  snprintf(what, sizeof(what), "%s, the pipelines", when);
  equal(what, gpu_core_pipeline_count(), pipelines);
  if (buffers == 0) {
    snprintf(what, sizeof(what), "%s, the bytes in use", when);
    equal(what, gpu_core_memory(GPU_CORE_MEMORY_BYTES), 0);
  }
  if (pooled == 0) {
    snprintf(what, sizeof(what), "%s, the bytes in the pool", when);
    equal(what, gpu_core_memory(GPU_CORE_MEMORY_POOL_BYTES), 0);
  }
}

/* ---- Buffers ---- */

static void buffer_released_while_down(void) {
  start();
  gpu_core_buffer *b = buffer();
  counts("with one buffer", 1, 0, 0);
  gpu_core_shutdown();
  counts("after the shutdown", 0, 0, 0);   /* its memory went with the device */
  gpu_core_buffer_release(b);
  counts("after the release", 0, 0, 0);
  gpu_core_shutdown();                     /* does nothing: the core is down */
  start();
  counts("after the restart", 0, 0, 0);
  gpu_core_shutdown();
}

static void buffer_released_after_restart(void) {
  start();
  gpu_core_buffer *old = buffer();
  const int64_t bytes = gpu_core_memory(GPU_CORE_MEMORY_BYTES);
  gpu_core_shutdown();

  start();
  gpu_core_buffer_release(old);
  not_refused("releasing the old buffer");
  counts("after the release", 0, 0, 0);

  /* The next buffer of this size and usage would take the old one from the
   * pool, had it got there. */
  gpu_core_pipeline *p = pipeline();
  gpu_core_buffer *b = buffer();
  equal("buffers taken from the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS), 0);
  equal("buffers that the device created", gpu_core_memory(GPU_CORE_MEMORY_POOL_MISSES), 1);
  equal("bytes in use", gpu_core_memory(GPU_CORE_MEMORY_BYTES), bytes);
  works("a new buffer of the same size", p, b);

  /* The pool still takes the buffers of its own device. */
  gpu_core_buffer_release(b);
  counts("after the new buffer's release", 0, 1, 1);
  b = buffer();
  equal("buffers taken from the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS), 1);
  works("a buffer from the pool", p, b);

  gpu_core_buffer_release(b);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* Each device counts its batches from 1. So the batch that the old buffer was
 * last bound in can have the number of the batch being recorded now, which
 * does not use it. */
static void buffer_released_while_a_batch_records(void) {
  start();
  gpu_core_pipeline *p = pipeline();
  gpu_core_buffer *old = buffer();
  works("the first device", p, old);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();

  start();
  p = pipeline();
  gpu_core_buffer *b = buffer();
  fill(b, 41.0f);
  equal("recording a dispatch", inc(p, b), 0);
  equal("dispatches recorded", gpu_core_pending(), 1);
  gpu_core_buffer_release(old);
  counts("after the release", 1, 0, 1);
  equal("dispatches still recorded", gpu_core_pending(), 1);
  holds("the buffer of the batch", b, 42.0f);
  counts("after the batch", 1, 0, 1);

  gpu_core_buffer_release(b);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* A collection that the creation of a buffer starts frees the old one, as the
 * GC of mruby or of Spinel does: right before the core looks in the pool for
 * a buffer of the same size. */
static gpu_core_buffer *garbage = NULL;

static int collect_garbage(void) {
  gpu_core_buffer_release(garbage);
  garbage = NULL;
  return 1;
}

static void buffer_released_by_a_collection(void) {
  start();
  garbage = buffer();
  gpu_core_shutdown();

  /* With this threshold the core collects before the fifth buffer, and with
   * the stress switch before the first. The pool's limit would follow the
   * threshold, and leave no room for a buffer. */
  start();
  gpu_core_set_gc_threshold(1);
  gpu_core_set_pool_limit(1 << 20);
  gpu_core_pipeline *p = pipeline();
  gpu_core_buffer *b[8];
  int n = 0;
  gpu_core_set_collect(collect_garbage);
  while (garbage && n < 8) b[n++] = buffer();
  gpu_core_set_collect(NULL);
  check("a collection ran", garbage == NULL);
  counts("after the collection", n, 0, 1);
  equal("buffers taken from the pool", gpu_core_memory(GPU_CORE_MEMORY_POOL_HITS), 0);
  works("the buffer created then", p, b[n - 1]);

  while (n > 0) gpu_core_buffer_release(b[--n]);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* A buffer that is mapped when the device goes. */
static void buffer_mapped_at_shutdown(void) {
  start();
  gpu_core_buffer *a = buffer(), *b = buffer(), *c = buffer();
  check("three buffers are mapped", gpu_core_buffer_map(a) && gpu_core_buffer_map(b) &&
                                    gpu_core_buffer_map(c));
  gpu_core_shutdown();
  counts("after the shutdown", 0, 0, 0);

  gpu_core_buffer_unmap(a);   /* the mapping went with the device */
  not_refused("unmapping a buffer while the core is down");
  gpu_core_buffer_release(a);

  start();
  gpu_core_buffer_unmap(b);
  refused("unmapping a buffer after the restart", 1,
          "unmapping a buffer: the buffer is gone: it was created before the last "
          "gpu_core_shutdown()");
  gpu_core_buffer_release(b);
  gpu_core_buffer_release(c);   /* still mapped, as far as its owner knows */
  counts("after the releases", 0, 0, 0);
  gpu_core_shutdown();
}

/* The device goes while a batch is recorded: one of its buffers has been
 * released and waits for the batch, the other is still its owner's. */
static void buffers_of_a_batch_at_shutdown(void) {
  start();
  gpu_core_pipeline *p = pipeline();
  gpu_core_buffer *released = buffer(), *kept = buffer();
  equal("recording a dispatch", inc(p, released), 0);
  equal("recording another", inc(p, kept), 0);
  gpu_core_buffer_release(released);
  gpu_core_pipeline_release(p);
  counts("while they wait for the batch", 2, 0, 0);
  gpu_core_shutdown();
  counts("after the shutdown", 0, 0, 0);

  start();
  gpu_core_buffer_release(kept);
  counts("after the release", 0, 0, 0);
  gpu_core_shutdown();
}

/* What a buffer of an earlier device may still be used for. */
static void old_buffer_is_refused(void) {
  const uint32_t both = GPU_CORE_BUFFER_STORAGE | GPU_CORE_BUFFER_UNIFORM;
  start();
  gpu_core_buffer *old = gpu_core_buffer_create(0, both, GPU_CORE_DTYPE_UINT8, 3, 4, 5, 6, 0);
  check("a buffer for both uses", old != NULL);
  gpu_core_buffer_set_tag(old, 7);
  gpu_core_shutdown();

  /* While the core is down: as before. */
  forget_error();
  void *mapped = gpu_core_buffer_map(old);
  refused("mapping it while the core is down", mapped == NULL,
          "mapping a buffer: the device is gone");
  equal("syncing it while the core is down", gpu_core_buffer_sync(old), 0);

  start();
  mapped = gpu_core_buffer_map(old);
  refused("mapping it", mapped == NULL,
          "mapping a buffer: the buffer is gone: it was created before the last "
          "gpu_core_shutdown()");
  gpu_core_buffer_unmap(old);
  refused("unmapping it", 1,
          "unmapping a buffer: the buffer is gone: it was created before the last "
          "gpu_core_shutdown()");
  long r = gpu_core_buffer_sync(old);
  refused("syncing it", r == -1,
          "syncing a buffer: the buffer is gone: it was created before the last "
          "gpu_core_shutdown()");

  /* Bound to a dispatch, as a storage buffer and as a uniform buffer. */
  gpu_core_pipeline *p = gpu_core_pipeline_create(inc_spv, sizeof(inc_spv), 2, 4, 1, "three");
  check("a pipeline with a uniform buffer", p != NULL);
  gpu_core_buffer *b = gpu_core_buffer_create(SIZE, both, GPU_CORE_DTYPE_FLOAT32, 0, 0, 0, 0, 0);
  check("a new buffer for both uses", b != NULL);
  const uint32_t n = COUNT;
  gpu_core_buffer *storage[2] = { b, old }, *uniform = b;
  gpu_core_dispatch_desc d = {
    .pipeline = p, .buffers = storage, .buffer_count = 2,
    .push_constants = &n, .push_constant_size = sizeof(n), .groups = { COUNT / 256 },
    .uniform_buffers = &uniform, .uniform_buffer_count = 1
  };
  r = gpu_core_dispatch(&d);
  refused("binding it as a storage buffer", r == -1,
          "gpu_rt_dispatch(three): the buffer at binding 1 is gone: it was created before the "
          "last gpu_core_shutdown()");
  storage[1] = b;
  uniform = old;
  r = gpu_core_dispatch(&d);
  refused("binding it as a uniform buffer", r == -1,
          "gpu_rt_dispatch(three): the buffer at binding 2 is gone: it was created before the "
          "last gpu_core_shutdown()");
  equal("dispatches recorded", gpu_core_pending(), 0);

  /* What it was created with needs no device. */
  equal("its size", (int64_t)gpu_core_buffer_size(old), 120);
  equal("its dtype", gpu_core_buffer_dtype(old), GPU_CORE_DTYPE_UINT8);
  equal("its dimensions", gpu_core_buffer_ndim(old), 3);
  equal("its middle extent", gpu_core_buffer_dim(old, 1), 5);
  equal("its elements", (int64_t)gpu_core_buffer_count(old), 120);
  equal("its usage", gpu_core_buffer_usage(old), both);
  equal("its tag", gpu_core_buffer_tag(old), 7);
  gpu_core_buffer_set_tag(old, 8);
  equal("its new tag", gpu_core_buffer_tag(old), 8);
  not_refused("asking for these");

  /* None of this got in the way of the new device. */
  uniform = b;
  fill(b, 41.0f);
  equal("the dispatch with the new buffer alone", gpu_core_dispatch(&d), 0);
  holds("the new buffer", b, 42.0f);
  gpu_core_buffer_release(old);
  counts("after the old buffer's release", 1, 0, 1);

  gpu_core_buffer_release(b);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* ---- Pipelines ---- */

static void pipeline_released_while_down(void) {
  start();
  gpu_core_pipeline *p = pipeline();
  counts("with one pipeline", 0, 0, 1);
  gpu_core_shutdown();
  counts("after the shutdown", 0, 0, 0);
  gpu_core_pipeline_release(p);
  counts("after the release", 0, 0, 0);

  start();
  p = pipeline();
  gpu_core_buffer *b = buffer();
  counts("after the restart, with a new one", 1, 0, 1);
  works("the new pipeline", p, b);
  gpu_core_buffer_release(b);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* The old pipeline is released while the new device has one of the same code
 * and layout, which the cache must not mix up with it. */
static void pipeline_released_after_restart(void) {
  start();
  gpu_core_pipeline *old = pipeline();
  gpu_core_buffer *b = buffer();
  works("the first device", old, b);
  gpu_core_buffer_release(b);
  gpu_core_shutdown();

  start();
  counts("after the restart", 0, 0, 0);
  gpu_core_pipeline *p = pipeline();
  b = buffer();
  counts("with a new pipeline of the same code", 1, 0, 1);
  fill(b, 41.0f);
  equal("recording a dispatch", inc(p, b), 0);
  gpu_core_pipeline_release(old);
  not_refused("releasing the old pipeline");
  counts("after the old one's release", 1, 0, 1);
  equal("dispatches still recorded", gpu_core_pending(), 1);
  holds("the new pipeline's batch", b, 42.0f);
  works("the new pipeline afterwards", p, b);

  gpu_core_pipeline_release(p);
  counts("after the new one's release", 1, 0, 0);
  gpu_core_buffer_release(b);
  gpu_core_shutdown();
}

/* Handles that share one pipeline, released one by one across the restart. */
static void shared_pipeline_released_one_by_one(void) {
  start();
  gpu_core_pipeline *a = pipeline(), *b = pipeline(), *c = pipeline();
  counts("three handles of one pipeline", 0, 0, 1);
  gpu_core_pipeline_release(a);
  gpu_core_shutdown();
  gpu_core_pipeline_release(b);
  start();
  gpu_core_pipeline *p = pipeline();
  gpu_core_pipeline_release(c);
  counts("after the last old handle's release", 0, 0, 1);
  gpu_core_buffer *buf = buffer();
  works("the new pipeline", p, buf);
  gpu_core_buffer_release(buf);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

static void old_pipeline_is_refused(void) {
  start();
  gpu_core_pipeline *old = pipeline();
  gpu_core_buffer *b = buffer();
  gpu_core_shutdown();
  long r = inc(old, b);
  refused("dispatching it while the core is down", r == -1,
          "gpu_rt_dispatch(inc): the pipeline was released, or the device is gone");
  gpu_core_buffer_release(b);

  start();
  b = buffer();
  fill(b, 41.0f);
  r = inc(old, b);
  refused("dispatching it", r == -1,
          "gpu_rt_dispatch(inc): the pipeline is gone: it was created before the last "
          "gpu_core_shutdown()");
  equal("dispatches recorded", gpu_core_pending(), 0);
  holds("the buffer it was given", b, 41.0f);

  gpu_core_pipeline *p = pipeline();
  works("a new pipeline of the same code", p, b);
  gpu_core_pipeline_release(old);
  counts("after the old one's release", 1, 0, 1);

  gpu_core_pipeline_release(p);
  gpu_core_buffer_release(b);
  gpu_core_shutdown();
}

/* ---- More than one restart ---- */

/* Buffers and pipelines of three devices, all released on a fourth, with one
 * of its own in between. */
static void released_several_devices_later(void) {
  gpu_core_buffer *bufs[3];
  gpu_core_pipeline *pipes[3];
  for (int i = 0; i < 3; i++) {
    start();
    pipes[i] = pipeline();
    bufs[i] = buffer();
    counts("on each device", 1, 0, 1);
    works("on each device", pipes[i], bufs[i]);
    gpu_core_shutdown();
  }
  start();
  gpu_core_pipeline *p = pipeline();
  gpu_core_buffer *b = buffer();
  for (int i = 0; i < 3; i++) {
    void *mapped = gpu_core_buffer_map(bufs[i]);
    refused("mapping an old buffer", mapped == NULL,
            "mapping a buffer: the buffer is gone: it was created before the last "
            "gpu_core_shutdown()");
  }
  const int order[3] = { 1, 2, 0 };
  for (int i = 0; i < 3; i++) {
    gpu_core_buffer_release(bufs[order[i]]);
    gpu_core_pipeline_release(pipes[order[i]]);
    counts("after each release", 1, 0, 1);
  }
  works("the fourth device", p, b);
  gpu_core_buffer_release(b);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* ---- The stress switch ---- */

/* With GPU_CORE_GC_STRESS=1 the core keeps the record of a freed buffer,
 * filled with a pattern, until it shuts down. So a handle used after its
 * release is refused too, and the message says why. (Without the switch the
 * record is freed, and nothing can tell.) */
static void freed_buffer_is_refused(void) {
  start();
  gpu_core_buffer *old = buffer();
  gpu_core_shutdown();
  start();
  gpu_core_pipeline *p = pipeline();
  gpu_core_buffer *handles[2] = { old, buffer() };   /* of an earlier device, and of this one */
  for (int i = 0; i < 2; i++) {
    gpu_core_buffer_release(handles[i]);
    void *mapped = gpu_core_buffer_map(handles[i]);
    refused("mapping a freed buffer", mapped == NULL,
            "mapping a buffer: the buffer is gone: it has already been freed");
    long r = gpu_core_buffer_sync(handles[i]);
    refused("syncing a freed buffer", r == -1,
            "syncing a buffer: the buffer is gone: it has already been freed");
    r = inc(p, handles[i]);
    refused("binding a freed buffer", r == -1,
            "gpu_rt_dispatch(inc): the buffer at binding 0 is gone: it has already been freed");
  }
  counts("after the releases", 0, 1, 1);
  gpu_core_pipeline_release(p);
  gpu_core_shutdown();
}

/* ---- Running them ---- */

static const struct {
  const char *name;
  void (*run)(void);
  int needs_stress;   /* holds with GPU_CORE_GC_STRESS=1 only */
} scenarios[] = {
#define SCENARIO(name) { #name, name, 0 }
  SCENARIO(buffer_released_while_down),
  SCENARIO(buffer_released_after_restart),
  SCENARIO(buffer_released_while_a_batch_records),
  SCENARIO(buffer_released_by_a_collection),
  SCENARIO(buffer_mapped_at_shutdown),
  SCENARIO(buffers_of_a_batch_at_shutdown),
  SCENARIO(old_buffer_is_refused),
  SCENARIO(pipeline_released_while_down),
  SCENARIO(pipeline_released_after_restart),
  SCENARIO(shared_pipeline_released_one_by_one),
  SCENARIO(old_pipeline_is_refused),
  SCENARIO(released_several_devices_later),
#undef SCENARIO
  { "freed_buffer_is_refused", freed_buffer_is_refused, 1 },
};
#define SCENARIOS (sizeof(scenarios) / sizeof(scenarios[0]))

static int stress;    /* the core has GPU_CORE_GC_STRESS on */

static void run(size_t i) {
  const int before = failed;
  scenario = scenarios[i].name;
  if (scenarios[i].needs_stress && !stress) {
    printf("not run: %s, which needs GPU_CORE_GC_STRESS=1\n", scenario);
    return;
  }
  forget_error();
  scenarios[i].run();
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
