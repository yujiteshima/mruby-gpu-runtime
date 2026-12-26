/* gpu_internal.h -- what the binding for mruby shares: the C files in src/.
 *
 * The core in src/core/ (gpu_core.h) holds the device, the buffers, the
 * pipelines and the batch, and returns its errors as values. This binding
 * makes the GPU module and the gpu_rt_ API of include/gpu_runtime.h from
 * it, and raises what the core reports.
 *
 * Not installed, and not for other gems. They include gpu_runtime.h, which
 * shows none of this: no Vulkan type, and every handle opaque.
 */
#ifndef GPU_INTERNAL_H
#define GPU_INTERNAL_H

#include "gpu_runtime.h"
#include "gpu_core.h"
#include "gpu_profile_core.h"
/* The context (g_ctx) for gpu_rt_context_get. */
#include "gpu_core_internal.h"
#include <mruby/data.h>

/* The data type of every Ruby object that owns a buffer (GPU::NArray and
 * its subclasses). Its free function is the buffer's GC finalizer, and
 * calls gpu_core_buffer_release. */
extern const struct mrb_data_type gpu_buffer_type;

/* The context handle is the singleton. */
struct gpu_rt_context { GpuCtx *ctx; };

/* gpu_mrb_raise_last (gpu_api.c) and gpu_mrb_collect_for (gpu_runtime.c)
 * are in gpu_runtime.h, "A gem with a core": the bindings of other gems call
 * them too. The core's collect hook runs a full GC of the state that
 * gpu_mrb_collect_for named last, and its memory-adjust hook reports a new
 * buffer to that state. The gem's init names its state,
 * gpu_rt_buffer_create names the state that asks for a buffer, and the
 * gem's final forgets the state that closes. */

/* gpu_core_buffer_release for a buffer that `mrb` owns: an mruby whose GC
 * counts the buffers (gpu_runtime.c, "The memory-adjust hook") takes it off
 * the count of that state. Runs no GC and does not raise. */
void gpu_mrb_buffer_release(mrb_state *mrb, gpu_core_buffer *buf);

/* For test/capi only: 1 when this gem was built for an mruby whose GC counts
 * the buffers (GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE, mrbgem.rake), else 0. */
int  gpu_mrb_test_adjusts_memory(void);

/* Raise GPU::Error or one of its subclasses with a fixed message. */
#define GPU_RAISE(mrb, kind, msg) mrb_raise((mrb), gpu_rt_error_class((mrb), (kind)), (msg))

/* GPU.profile, GPU.profiling? and the class GPU::Profile. Registers the
 * profiler's hooks with the core (gpu_core_set_profiler). */
void gpu_profile_define(mrb_state *mrb, struct RClass *gpu);

/* For test/capi only: supply the timestamps, period (ns per tick) and
 * valid-bit count that the profiler reads for each batch, or clear them when
 * `ts` is NULL or `count` is 0. Returns 0 if `count` exceeds the pool size. */
int  gpu_profile_test_set_timestamps(const uint64_t *ts, uint32_t count,
                                     float period, uint32_t valid_bits);

#endif
