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
/* The context and the batch, for the profiler (gpu_profile.c) until it has
 * an interface of its own. */
#include "gpu_core_internal.h"
#include <mruby/data.h>

/* The data type of every Ruby object that owns a buffer (GPU::NArray and
 * its subclasses). Its free function is the buffer's GC finalizer, and
 * calls gpu_core_buffer_release. */
extern const struct mrb_data_type gpu_buffer_type;

/* The context handle is the singleton. */
struct gpu_rt_context { GpuCtx *ctx; };

/* Raise what the core's last error stands for, with its message:
 *
 *   GPU_CORE_ERROR and unknown kinds   GPU::Error
 *   GPU_CORE_DEVICE ... SHAPE          GPU::DeviceError ... GPU::ShapeError
 *   GPU_CORE_ARGUMENT                  ArgumentError
 *   GPU_CORE_TYPE, RANGE, INDEX        TypeError, RangeError, IndexError
 *   GPU_CORE_RUNTIME                   RuntimeError
 *   GPU_CORE_IO                        SystemCallError (mrb_sys_fail), with its errno
 *   GPU_CORE_CAMERA                    GPU::Camera::Error, or GPU::Error without the gem
 *   GPU_CORE_NO_MEMORY                 NoMemoryError: mruby's own, as mrb_malloc raises it
 *
 * Call it right after the failing call: the record holds one failure. */
mrb_noreturn void gpu_mrb_raise_last(mrb_state *mrb);

/* The core's collect hook runs a full GC of this state (gpu_runtime.c).
 * The gem's init sets it, gpu_rt_buffer_create sets it again for the state
 * that asks for a buffer, and the gem's final forgets it when that state
 * closes. */
void gpu_mrb_collect_for(mrb_state *mrb);

/* Raise GPU::Error or one of its subclasses with a fixed message. */
#define GPU_RAISE(mrb, kind, msg) mrb_raise((mrb), gpu_rt_error_class((mrb), (kind)), (msg))

/* GPU.profile, GPU.profiling? and the class GPU::Profile. Registers the
 * profiler's hooks with the core (gpu_core_set_profiler). */
void gpu_profile_define(mrb_state *mrb, struct RClass *gpu);

#endif
