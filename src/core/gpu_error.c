/* gpu_error.c -- the last-error record of the core, and what a VkResult
 * means.
 *
 * The core reports a failure as a value (NULL or -1) and keeps the reason
 * here, for the binding to raise (gpu_core.h, "Errors"). One record for the
 * process: the core runs on one thread, and a binding reads the record right
 * after the call that failed.
 */
#include "gpu_core_internal.h"
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static struct {
  long kind;
  long vk_result;
  long sys_errno;
  const char *operation;   /* static, or NULL */
  const char *reason;      /* static, or NULL */
  char message[GPU_CORE_MESSAGE_SIZE];
} g_err;

long gpu_core_api_version(void) { return GPU_CORE_API_VERSION; }

long        gpu_core_last_error_kind(void)      { return g_err.kind; }
const char *gpu_core_last_error_message(void)   { return g_err.message; }
long        gpu_core_last_error_vk_result(void) { return g_err.vk_result; }
long        gpu_core_last_error_errno(void)     { return g_err.sys_errno; }
const char *gpu_core_last_error_operation(void) { return g_err.operation; }
const char *gpu_core_last_error_reason(void)    { return g_err.reason; }

static long record(long kind, long vk_result, const char *operation, const char *reason,
                   const char *format, va_list ap) {
  /* First, before anything here can change it. */
  g_err.sys_errno = errno;
  if (kind <= GPU_CORE_OK || kind >= GPU_CORE_KIND_COUNT) kind = GPU_CORE_ERROR;
  /* Formatted aside first: an argument may be the message of the failure
   * before, which a caller adds to. */
  char message[GPU_CORE_MESSAGE_SIZE];
  if (vsnprintf(message, sizeof(message), format, ap) < 0) message[0] = '\0';
  memcpy(g_err.message, message, sizeof(message));
  g_err.kind = kind;
  g_err.vk_result = vk_result;
  g_err.operation = operation;
  g_err.reason = reason;
  return -1;
}

long gpu_core_fail(long kind, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  long r = record(kind, 0, NULL, NULL, format, ap);
  va_end(ap);
  return r;
}

long gpu_record(long kind, long vk_result, const char *operation, const char *reason,
                const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  long r = record(kind, vk_result, operation, reason, format, ap);
  va_end(ap);
  return r;
}

/* ---- What a VkResult means ----
 *
 * The Vulkan SDK ships vk_enum_string_helper.h for this, but relying on it
 * would add an SDK dependency to a gem whose only link dependency is the
 * loader, so the handful of codes that can actually reach us live here. */
const char *gpu_result_name(VkResult r) {
  switch (r) {
    case VK_SUCCESS:                      return "success";
    case VK_NOT_READY:                    return "not ready";
    case VK_TIMEOUT:                      return "timeout";
    case VK_INCOMPLETE:                   return "incomplete";
    case VK_ERROR_OUT_OF_HOST_MEMORY:     return "out of host memory";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:   return "out of device memory";
    case VK_ERROR_INITIALIZATION_FAILED:  return "initialization failed";
    case VK_ERROR_DEVICE_LOST:            return "device lost";
    case VK_ERROR_MEMORY_MAP_FAILED:      return "memory map failed";
    case VK_ERROR_LAYER_NOT_PRESENT:      return "layer not present";
    case VK_ERROR_EXTENSION_NOT_PRESENT:  return "extension not present";
    case VK_ERROR_FEATURE_NOT_PRESENT:    return "feature not present";
    case VK_ERROR_INCOMPATIBLE_DRIVER:    return "incompatible driver";
    case VK_ERROR_TOO_MANY_OBJECTS:       return "too many objects";
    case VK_ERROR_FRAGMENTED_POOL:        return "descriptor pool fragmented";
    case VK_ERROR_UNKNOWN:                return "unknown error";
    default: break;
  }
  /* Results newer than Vulkan 1.0, by value: an older SDK header may not
   * name them, and a newer driver may still return them. */
  switch ((int)r) {
    case -11:         return "format not supported";      /* VK_ERROR_FORMAT_NOT_SUPPORTED */
    case -1000012000: return "invalid shader";            /* VK_ERROR_INVALID_SHADER_NV */
    case -1000069000: return "out of pool memory";        /* VK_ERROR_OUT_OF_POOL_MEMORY */
    case -1000161000: return "fragmentation";             /* VK_ERROR_FRAGMENTATION */
    default:          return "unrecognised VkResult";
  }
}

/* Which kind a VkResult stands for. Listed by value for the same reason as
 * above. Anything not listed is GPU_CORE_ERROR (GPU::Error itself), unless
 * the caller knows more (gpu_fail_vk before the start,
 * gpu_core_pipeline_create). */
long gpu_result_kind(VkResult r) {
  switch ((int)r) {
    case -1:          /* VK_ERROR_OUT_OF_HOST_MEMORY */
    case -2:          /* VK_ERROR_OUT_OF_DEVICE_MEMORY */
    case -5:          /* VK_ERROR_MEMORY_MAP_FAILED: no address space left to map into */
    case -10:         /* VK_ERROR_TOO_MANY_OBJECTS: e.g. more allocations than the device allows */
    case -12:         /* VK_ERROR_FRAGMENTED_POOL */
    case -1000069000: /* VK_ERROR_OUT_OF_POOL_MEMORY */
    case -1000161000: /* VK_ERROR_FRAGMENTATION */
      return GPU_CORE_OUT_OF_MEMORY;
    case -3:          /* VK_ERROR_INITIALIZATION_FAILED */
    case -4:          /* VK_ERROR_DEVICE_LOST */
    case -9:          /* VK_ERROR_INCOMPATIBLE_DRIVER: no driver for the Vulkan asked for */
      return GPU_CORE_DEVICE;
    case -6:          /* VK_ERROR_LAYER_NOT_PRESENT */
    case -7:          /* VK_ERROR_EXTENSION_NOT_PRESENT */
    case -8:          /* VK_ERROR_FEATURE_NOT_PRESENT */
    case -11:         /* VK_ERROR_FORMAT_NOT_SUPPORTED */
      return GPU_CORE_UNSUPPORTED;
    case -1000012000: /* VK_ERROR_INVALID_SHADER_NV */
      return GPU_CORE_COMPILE;
    default:
      return GPU_CORE_ERROR;
  }
}

long gpu_fail_vk(VkResult r, const char *call, const char *operation) {
  long kind = gpu_result_kind(r);
  /* Before the context is ready the callers are gpu_init and the listing of
   * devices (GPU.devices, GPU.device=), and whatever stops them leaves the
   * process without a device. */
  if (!g_ctx.initialized) {
    if (kind == GPU_CORE_ERROR) kind = GPU_CORE_DEVICE;
    if (!operation) operation = "starting the GPU";
  }
  if (operation) {
    return gpu_record(kind, (long)r, NULL, NULL, "%s: %s failed: %s (VkResult %d)",
                      operation, call, gpu_result_name(r), (int)r);
  }
  return gpu_record(kind, (long)r, NULL, NULL, "%s failed: %s (VkResult %d)",
                    call, gpu_result_name(r), (int)r);
}

long gpu_check(VkResult r, const char *call) {
  if (r == VK_SUCCESS) return 0;
  return gpu_fail_vk(r, call, NULL);
}
