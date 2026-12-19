# What the programs in test/ share: `require "gpu_runtime_test"`.
#
# The runtime's binding has no buffer class: a gem's binding wraps the
# handles (docs/spinel.md, section 5), as mruby-gpu-narray does in mruby.
# TestBuffer does the same here, as small as it can be.
#
# GPURuntimeTest is what test/capi defines in C for mruby (core_test.c),
# with the same names and the same results, for the programs that both forms
# run (TWIN_TESTS in .github/workflows/ci.yml).
require "gpu_runtime"

module LibC
  ffi_func :memcpy, [:ptr, :ptr, :size_t], :ptr
  ffi_func :open, [:str, :int], :int
end

class TestBuffer
  # TestBuffer.new(bytes, dtype, *shape): no shape is one dimension, as long
  # as the bytes allow.
  def initialize(bytes, dtype, *shape)
    d = shape + [0, 0, 0, 0]
    handle = GPU::Native.gpu_core_buffer_create(bytes, GPU::Native::GPU_CORE_BUFFER_STORAGE, dtype,
                                                shape.size, d[0], d[1], d[2], d[3])
    GPU.raise_last if handle == nil
    @handle = handle
    ObjectSpace.define_finalizer(self, TestBuffer.releaser(handle))
  end

  # The finalizer is made in a class method, so that it holds the handle and
  # not the object.
  def self.releaser(handle)
    proc { GPU::Native.gpu_core_buffer_release(handle) }
  end

  def handle
    @handle
  end

  # Copy an IO::Buffer of the buffer's size into it.
  def write(bytes)
    mapped = GPU::Native.gpu_core_buffer_map(@handle)
    GPU.raise_last if mapped == nil
    LibC.memcpy(mapped, bytes, bytes.size)
    GPU::Native.gpu_core_buffer_unmap(@handle)
  end

  # The buffer's bytes, as an IO::Buffer.
  def read
    bytes = IO::Buffer.new(GPU::Native.gpu_core_buffer_size(@handle))
    mapped = GPU::Native.gpu_core_buffer_map(@handle)
    GPU.raise_last if mapped == nil
    LibC.memcpy(bytes, mapped, bytes.size)
    GPU::Native.gpu_core_buffer_unmap(@handle)
    bytes
  end
end

module GPURuntimeTest
  GPU_CORE_SHAPE = GPU::Native::GPU_CORE_SHAPE
  GPU_CORE_OUT_OF_MEMORY = GPU::Native::GPU_CORE_OUT_OF_MEMORY
  GPU_CORE_NO_MEMORY = GPU::Native::GPU_CORE_NO_MEMORY
  GPU_CORE_KIND_COUNT = GPU::Native::GPU_CORE_KIND_COUNT
  GPU_CORE_BUFFER_STORAGE = GPU::Native::GPU_CORE_BUFFER_STORAGE
  GPU_CORE_BUFFER_UNIFORM = GPU::Native::GPU_CORE_BUFFER_UNIFORM
  GPU_CORE_DTYPE_FLOAT32 = GPU::Native::GPU_CORE_DTYPE_FLOAT32
  GPU_CORE_DTYPE_UINT8 = GPU::Native::GPU_CORE_DTYPE_UINT8

  # Lowers the largest storage buffer to `bytes`, so that the core refuses
  # what a device with that maxStorageBufferRange would
  # (gpu_core_test_limit_storage_buffers). 0, a negative number, or one above
  # the device's limit is the device's limit again.
  def self.limit_storage_buffers(bytes)
    GPU::Native.gpu_core_test_limit_storage_buffers(bytes)
    nil
  end

  # Creates a buffer of `size` bytes, with one dimension, through the core;
  # releases it; and returns its size. A failure is raised with
  # GPU.raise_last, as the binding raises every failure of the core.
  def self.core_buffer_size(size, usage, dtype)
    handle = GPU::Native.gpu_core_buffer_create(size, usage, dtype, 0, 0, 0, 0, 0)
    GPU.raise_last if handle == nil
    bytes = GPU::Native.gpu_core_buffer_size(handle)
    GPU::Native.gpu_core_buffer_release(handle)
    bytes
  end

  # Records a failure with gpu_core_fail, as the core records its own, and
  # raises it with GPU.raise_last, as the binding raises every failure of the
  # core. `format` may hold %s and %% only; each %s takes the next of a, b
  # and c. For GPU_CORE_IO, errno is ENOENT when the failure is recorded.
  def self.fail_then_raise(kind, format, a = "", b = "", c = "")
    rest = format.gsub("%%", "")
    if rest.gsub("%s", "").include?("%")
      raise ArgumentError, "fail_then_raise: the format may hold %s and %% only"
    end
    raise ArgumentError, "fail_then_raise: at most three %s" if rest.size - rest.gsub("%s", "").size > 6
    LibC.open("/a/path/that/does/not/exist", 0) if kind == GPU::Native::GPU_CORE_IO
    r = GPU::Native.gpu_core_fail(kind, format, a, b, c)
    raise RuntimeError, "gpu_core_fail returned #{r}" if r != -1
    GPU.raise_last
  end

  # The core's last-error record.
  def self.last_error_kind
    GPU::Native.gpu_core_last_error_kind
  end

  def self.last_error_message
    GPU::Native.gpu_core_last_error_message
  end

  def self.last_error_vk_result
    GPU::Native.gpu_core_last_error_vk_result
  end

  def self.last_error_operation
    GPU::Native.gpu_core_last_error_operation
  end

  def self.last_error_reason
    GPU::Native.gpu_core_last_error_reason
  end
end

# "Class: message" of what the block raises.
def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end
