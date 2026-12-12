# What the programs in test/ share: `require "gpu_runtime_test"`.
#
# The runtime's binding has no buffer class: a gem's binding wraps the
# handles (docs/spinel.md, section 5), as mruby-gpu-narray does in mruby.
# TestBuffer does the same here, as small as it can be.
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

# "Class: message" of what the block raises.
def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

# "GPU::ShapeError < ArgumentError < ... < BasicObject"
def ancestry(klass)
  names = []
  c = klass
  while c
    names << c.name
    c = c.superclass
  end
  names.join(" < ")
end
