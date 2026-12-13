# Buffers through the core: what a buffer knows about itself, bytes in and
# out, the dtypes, the errors the core reports, and the pool.
require "gpu_runtime_test"

puts "== a buffer"
a = TestBuffer.new(24, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 2, 3)
h = a.handle
puts GPU::Native.gpu_core_buffer_size(h)
puts GPU::Native.gpu_core_dtype_name(GPU::Native.gpu_core_buffer_dtype(h))
puts GPU::Native.gpu_core_buffer_ndim(h)
dims = []
axis = 0
while axis <= GPU::Native::GPU_CORE_MAX_DIMS
  dims << GPU::Native.gpu_core_buffer_dim(h, axis)
  axis += 1
end
puts dims.join(" ")
puts GPU::Native.gpu_core_buffer_count(h)
puts GPU::Native.gpu_core_buffer_usage(h)
puts GPU::Native.gpu_core_buffer_tag(h)
GPU::Native.gpu_core_buffer_set_tag(h, 7)
puts GPU::Native.gpu_core_buffer_tag(h)

puts "== bytes in and out"
bytes = IO::Buffer.new(24)
i = 0
while i < 6
  bytes.set_value(:f32, i * 4, i * 0.5 - 1.0)
  i += 1
end
a.write(bytes)
back = a.read
halves = []
i = 0
while i < 6
  halves << (back.get_value(:f32, i * 4) * 2).to_i
  i += 1
end
puts halves.join(" ")
puts GPU::Native.gpu_core_buffer_sync(h)

puts "== dtypes"
dtype = 0
while dtype <= 4
  puts "#{dtype} #{GPU::Native.gpu_core_dtype_name(dtype)} #{GPU::Native.gpu_core_dtype_size(dtype)}"
  dtype += 1
end
b = TestBuffer.new(10, GPU::Native::GPU_CORE_DTYPE_UINT8)
puts "#{GPU::Native.gpu_core_buffer_ndim(b.handle)} #{GPU::Native.gpu_core_buffer_dim(b.handle, 0)}"
c = TestBuffer.new(12, GPU::Native::GPU_CORE_DTYPE_UINT16, 3, 1, 2)
puts "#{GPU::Native.gpu_core_buffer_ndim(c.handle)} #{GPU::Native.gpu_core_buffer_count(c.handle)}"

puts "== errors from the core"
puts error_of { TestBuffer.new(24, 9, 2, 3) }
puts error_of { TestBuffer.new(24, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 1, 1, 1, 1, 1) }
puts error_of { TestBuffer.new(10, GPU::Native::GPU_CORE_DTYPE_FLOAT32) }
puts error_of { TestBuffer.new(24, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 4, 3) }
puts error_of { TestBuffer.new(16, GPU::Native::GPU_CORE_DTYPE_INT32, 2, 0) }
puts error_of { TestBuffer.new(0, GPU::Native::GPU_CORE_DTYPE_FLOAT32) }
puts error_of {
  GPU.raise_last if GPU::Native.gpu_core_buffer_create(16, 0, 0, 0, 0, 0, 0, 0) == nil
}
puts error_of {
  GPU.raise_last if GPU::Native.gpu_core_pipeline_create(bytes, 6, 1, 0, 0, "half a word") == nil
}

puts "== the pool"
def make_and_drop(bytes)
  TestBuffer.new(bytes, GPU::Native::GPU_CORE_DTYPE_UINT8)
  nil
end
GPU.pool_limit = nil
GC.start          # the buffer of 0 bytes above goes now
before = GPU.memory
make_and_drop(4096)
GC.start
dropped = GPU.memory
make_and_drop(4096)
again = GPU.memory
puts dropped[:pool_buffers] - before[:pool_buffers]
puts again[:pool_hits] - dropped[:pool_hits]
puts again[:pool_misses] - dropped[:pool_misses]
GC.start
puts GPU.memory[:buffers]

# a, b and c are still alive here. The device goes at the end of the
# program, in at_exit, and a buffer released after it frees its host record.
