# A handle used after its buffer was freed: what the stress switch makes of
# it (README.md, "Memory and the GC"). Without the switch nothing frees the
# first buffer here, so every line holds; with GPU_CORE_GC_STRESS=1 the
# collection before the second creation frees it, and the lines hold only
# because the core keeps the freed record, poisoned, and gives the device
# buffer back to the device instead of to the pool.
require "gpu_runtime_test"

# The handle of a buffer that nothing holds once this returns.
def dangling_handle
  TestBuffer.new(16, GPU::Native::GPU_CORE_DTYPE_FLOAT32).handle
end

h = dangling_handle
hits = GPU.memory[:pool_hits]
b = TestBuffer.new(16, GPU::Native::GPU_CORE_DTYPE_UINT8)   # the switch collects here
puts "the new buffer has a record of its own: #{h != b.handle}"
puts "the new buffer has a device buffer of its own: #{GPU.memory[:pool_hits] == hits}"
puts "the old handle does not read as the new buffer: " \
     "#{GPU::Native.gpu_core_buffer_dtype(h) != GPU::Native::GPU_CORE_DTYPE_UINT8}"
