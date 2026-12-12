# Device memory through the collect hook (docs/spinel.md, section 5): the
# core starts a collection when the buffers have grown by
# GPU.memory[:gc_threshold], and GC.start in the hook runs the finalizers
# of the buffers that nothing holds.
require "gpu_runtime_test"

# The device memory of one buffer of 4096 bytes. The device decides it, so
# the threshold and the limit below are counted in it.
def unit
  before = GPU::Native.gpu_core_memory(GPU::Native::GPU_CORE_MEMORY_BYTES)
  b = TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32)
  GPU::Native.gpu_core_memory(GPU::Native::GPU_CORE_MEMORY_BYTES) - before
end

def drop_two
  TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32)
  TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32)
  nil
end

GPU.pool_limit = 0      # a freed buffer goes back to the device at once
one = unit
# With GPU_CORE_GC_STRESS=1 the core also collects before every creation, so
# what this program counts is not the policy's. spin test reports exit
# status 77 as a skip, with the line printed before it as the reason.
if GPU::Native.gpu_core_memory(GPU::Native::GPU_CORE_MEMORY_GC_STRESS) == 1
  puts "GPU_CORE_GC_STRESS is on, and this program counts the collections of the core's policy"
  exit 77
end
GC.start
puts "== 2000 rounds of two buffers, a collection every 16 buffers"
GPU.gc_threshold = 16 * one
start = GPU.memory
puts "alive before: #{start[:buffers]}"
most_bytes = 0
most_buffers = 0
round = 0
while round < 2000
  drop_two
  bytes = GPU::Native.gpu_core_memory(GPU::Native::GPU_CORE_MEMORY_BYTES)
  buffers = GPU::Native.gpu_core_memory(GPU::Native::GPU_CORE_MEMORY_BUFFERS)
  most_bytes = bytes if bytes > most_bytes
  most_buffers = buffers if buffers > most_buffers
  round += 1
end
after = GPU.memory
puts "most buffers alive: #{most_buffers}"
puts "most memory, in buffers: #{most_bytes / one}"
puts "collections the core started: #{after[:gc_runs] - start[:gc_runs]}"
puts "retries: #{after[:gc_retries] - start[:gc_retries]}"
puts "alive after the loop: #{after[:buffers]}"
GC.start
puts "alive after GC.start: #{GPU.memory[:buffers]}"

puts "== a limit of 16 buffers"
GPU.memory_limit = 16 * one
kept = []
made = 0
begin
  while made < 100
    kept << TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32)
    made += 1
  end
rescue GPU::OutOfMemoryError => e
  puts "#{e.class} after #{made} buffers"
  puts e.message.gsub((16 * one).to_s, "<16 buffers>")
end
puts "alive: #{GPU.memory[:buffers]}, of them kept: #{kept.size}"
kept = []
GC.start
puts "alive after GC.start: #{GPU.memory[:buffers]}"
k = TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32)
puts "a buffer fits again: #{GPU::Native.gpu_core_buffer_size(k.handle)} bytes"
