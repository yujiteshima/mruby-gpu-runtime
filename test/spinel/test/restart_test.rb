# Buffers that outlive their device. A program may shut the core down and use
# it again, which starts a new device. A buffer made before has no device
# then: the core refuses to use it, and releasing it leaves nothing on the new
# one. (test/core/restart_test.c tests this in the core itself.)
require "gpu_runtime_test"

def buffer
  TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32)
end

# A handle that no object owns, so that the program says when it is released.
def bare_handle
  handle = GPU::Native.gpu_core_buffer_create(4096, GPU::Native::GPU_CORE_BUFFER_STORAGE,
                                              GPU::Native::GPU_CORE_DTYPE_FLOAT32, 0, 0, 0, 0, 0)
  GPU.raise_last if handle == nil
  handle
end

def make_and_drop
  buffer
  nil
end

def counts
  m = GPU.memory
  "#{m[:buffers]} in use, #{m[:pool_buffers]} in the pool, #{m[:pool_hits]} taken from it"
end

puts "== the core goes down"
first = bare_handle
second = bare_handle
kept = buffer
puts counts
make_and_drop
GPU::Native.gpu_core_shutdown
puts error_of { kept.read }
GPU::Native.gpu_core_buffer_release(first)
puts "started: #{GPU::Native.gpu_core_ready}"

puts "== and starts again"
a = buffer
puts "started: #{GPU::Native.gpu_core_ready}"
puts counts
puts error_of { kept.read }
puts error_of { GPU.raise_last if GPU::Native.gpu_core_buffer_sync(second) != 0 }
puts GPU::Native.gpu_core_buffer_size(second)

puts "== what is left of the first device is released"
GPU::Native.gpu_core_buffer_release(second)
GC.start          # the buffer that was dropped goes now, if it has not yet
puts counts
b = buffer
puts counts

puts "== and the new device works"
ones = IO::Buffer.new(4096)
twos = IO::Buffer.new(4096)
i = 0
while i < 1024
  ones.set_value(:s32, i * 4, 1)
  twos.set_value(:s32, i * 4, 2)
  i += 1
end
a.write(ones)
b.write(twos)
back = a.read
puts "#{back.get_value(:s32, 0)} #{back.get_value(:s32, 4092)}"
back = b.read
puts "#{back.get_value(:s32, 0)} #{back.get_value(:s32, 4092)}"

# `kept` is still alive here, and released after the second device went, too.
