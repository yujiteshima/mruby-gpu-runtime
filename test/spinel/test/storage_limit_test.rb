# The largest storage buffer (README.md, "Devices and features"): the core
# refuses a storage buffer larger than the device's maxStorageBufferRange
# when it is created, in both forms. mruby runs this program too, and must
# print the same bytes. There GPURuntimeTest is test/capi (core_test.c); in
# Spinel it is gpu_runtime_test.rb. The program lowers the limit, as a test
# may, so that what it prints does not depend on the device.
require "gpu_runtime_test" if RUBY_ENGINE == "spinel"

STORAGE = GPURuntimeTest::GPU_CORE_BUFFER_STORAGE
UNIFORM = GPURuntimeTest::GPU_CORE_BUFFER_UNIFORM
FLOAT32 = GPURuntimeTest::GPU_CORE_DTYPE_FLOAT32
UINT8 = GPURuntimeTest::GPU_CORE_DTYPE_UINT8

# The size of a buffer the core creates from the description, or
# "Class: message" of what it raises.
def created(size, usage, dtype)
  GPURuntimeTest.core_buffer_size(size, usage, dtype).to_s
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

device = GPU.info[:max_storage_buffer_size]

puts "== a limit of 65536 bytes"
GPURuntimeTest.limit_storage_buffers(65536)
puts GPU.info[:max_storage_buffer_size]
puts created(65536, STORAGE, FLOAT32)
puts created(65540, STORAGE, FLOAT32)
puts created(65540, STORAGE | UNIFORM, FLOAT32)
# A uniform buffer that is not a storage buffer has the limit of its own,
# which a dispatch checks.
puts created(65540, UNIFORM, FLOAT32)
# The memory is whole 32-bit words, and the binding covers all of it.
puts created(65533, STORAGE, UINT8)
puts created(65537, STORAGE, UINT8)

puts "== a limit that is not whole words, as MoltenVK's 4294967295"
GPURuntimeTest.limit_storage_buffers(65535)
puts created(65533, STORAGE, UINT8)
puts created(65532, STORAGE, UINT8)

puts "== the device's limit again"
GPURuntimeTest.limit_storage_buffers(device + 1)
puts GPU.info[:max_storage_buffer_size] == device
GPURuntimeTest.limit_storage_buffers(65536)
GPURuntimeTest.limit_storage_buffers(0)
puts GPU.info[:max_storage_buffer_size] == device
GPURuntimeTest.limit_storage_buffers(65536)
GPURuntimeTest.limit_storage_buffers(-1)
puts GPU.info[:max_storage_buffer_size] == device
puts created(65540, STORAGE, FLOAT32)

# One word past the device's own limit. The core refuses it before it asks
# the device for memory, so this costs nothing on any device.
over = device - device % 4 + 4
puts created(over, STORAGE, FLOAT32).sub(over.to_s, "<bytes>").sub(device.to_s, "<limit>")
