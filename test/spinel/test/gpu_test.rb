# The GPU module, through what both forms have. The same program runs under
# mruby and must print the same bytes (README.md in test/spinel), so it
# prints nothing that depends on the machine or on how a Float is printed.
require "gpu_runtime" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

def ancestry(klass)
  names = []
  c = klass
  while c
    names << c.name
    c = c.superclass
  end
  names.join(" < ")
end

puts "== error classes"
puts ancestry(GPU::Error)
puts ancestry(GPU::DeviceError)
puts ancestry(GPU::OutOfMemoryError)
puts ancestry(GPU::UnsupportedError)
puts ancestry(GPU::CompileError)
puts ancestry(GPU::ShapeError)

puts "== the batch"
puts GPU.sync_mode.inspect
puts GPU.pending
puts GPU.sync.inspect
GPU.sync_mode = :eager
puts GPU.sync_mode.inspect
GPU.sync_mode = "deferred"
puts GPU.sync_mode.inspect
puts error_of { GPU.sync_mode = :fast }
puts error_of { GPU.sync_mode = 1 }
puts error_of { GPU.sync_mode = nil }
puts error_of { GPU.sync_mode = :"de ferred" }
puts error_of { GPU.sync_mode = "" }
puts error_of { GPU.sync_mode = 1.5 }
puts GPU.sync_mode.inspect

puts "== memory settings"
puts error_of { GPU.gc_threshold = 1.5 }
puts error_of { GPU.gc_threshold = -1 }
puts error_of { GPU.memory_limit = 0 }
puts error_of { GPU.memory_limit = "1 GiB" }
puts error_of { GPU.memory_limit = -4096 }
puts error_of { GPU.pool_limit = :none }
puts error_of { GPU.gc_threshold = true }
puts error_of { GPU.pool_limit = 1.0 }
# An Integer that int64_t cannot hold is no number of bytes to mruby.
puts error_of { GPU.gc_threshold = 2**64 }
puts error_of { GPU.memory_limit = 2**63 }
puts error_of { GPU.pool_limit = -(2**64) }
puts GPU.memory[:gc_threshold] == 2**64
GPU.gc_threshold = 65536
GPU.memory_limit = 1 << 30
GPU.pool_limit = 0
memory = GPU.memory
puts memory.keys.join(" ")
puts memory[:gc_threshold]
puts memory[:limit]
puts memory[:pool_limit]
GPU.gc_threshold = 0
puts GPU.memory[:gc_threshold]
GPU.gc_threshold = nil
GPU.memory_limit = nil
GPU.pool_limit = nil
memory = GPU.memory
puts memory[:limit].inspect
puts memory[:gc_threshold] > 0
puts memory[:pool_limit] == memory[:gc_threshold]
puts memory[:heap_bytes] >= memory[:gc_threshold]

puts "== the device"
info = GPU.info
puts info.keys.join(" ")
features = info[:features]
puts features.keys.join(" ")
puts info[:backend]
puts info[:device] == GPU.device_name
puts info[:device_type].is_a?(Symbol)
puts info[:api_version].split(".").size
puts info[:max_workgroups] > 0
puts info[:max_storage_buffer_size] >= 134217728    # Vulkan guarantees 2^27 bytes
devices = GPU.devices
puts devices.size > 0
index = info[:device_index]
chosen = devices[index]
puts chosen[:index] == index
puts chosen[:name] == info[:device]
puts chosen[:type] == info[:device_type]
puts devices[0].keys.join(" ")
GPU.device = index
GPU.device = info[:device]
puts error_of { GPU.device = 1.5 }
puts error_of { GPU.device = :first }
puts error_of { GPU.device = true }
puts error_of { GPU.device = 2**64 }
puts error_of { GPU.device = -(2**64) }
puts error_of { GPU.device = nil }
# The message goes on with the machine's devices.
puts error_of { GPU.device = -1 }.split(" The devices are:")[0]
puts error_of { GPU.device = 99 }.split(" The devices are:")[0]
# A name that would match the device's if C ended it at the NUL.
puts error_of { GPU.device = info[:device][0, 3] + "\0zzz" }
begin
  GPU.device = "a device this machine does not have"
rescue ArgumentError => e
  puts "#{e.class}: #{e.message.split(" The devices are:")[0]}"
end
puts GPU.device_name == info[:device]
