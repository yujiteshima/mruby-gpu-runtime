# Profiler with real buffer transfers and trace file export in Spinel.
require "gpu_runtime_test"

puts "== transfers inside GPU.profile"
buf = TestBuffer.new(64, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 16)
data = IO::Buffer.new(64)
i = 0
while i < 16
  data.set_value(:f32, i * 4, i.to_f)
  i += 1
end

prof = GPU.profile do
  buf.write(data)
  back = buf.read
  puts back.get_value(:f32, 12).to_i
end

transfers = prof.transfers
puts transfers.size
puts transfers[0][:bytes]
puts transfers[1][:bytes]
puts transfers[0][:time_us] >= 0.0 && transfers[1][:time_us] >= 0.0
puts prof.table.include?("128")
puts prof.trace.include?("\"cat\":\"transfer\"")

puts "== write_trace"
path = "spinel_profile_trace_test.json"
begin
  ret = prof.write_trace(path)
  puts ret == path
  content = File.read(path)
  puts content == prof.trace
ensure
  File.delete(path) if File.exist?(path)
end

puts "== finalizer cleanup"
prof = nil
GC.start
puts GPU.profiling?
