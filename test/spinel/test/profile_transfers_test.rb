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

puts "== memory & write_html"
mem_prof = GPU.profile do
  b1 = TestBuffer.new(4096, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 1024)
  b2 = TestBuffer.new(8192, GPU::Native::GPU_CORE_DTYPE_FLOAT32, 2048)
  b1 = b2 = nil
end
m = mem_prof.memory
puts m[:allocs] >= 2
puts m[:alloc_bytes] >= 12288
puts m[:peak_bytes] >= m[:peak_live_bytes]
puts m[:timeline].size >= 2
puts mem_prof.table.include?("memory & GC:")
hpath = "spinel_profile_report_test.html"
begin
  ret = mem_prof.write_html(hpath)
  puts ret == hpath
  hcontent = File.read(hpath)
  puts hcontent == mem_prof.html
  puts hcontent.start_with?("<!DOCTYPE html>")
  puts !hcontent.include?("<script src") && !hcontent.include?("<link ") && !hcontent.include?("https://")
ensure
  File.delete(hpath) if File.exist?(hpath)
end

puts "== write_json, load_json, and diff"
jpath = "spinel_profile_snap_test.json"
begin
  ret = mem_prof.write_json(jpath)
  puts ret == jpath
  loaded = GPU::Profile.load_json(jpath)
  puts loaded.memory[:allocs] == mem_prof.memory[:allocs]
  puts loaded.memory[:peak_bytes] == mem_prof.memory[:peak_bytes]
  d = GPU::Profile.diff(mem_prof, loaded)
  puts d[:memory][:allocs][:delta] == 0
  puts d[:memory][:peak_bytes][:delta] == 0
  puts d.to_s == d[:table]
ensure
  File.delete(jpath) if File.exist?(jpath)
end

puts "== finalizer cleanup"
prof = mem_prof = nil
GC.start
puts GPU.profiling?
