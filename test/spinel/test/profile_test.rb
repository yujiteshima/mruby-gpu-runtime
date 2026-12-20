# GPU.profile, GPU::Profile, GPU.benchmark, GPU.measure_bandwidth, and
# GPU.counters across both forms (mruby and Spinel). Prints nothing that
# depends on the machine, timing, or Ruby engine.
require "gpu_runtime" if RUBY_ENGINE == "spinel"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

puts "== profiling basics"
puts GPU.profiling?
puts error_of { GPU.profile }
puts GPU.measured_bandwidth.nil?

inside = nil
empty = GPU.profile { inside = GPU.profiling? }
puts empty.is_a?(GPU::Profile)
puts inside
puts GPU.profiling?
puts empty.dispatches.size
puts empty.waits.size
puts empty.transfers.size
puts empty.fusion_suggestions.size
puts empty.measured_bandwidth.nil?
puts empty.time_us.is_a?(Float) && empty.time_us >= 0.0
expected_clock = GPU.info[:features][:timestamp_query] ? :gpu : :cpu
puts empty.clock == expected_clock
puts empty.to_s == empty.table
puts empty.table.include?("GPU.profile on ")
puts empty.table.include?("VK_KHR_performance_query")
puts empty.trace.include?("\"traceEvents\"")
puts empty.trace.include?("\"GPU.profile\"")
puts empty.inspect.include?("#<GPU::Profile 0 dispatches, 0 waits, 0 transfers, 0 fusion suggestions, clock:")

cpu_only = GPU.profile(timestamps: false) {}
puts cpu_only.clock == :cpu
puts cpu_only.table.include?("timestamps: false")

puts "== Profile.new refused"
begin
  GPU::Profile.new
  puts "nothing raised"
rescue NoMethodError => e
  puts e.class
end

puts "== exceptions, break, and nesting"
puts error_of { GPU.profile { raise RuntimeError, "boom" } }
puts GPU.profiling?
puts error_of { GPU.profile { raise GPU::DeviceError, "lost" } }
puts GPU.profiling?
puts GPU.profile { break 7 }
puts GPU.profiling?

inner = nil
outer = GPU.profile do
  inner = GPU.profile {}
end
puts inner.is_a?(GPU::Profile) && outer.is_a?(GPU::Profile)
puts GPU.profiling?
puts error_of { GPU.profile(timestamps: true) { GPU.profile(timestamps: false) {} } }
puts GPU.profiling?
puts error_of { GPU.profile(timestamps: false) { GPU.profile(timestamps: true) {} } }
puts GPU.profiling?

puts "== write_trace errors"
begin
  empty.write_trace("/no/such/dir/trace.json")
  puts "nothing raised"
rescue SystemCallError => e
  puts "#{e.is_a?(SystemCallError)} #{e.message.include?("/no/such/dir/trace.json")}"
end

puts "== html, roofline, and memory"
rf = empty.roofline
puts rf.keys.join(" ")
puts rf[:available]
puts rf[:measured_bandwidth_gb_s].nil?
puts rf[:summary].keys.join(" ")
puts rf[:operations].size
mem = empty.memory
puts mem[:allocs]
puts mem[:frees]
puts mem[:pool_hit_rate].nil?
puts mem[:gc_count]
puts mem[:gc_events].size
puts mem[:alloc_sites].size
puts mem[:timeline].size
puts mem[:warnings].size
h = empty.html
puts h.start_with?("<!DOCTYPE html>")
puts h.include?("GPU.profile Report")
puts h.include?("Roofline Classification")
puts h.include?("Memory, Buffer Pool &amp; GC Diagnostics")
puts !h.include?("<script src") && !h.include?("<link ") && !h.include?("https://")
begin
  empty.write_html("/no/such/dir/report.html")
  puts "nothing raised"
rescue SystemCallError => e
  puts "#{e.is_a?(SystemCallError)} #{e.message.include?("/no/such/dir/report.html")}"
end

puts "== counters"
c = GPU.counters
puts c.keys.join(" ")
puts c[:extension]
puts c[:sampling]
puts c[:supported] == true || c[:supported] == false
puts c[:counters].is_a?(Array) && c[:count] == c[:counters].size
puts empty.counters[:supported] == c[:supported]

puts "== measure_bandwidth"
puts error_of { GPU.measure_bandwidth(bytes: 0) }
puts error_of { GPU.measure_bandwidth(iterations: 0) }
puts error_of { GPU.measure_bandwidth(bytes: "1M") }
puts error_of { GPU.measure_bandwidth(iterations: "2") }
puts error_of { GPU.profile { GPU.measure_bandwidth(bytes: 1024, iterations: 1) } }
bw = GPU.measure_bandwidth(bytes: 1 << 18, iterations: 2, timestamps: false)
puts bw.keys.join(" ")
puts bw[:bytes] == (1 << 18)
puts bw[:transferred_bytes] == (2 << 18)
puts bw[:iterations] == 2
puts bw[:clock] == :cpu
puts bw[:time_us].is_a?(Float) && bw[:time_us] >= 0.0
puts GPU.measured_bandwidth == bw[:bandwidth_gb_s]
bw_prof = GPU.profile(bandwidth: true) {}
puts bw_prof.measured_bandwidth == GPU.measured_bandwidth

puts "== benchmark"
puts error_of { GPU.benchmark }
puts error_of { GPU.benchmark(n: 0) {} }
puts error_of { GPU.benchmark(warmup: -1) {} }
puts error_of { GPU.benchmark(n: "5") {} }
puts error_of { GPU.benchmark(warmup: "1") {} }
puts error_of { GPU.profile { GPU.benchmark(n: 1) {} } }
b = GPU.benchmark(n: 3, warmup: 1) { 1 + 1 }
puts b.is_a?(Hash)
puts b.keys.join(" ")
puts b[:n]
puts b[:warmup]
puts b[:device] == GPU.device_name
puts b[:clock] == :cpu
puts b[:gpu].nil?
puts b[:cpu][:samples]
puts b[:cpu][:times_us].size
puts b[:cpu][:min_us] <= b[:cpu][:median_us] && b[:cpu][:median_us] <= b[:cpu][:max_us]
puts b.to_s.include?("GPU.benchmark on ")
puts b.to_s.include?("CPU:")
puts b.to_s.include?("GPU: unavailable")
puts error_of { GPU.benchmark(n: 2, warmup: 0) { raise RuntimeError, "bench-boom" } }
puts GPU.profiling?
