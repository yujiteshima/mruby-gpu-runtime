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

puts "== json snapshot and diff"
j = empty.to_json
puts j.include?('"schema":"mruby-gpu-profile/1"')
reloaded = GPU::Profile.from_json(j)
puts reloaded.is_a?(GPU::Profile)
puts reloaded.clock == empty.clock
puts reloaded.dispatches.size == 0
puts reloaded.table == empty.table
puts error_of { GPU::Profile.from_json(123) }
puts error_of { GPU::Profile.load_json(123) }
puts error_of { GPU::Profile.from_json("{bad") }.include?("ArgumentError: GPU::Profile.from_json")
puts error_of { GPU::Profile.from_json("{}") }.include?("schema")
puts error_of { GPU::Profile.from_json('{"schema":"other/1"}') }.include?("schema")
begin
  empty.write_json("/no/such/dir/snap.json")
  puts "nothing raised"
rescue SystemCallError => e
  puts "#{e.is_a?(SystemCallError)} #{e.message.include?("/no/such/dir/snap.json")}"
end
begin
  GPU::Profile.load_json("/no/such/dir/snap.json")
  puts "nothing raised"
rescue SystemCallError => e
  puts "#{e.is_a?(SystemCallError)} #{e.message.include?("/no/such/dir/snap.json")}"
end

puts error_of { GPU::Profile.diff("bad", empty) }
s_before = '{"schema":"mruby-gpu-profile/1","device":"DevA","clock":"gpu","asked_timestamps":true,' +
  '"duration_ns":2000000,"timestamp_period_ns":1.0,"timestamp_valid_bits":64,"lost":0,' +
  '"measured_bandwidth_gb_s":10.0,"measured_bandwidth_clock":"gpu",' +
  '"dispatches":[' +
    '{"label":"axpy","source":"app.rb:10","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":262144,"record_start_ns":0,"record_end_ns":1000,"start_ns":100000,"end_ns":500000},' +
    '{"label":"inc","source":"app.rb:11","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":131072,"record_start_ns":1000,"record_end_ns":2000,"start_ns":500000,"end_ns":700000}' +
  '],"waits":[{"reason":"buffer","dispatches":2,"start_ns":50000,"end_ns":750000,"gpu_ns":600000,"failed":false}],' +
  '"transfers":[],"fusion_suggestions":[],' +
  '"memory":{"start_live_bytes":0,"start_pool_bytes":0,"end_live_bytes":131072,"end_pool_bytes":0,' +
    '"events":[{"time_ns":100,"kind":"alloc_miss","size":131072,"allocated":131072,"live_bytes":131072,"pool_bytes":0,"source":"app.rb:10"}],' +
    '"gc_events":[{"reason":"threshold","start_ns":200,"end_ns":500,"bytes_before":131072,"bytes_after":65536,"graveyard_bytes":0,"buffers_before":2,"buffers_after":1}]},' +
  '"counters":{"supported":false,"reason":"none","counters":[]}}'
s_after = '{"schema":"mruby-gpu-profile/1","device":"DevB","clock":"gpu","asked_timestamps":true,' +
  '"duration_ns":1000000,"timestamp_period_ns":1.0,"timestamp_valid_bits":64,"lost":0,' +
  '"measured_bandwidth_gb_s":20.0,"measured_bandwidth_clock":"gpu",' +
  '"dispatches":[' +
    '{"label":"axpy","source":"app.rb:10","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":262144,"record_start_ns":0,"record_end_ns":1000,"start_ns":100000,"end_ns":300000},' +
    '{"label":"fuse","source":"app.rb:20","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":131072,"record_start_ns":1000,"record_end_ns":2000,"start_ns":300000,"end_ns":400000}' +
  '],"waits":[{"reason":"buffer","dispatches":2,"start_ns":50000,"end_ns":450000,"gpu_ns":300000,"failed":false}],' +
  '"transfers":[],"fusion_suggestions":[],' +
  '"memory":{"start_live_bytes":0,"start_pool_bytes":131072,"end_live_bytes":131072,"end_pool_bytes":0,' +
    '"events":[{"time_ns":100,"kind":"alloc_hit","size":131072,"allocated":131072,"live_bytes":131072,"pool_bytes":0,"source":"app.rb:10"}],' +
    '"gc_events":[]},"counters":{"supported":false,"reason":"none","counters":[]}}'
pb = GPU::Profile.from_json(s_before)
pa = GPU::Profile.from_json(s_after)
diff = GPU::Profile.diff(pb, pa)
puts diff.is_a?(Hash)
puts diff.keys.join(" ")
puts diff.to_s == diff[:table]
puts diff[:summary][:before_device]
puts diff[:summary][:after_device]
puts diff[:summary][:wall_us][:delta_us].to_i
puts diff[:summary][:gpu_us][:delta_us].to_i
puts diff[:summary][:dispatches][:delta]
puts diff[:memory][:gc_count][:delta]
puts diff[:operations].map { |o| "#{o[:label]}:#{o[:status]}" }.join(" ")
puts diff[:sources].map { |s| "#{s[:source]}:#{s[:status]}" }.join(" ")
puts diff.to_s.include?("GPU::Profile.diff")
puts diff.to_s.include?("different devices")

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
