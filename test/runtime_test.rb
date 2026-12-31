# mruby-gpu-runtime -- tests of the GPU module on its own (no arrays).
# Run: mruby test/runtime_test.rb
#
# The first half checks the GPU module, which needs this gem only. The second
# half checks the C API (include/gpu_runtime.h): buffers, pipelines, dispatch
# and sync. C functions cannot be called from Ruby, so it runs through the
# small gem in test/capi, and is skipped, with a line saying so, in a build
# that leaves that gem out. List both to run everything:
#
#   conf.gem '/path/to/mruby-gpu-runtime'
#   conf.gem '/path/to/mruby-gpu-runtime/test/capi'

$pass = 0
$fail = 0

def ok(label)
  $pass += 1
  puts "PASS #{label}"
end

def ng(label, detail)
  $fail += 1
  puts "FAIL #{label}: #{detail}"
end

def assert_true(label, cond, detail = "false")
  cond ? ok(label) : ng(label, detail)
end

def assert_raise(label, klass)
  begin
    yield
  rescue => e
    if e.is_a?(klass)
      return ok(label)
    else
      return ng(label, "expected #{klass}, got #{e.class}: #{e.message}")
    end
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

# A JSON parser small enough to live here, for the traces of GPU.profile:
# mruby's default gems have none, and no Regexp. It raises ArgumentError on
# anything that is not well-formed JSON. Strings come back with their escapes
# as written.
class MiniJSON
  def self.parse(s)
    j = new(s)
    v = j.value
    j.space
    j.bad("trailing characters") if j.at < s.bytesize
    v
  end

  attr_reader :at

  def initialize(s)
    @s = s
    @n = s.bytesize
    @at = 0
  end

  def bad(what)
    raise ArgumentError, "JSON: #{what} at byte #{@at}"
  end

  def peek
    @at < @n ? @s.getbyte(@at) : nil
  end

  def space
    while (b = peek) && (b == 32 || b == 9 || b == 10 || b == 13)
      @at += 1
    end
  end

  def digit?(b)
    b && b >= 48 && b <= 57
  end

  def digits
    bad("a digit expected") unless digit?(peek)
    @at += 1 while digit?(peek)
  end

  def value
    space
    case peek
    when 123 then object                      # {
    when 91 then array                        # [
    when 34 then string                       # "
    when 116 then word("true", true)
    when 102 then word("false", false)
    when 110 then word("null", nil)
    when nil then bad("a value expected")
    else number
    end
  end

  def word(w, v)
    bad("#{w} expected") unless @s.byteslice(@at, w.bytesize) == w
    @at += w.bytesize
    v
  end

  def object
    @at += 1
    h = {}
    space
    if peek == 125
      @at += 1
      return h
    end
    loop do
      space
      bad("a key expected") unless peek == 34
      k = string
      space
      bad(": expected") unless peek == 58
      @at += 1
      h[k] = value
      space
      b = peek
      @at += 1
      return h if b == 125
      bad(", or } expected") unless b == 44
    end
  end

  def array
    @at += 1
    a = []
    space
    if peek == 93
      @at += 1
      return a
    end
    loop do
      a << value
      space
      b = peek
      @at += 1
      return a if b == 93
      bad(", or ] expected") unless b == 44
    end
  end

  def string
    @at += 1
    start = @at
    loop do
      b = peek
      bad("unterminated string") if b.nil?
      bad("control character in a string") if b < 32
      if b == 34
        s = @s.byteslice(start, @at - start)
        @at += 1
        return s
      end
      if b == 92                              # \
        @at += 1
        e = peek
        if e == 117                           # \uXXXX
          4.times do
            @at += 1
            h = peek
            bad("hex digit expected") unless digit?(h) || (h && ((h >= 97 && h <= 102) || (h >= 65 && h <= 70)))
          end
        else
          bad("bad escape") unless e && [34, 92, 47, 98, 102, 110, 114, 116].include?(e)
        end
      end
      @at += 1
    end
  end

  def number
    start = @at
    @at += 1 if peek == 45                    # -
    if peek == 48
      @at += 1
    else
      digits
    end
    if peek == 46                             # .
      @at += 1
      digits
    end
    if peek == 101 || peek == 69              # e E
      @at += 1
      @at += 1 if peek == 43 || peek == 45
      digits
    end
    t = @s.byteslice(start, @at - start)
    t.include?(".") || t.include?("e") || t.include?("E") ? t.to_f : t.to_i
  end
end

# Check the trace of a GPU::Profile against the Chrome Trace Event Format: an
# object with a traceEvents array, every event an object with ph, pid, tid
# and ts, and every complete event ("X") with a name and a dur. Returns the
# complete events, or nil when the check failed.
def check_trace(label, prof)
  doc = begin
    MiniJSON.parse(prof.trace)
  rescue ArgumentError => e
    ng(label, e.message)
    return nil
  end
  events = doc.is_a?(Hash) ? doc["traceEvents"] : nil
  unless events.is_a?(Array)
    ng(label, "no traceEvents array")
    return nil
  end
  number = lambda { |v| v.is_a?(Integer) || v.is_a?(Float) }
  bad = events.find do |ev|
    !(ev.is_a?(Hash) && ev["ph"].is_a?(String) && ev["pid"].is_a?(Integer) && ev["tid"].is_a?(Integer) &&
      number.call(ev["ts"]) && ev["ts"] >= 0 &&
      (ev["ph"] != "X" || (ev["name"].is_a?(String) && number.call(ev["dur"]) && ev["dur"] >= 0)))
  end
  if bad
    ng(label, "not a trace event: #{bad.inspect}")
    return nil
  end
  ok(label)
  events.select { |ev| ev["ph"] == "X" }
end

# Whether the slices of each thread nest or follow one another, as a trace
# viewer needs: none starts inside another and ends after it.
def slices_nest?(slices)
  by_tid = {}
  slices.each { |s| (by_tid[s["tid"]] ||= []) << s }
  by_tid.values.all? do |list|
    ends = []
    list.sort { |a, b| a["ts"] == b["ts"] ? b["dur"] <=> a["dur"] : a["ts"] <=> b["ts"] }.all? do |s|
      ends.pop while !ends.empty? && ends[-1] <= s["ts"] + 0.0005
      fits = ends.empty? || s["ts"] + s["dur"] <= ends[-1] + 0.0005
      ends.push(s["ts"] + s["dur"])
      fits
    end
  end
end

def near?(a, b)
  (a - b).abs < 0.01
end

# ---- choosing the device, before it starts ----
#
# These come first: GPU.info below starts the device, and then it cannot
# change. They end by going back to the default, so the rest of this file runs
# on the device a program that chooses nothing gets (MRUBY_GPU_DEVICE, or the
# first device that is not a CPU).
CAPI = Object.const_defined?(:GPURuntimeTest)
DEVICE_TYPES = [:integrated, :discrete, :virtual, :cpu, :other]

devices = GPU.devices
assert_true("GPU.devices is a non-empty Array", devices.is_a?(Array) && !devices.empty?,
            devices.inspect)
assert_true("each device has its index, a name and a type",
            devices.each_with_index.all? { |d, i|
              d.is_a?(Hash) && d[:index] == i && d[:name].is_a?(String) && !d[:name].empty? &&
                DEVICE_TYPES.include?(d[:type])
            }, devices.inspect)
assert_true("GPU.devices does not start the device", !GPURuntimeTest.ready?) if CAPI

def assert_raise_with(label, klass, *parts)
  begin
    yield
  rescue => e
    return ng(label, "expected #{klass}, got #{e.class}: #{e.message}") unless e.is_a?(klass)
    missing = parts.reject { |p| e.message.include?(p) }
    return ok(label) if missing.empty?
    return ng(label, "message lacks #{missing.inspect}: #{e.message.inspect}")
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

last = devices[-1]
assert_raise_with("a name no device has -> ArgumentError that lists the devices", ArgumentError,
                  "no such device", "0: \"#{devices[0][:name]}\"", devices[0][:type].to_s) do
  GPU.device = "no such device"
end
assert_raise_with("an empty name -> ArgumentError", ArgumentError, "name") { GPU.device = "" }
assert_raise_with("an index past the last device -> ArgumentError", ArgumentError,
                  devices.size.to_s, last[:name]) { GPU.device = devices.size }
assert_raise_with("a negative index -> ArgumentError", ArgumentError, "-1") { GPU.device = -1 }
if (1 << 32).is_a?(Integer) && (1 << 32) > 0
  assert_raise_with("an index past 32 bits -> ArgumentError, and not a device it wraps to",
                    ArgumentError, "4294967296") { GPU.device = 1 << 32 }
end
assert_raise_with("neither an index nor a name -> TypeError", TypeError, "Symbol") { GPU.device = :gpu }
assert_true("a device is chosen by index", (GPU.device = last[:index]) == last[:index])
assert_true("a device is chosen by its name", (GPU.device = devices[0][:name]) == devices[0][:name])
assert_true("a name matches without regard to case, and as a part of the device's name",
            (GPU.device = last[:name].upcase) && (GPU.device = last[:name][0, 3].downcase))
assert_true("choosing does not start the device", !GPURuntimeTest.ready?) if CAPI
env = CAPI ? GPURuntimeTest.device_env : nil
env_is_index = env && env.each_char.all? { |c| "0123456789".include?(c) }   # no Regexp in the default gems
if env && !(env_is_index ? env.to_i < devices.size
                         : devices.any? { |d| d[:name].downcase.include?(env.downcase) })
  # The person running this named a device that is not here. Check the error,
  # then run the rest on a device chosen in the script, which wins.
  assert_raise_with("MRUBY_GPU_DEVICE that matches no device -> GPU::DeviceError", GPU::DeviceError,
                    "MRUBY_GPU_DEVICE", env, devices[0][:name]) { GPU.device = nil }
  assert_raise_with("and the same when the device starts", GPU::DeviceError, "MRUBY_GPU_DEVICE") { GPU.info }
  assert_true("a failed start can be followed by a choice", (GPU.device = 0) == 0)
  env = nil
  default_fails = true
  expected = devices[0]
else
  default_fails = false
  assert_true("nil goes back to the default", (GPU.device = nil).nil?)
  expected = if env
    env_is_index ? devices[env.to_i] :
      (devices.find { |d| d[:name].downcase == env.downcase } ||
       devices.find { |d| d[:name].downcase.include?(env.downcase) })
  else
    devices.find { |d| d[:type] != :cpu } || devices[0]
  end
end

info = GPU.info
puts "device: #{info[:device]} (#{info[:backend]} #{info[:api_version]})"
puts "devices: #{devices.map { |d| "#{d[:index]}: #{d[:name]} (#{d[:type]})" }.join(", ")}"
puts "MRUBY_GPU_DEVICE=#{env}" if env
puts "features: #{info[:features].inspect}"
puts "max_storage_buffer_size: #{info[:max_storage_buffer_size]}"
puts

# ---- the device in use ----
assert_true(env ? "the device is the one MRUBY_GPU_DEVICE names"
                : "the default device is the first that is not a CPU",
            info[:device_index] == expected[:index], info[:device_index].inspect)
assert_true("GPU.info names the device GPU.devices lists at :device_index",
            info[:device] == expected[:name] && info[:device_type] == expected[:type],
            [info[:device], info[:device_type]].inspect)
assert_true("the device in use can be chosen again, by index and by name",
            (GPU.device = info[:device_index]) && (GPU.device = info[:device]))
if default_fails
  assert_raise_with("nil after the start, with MRUBY_GPU_DEVICE matching nothing -> GPU::DeviceError",
                    GPU::DeviceError, "MRUBY_GPU_DEVICE") { GPU.device = nil }
else
  assert_true("and by nil, when it is the default", (GPU.device = nil).nil?)
end
other = devices.find { |d| d[:index] != info[:device_index] && d[:name] != info[:device] }
if other
  assert_raise_with("another device, after the start -> GPU::Error", GPU::Error,
                    "already started", info[:device]) { GPU.device = other[:index] }
  assert_raise_with("and by name", GPU::Error, "already started") { GPU.device = other[:name] }
else
  puts "NOTE  one device here: refusing another device after the start is not tested"
end
assert_raise_with("a name no device has, after the start -> ArgumentError", ArgumentError,
                  "no such device") { GPU.device = "no such device" }
assert_true("a refused choice leaves the device as it was", GPU.info[:device_index] == info[:device_index])

# ---- features ----
FEATURE_KEYS = [:storage_8bit, :timestamp_query, :subgroups, :memory_budget]
feats = info[:features]
assert_true("GPU.info[:features] has exactly the four documented keys",
            feats.is_a?(Hash) && feats.keys == FEATURE_KEYS, feats.inspect)
assert_true("each feature is true or false",
            feats.is_a?(Hash) && feats.values.all? { |v| v == true || v == false }, feats.inspect)

# ---- device information ----
assert_true("GPU.info is a Hash", info.is_a?(Hash), info.class.to_s)
assert_true("GPU.info[:device] is a non-empty String",
            info[:device].is_a?(String) && !info[:device].empty?, info[:device].inspect)
assert_true("GPU.info[:backend] is Vulkan", info[:backend] == "Vulkan", info[:backend].inspect)
assert_true("GPU.info[:api_version] looks like 1.x.y",
            info[:api_version].is_a?(String) && info[:api_version].start_with?("1."),
            info[:api_version].inspect)
assert_true("GPU.info[:max_workgroups] is positive",
            info[:max_workgroups].is_a?(Integer) && info[:max_workgroups] > 0,
            info[:max_workgroups].inspect)
assert_true("GPU.info[:max_storage_buffer_size] is at least what Vulkan guarantees, 128 MiB",
            info[:max_storage_buffer_size].is_a?(Integer) && info[:max_storage_buffer_size] >= 1 << 27,
            info[:max_storage_buffer_size].inspect)
assert_true("GPU.device_name matches GPU.info[:device]",
            GPU.device_name == info[:device], GPU.device_name.inspect)

# ---- the batch, with nothing recorded ----
assert_true("nothing is pending at start", GPU.pending == 0, "pending = #{GPU.pending}")
assert_true("GPU.sync with nothing pending returns nil", GPU.sync.nil?)
assert_true("GPU.sync leaves nothing pending", GPU.pending == 0, "pending = #{GPU.pending}")

# ---- sync mode ----
assert_true("default sync mode is :deferred", GPU.sync_mode == :deferred, GPU.sync_mode.inspect)
GPU.sync_mode = :eager
assert_true("sync_mode reports :eager", GPU.sync_mode == :eager, GPU.sync_mode.inspect)
GPU.sync_mode = :deferred
assert_true("sync_mode reports :deferred again", GPU.sync_mode == :deferred, GPU.sync_mode.inspect)
assert_raise("unknown sync mode -> ArgumentError", ArgumentError) { GPU.sync_mode = :later }
assert_true("a rejected mode leaves the mode unchanged", GPU.sync_mode == :deferred,
            GPU.sync_mode.inspect)

# ---- the exception classes ----
assert_true("GPU::Error is a StandardError", GPU::Error.superclass == StandardError,
            GPU::Error.superclass.inspect)
[GPU::DeviceError, GPU::OutOfMemoryError, GPU::UnsupportedError, GPU::CompileError].each do |c|
  assert_true("#{c} is a GPU::Error", c.superclass == GPU::Error, c.superclass.inspect)
end
assert_true("GPU::ShapeError is an ArgumentError", GPU::ShapeError.superclass == ArgumentError,
            GPU::ShapeError.superclass.inspect)
assert_raise("rescue GPU::Error catches a subclass", GPU::Error) { raise GPU::DeviceError, "lost" }
assert_raise("rescue StandardError catches GPU::Error", StandardError) { raise GPU::Error, "x" }
assert_true("a GPU::Error is not a RuntimeError or an ArgumentError",
            !(GPU::Error <= RuntimeError) && !(GPU::Error <= ArgumentError))
assert_true("a bad argument is not a GPU::Error",
            begin; GPU.sync_mode = :later; rescue GPU::Error; false; rescue ArgumentError; true; end)

# ---- the profiler, with nothing dispatched ----
# The dispatches, waits and transfers are tested with the C API below.
assert_true("the test's JSON parser reads JSON, and refuses what is not",
            MiniJSON.parse('{"a":[1,-2.5e3,true,null,"x\"y"],"b":{}}') ==
              { "a" => [1, -2500.0, true, nil, 'x\"y'], "b" => {} } &&
              ['{"a":1,}', '[1 2]', '{"a":}', '{"a":1', "\"\x01\"", '"\x"', '[01]', '{a:1}', '[1.]', 'nul', '[]]'].all? do |s|
                begin; MiniJSON.parse(s); false; rescue ArgumentError; true; end
              end)
assert_true("no profile runs outside GPU.profile", GPU.profiling? == false)
assert_raise_with("GPU.profile without a block -> ArgumentError", ArgumentError, "block") { GPU.profile }
assert_raise_with("an unknown keyword -> ArgumentError", ArgumentError, "foo") { GPU.profile(foo: 1) {} }
inside = nil
empty = GPU.profile { inside = GPU.profiling? }
assert_true("GPU.profile returns a GPU::Profile", empty.is_a?(GPU::Profile), empty.class.inspect)
assert_true("GPU.profiling? is true inside the block and false after it",
            inside == true && GPU.profiling? == false, inside.inspect)
assert_true("an empty block records nothing",
            empty.dispatches == [] && empty.waits == [] && empty.transfers == [] &&
              empty.fusion_suggestions == [],
            [empty.dispatches, empty.waits, empty.transfers, empty.fusion_suggestions].inspect)
assert_true("empty#to_s equals empty#table", empty.to_s == empty.table)
assert_true("GPU.measured_bandwidth is nil before GPU.measure_bandwidth runs",
            GPU.measured_bandwidth.nil?)
empty_counters = GPU.counters
assert_true("GPU.counters reports VK_KHR_performance_query honestly",
            empty_counters.is_a?(Hash) &&
              empty_counters[:extension] == "VK_KHR_performance_query" &&
              (empty_counters[:supported] == true || empty_counters[:supported] == false) &&
              empty_counters[:sampling] == false &&
              empty_counters[:counters].is_a?(Array) &&
              empty_counters[:count] == empty_counters[:counters].size &&
              empty.counters[:supported] == empty_counters[:supported],
            empty_counters.inspect)
assert_true("#table reports hardware counter status",
            empty.table.include?("VK_KHR_performance_query") &&
              empty.table.include?(empty_counters[:supported] ? "available" : "not supported"),
            empty.table)
assert_raise_with("GPU.benchmark without a block -> ArgumentError", ArgumentError, "block") { GPU.benchmark }
assert_raise_with("GPU.benchmark with n: 0 -> ArgumentError", ArgumentError, "at least 1") do
  GPU.benchmark(n: 0) {}
end
assert_raise_with("GPU.benchmark with negative warmup -> ArgumentError", ArgumentError, "negative") do
  GPU.benchmark(warmup: -1) {}
end
assert_raise_with("GPU.benchmark with non-Integer n -> TypeError", TypeError, "String") do
  GPU.benchmark(n: "5") {}
end
assert_raise_with("GPU.benchmark inside GPU.profile -> ArgumentError", ArgumentError, "inside") do
  GPU.profile { GPU.benchmark(n: 1) {} }
end
assert_raise_with("GPU.measure_bandwidth with bytes: 0 -> ArgumentError", ArgumentError, "positive") do
  GPU.measure_bandwidth(bytes: 0)
end
assert_raise_with("GPU.measure_bandwidth with iterations: 0 -> ArgumentError", ArgumentError, "at least 1") do
  GPU.measure_bandwidth(iterations: 0)
end
assert_raise_with("GPU.measure_bandwidth inside GPU.profile -> ArgumentError", ArgumentError, "inside") do
  GPU.profile { GPU.measure_bandwidth(bytes: 1024, iterations: 1) }
end
empty_bench = GPU.benchmark(n: 3, warmup: 1) { 1 + 1 }
assert_true("GPU.benchmark on a block with no GPU work returns CPU stats and nil GPU stats",
            empty_bench.is_a?(Hash) && empty_bench[:n] == 3 && empty_bench[:warmup] == 1 &&
              empty_bench[:clock] == :cpu && empty_bench[:gpu].nil? &&
              empty_bench[:cpu][:samples] == 3 && empty_bench[:cpu][:times_us].size == 3 &&
              empty_bench[:cpu][:min_us] <= empty_bench[:cpu][:median_us] &&
              empty_bench[:cpu][:median_us] <= empty_bench[:cpu][:max_us] &&
              empty_bench.to_s.include?("CPU:") && empty_bench.to_s.include?("GPU: unavailable"),
            empty_bench.inspect)
CLOCK = feats[:timestamp_query] ? :gpu : :cpu
assert_true("the profile has GPU time where the device has timestamp queries, and CPU-side time elsewhere",
            empty.clock == CLOCK, empty.clock.inspect)
assert_true("timestamps: false asks for CPU-side time", GPU.profile(timestamps: false) {}.clock == :cpu)
assert_true("#time_us is how long the block took", empty.time_us.is_a?(Float) && empty.time_us >= 0,
            empty.time_us.inspect)
assert_true("#table is a String that says which kind of time it shows",
            empty.table.is_a?(String) &&
              empty.table.include?(CLOCK == :gpu ? "GPU time from timestamp queries" : "CPU-side time"),
            empty.table.inspect)
ev = check_trace("the trace of an empty block is Chrome trace JSON", empty)
assert_true("and has only the block's own slice", ev && ev.map { |e| e["name"] } == ["GPU.profile"], ev.inspect)
assert_true("GPU::Profile.new does not exist: a profile comes from GPU.profile",
            begin; GPU::Profile.new; false; rescue NoMethodError; true; end)

assert_raise_with("an exception in the block goes on", RuntimeError, "boom") { GPU.profile { raise "boom" } }
assert_true("and ends the profile", GPU.profiling? == false)
assert_raise("a GPU::Error in the block keeps its class", GPU::DeviceError) do
  GPU.profile { raise GPU::DeviceError, "lost" }
end
assert_true("break leaves the block with its value and ends the profile",
            GPU.profile { break 7 } == 7 && GPU.profiling? == false)
assert_raise_with("a profile inside another cannot ask for another kind of time", ArgumentError,
                  "inside") { GPU.profile { GPU.profile(timestamps: false) {} } }
assert_true("and the outer one has ended too", GPU.profiling? == false)

assert_raise_with("writing the trace where no file can be -> an error naming the path", StandardError,
                  "/no/such/dir/trace.json") { empty.write_trace("/no/such/dir/trace.json") }
assert_raise_with("writing HTML where no file can be -> an error naming the path", StandardError,
                  "/no/such/dir/report.html") { empty.write_html("/no/such/dir/report.html") }
empty_rf = empty.roofline
assert_true("#roofline is unavailable before GPU.measure_bandwidth runs",
            empty_rf.is_a?(Hash) && empty_rf[:available] == false &&
              empty_rf[:measured_bandwidth_gb_s].nil? &&
              empty_rf[:summary] == { memory_bound: 0, launch_bound: 0, compute_bound: 0, unclassified: 0 } &&
              empty_rf[:operations] == [],
            empty_rf.inspect)
empty_mem = empty.memory
assert_true("#memory reports zero allocations and GCs for an empty block",
            empty_mem.is_a?(Hash) && empty_mem[:allocs] == 0 && empty_mem[:frees] == 0 &&
              empty_mem[:alloc_bytes] == 0 && empty_mem[:pool_hit_rate].nil? &&
              empty_mem[:gc_count] == 0 && empty_mem[:gc_events] == [] &&
              empty_mem[:alloc_sites] == [] && empty_mem[:timeline] == [] &&
              empty_mem[:warnings] == [] && empty_mem[:peak_bytes] >= empty_mem[:start_bytes],
            empty_mem.inspect)
empty_html = empty.html
assert_true("#html generates a self-contained single-file HTML report with no external resources",
            empty_html.is_a?(String) &&
              empty_html.start_with?("<!DOCTYPE html>") &&
              empty_html.include?("GPU.profile Report") &&
              empty_html.include?("CPU / Wait / GPU Timeline") &&
              empty_html.include?("Per-Ruby-Line Cost Breakdown") &&
              empty_html.include?("Roofline Classification") &&
              empty_html.include?("Concrete GPU.fuse Suggestions") &&
              empty_html.include?("Memory, Buffer Pool &amp; GC Diagnostics") &&
              !empty_html.include?("<script src") && !empty_html.include?("<link ") &&
              !empty_html.include?("https://"))
html_json_marker = '<script id="profile-data" type="application/json">'
html_json_start = empty_html.index(html_json_marker)
html_json_end = html_json_start ? empty_html.index("</script>", html_json_start + html_json_marker.size) : nil
empty_html_data = html_json_end ? MiniJSON.parse(empty_html[(html_json_start + html_json_marker.size)...html_json_end]) : nil
assert_true("#html embeds valid JSON profile payload",
            empty_html_data.is_a?(Hash) && empty_html_data["dispatches"] == [] &&
              empty_html_data["memory"].is_a?(Array) && empty_html_data["memory"].size == 2,
            empty_html_data.inspect)
if Object.const_defined?(:File)
  # Next to this file, as the camera and image tests write theirs: Android
  # has /tmp only from 15 on, and only for the shell user.
  path = File.join(File.dirname(__FILE__), "write_trace_test.json")
  hpath = File.join(File.dirname(__FILE__), "write_report_test.html")
  begin
    assert_true("#write_trace writes #trace to a file, and returns the path",
                empty.write_trace(path) == path && File.read(path) == empty.trace)
    assert_true("#write_html writes #html to a file, and returns the path",
                empty.write_html(hpath) == hpath && File.read(hpath) == empty.html)
  ensure
    File.delete(path) rescue nil
    File.delete(hpath) rescue nil
  end
end

# -- profiler #47: JSON snapshot export/load and GPU::Profile.diff --
empty_json = empty.to_json
assert_true("#to_json exports valid snapshot JSON with schema mruby-gpu-profile/1",
            empty_json.is_a?(String) && empty_json.include?('"schema":"mruby-gpu-profile/1"') &&
              MiniJSON.parse(empty_json)["schema"] == "mruby-gpu-profile/1")
reloaded_empty = GPU::Profile.from_json(empty_json)
assert_true("GPU::Profile.from_json round-trips an empty profile",
            reloaded_empty.is_a?(GPU::Profile) &&
              reloaded_empty.clock == empty.clock &&
              reloaded_empty.dispatches == [] &&
              reloaded_empty.waits == [] &&
              reloaded_empty.transfers == [] &&
              reloaded_empty.table == empty.table &&
              near?(reloaded_empty.time_us, empty.time_us))
assert_raise_with("from_json with non-String -> TypeError", TypeError, "Integer") { GPU::Profile.from_json(123) }
assert_raise_with("load_json with non-String -> TypeError", TypeError, "Integer") { GPU::Profile.load_json(123) }
assert_raise_with("from_json with invalid JSON -> ArgumentError", ArgumentError, "from_json") { GPU::Profile.from_json("{bad") }
assert_raise_with("from_json without schema -> ArgumentError", ArgumentError, "schema") { GPU::Profile.from_json("{}") }
assert_raise_with("from_json with wrong schema -> ArgumentError", ArgumentError, "schema") do
  GPU::Profile.from_json('{"schema":"other/99"}')
end
assert_raise_with("from_json with trailing garbage -> ArgumentError", ArgumentError, "trailing") do
  GPU::Profile.from_json('{"schema":"mruby-gpu-profile/1"} []')
end
assert_raise_with("write_json to invalid path -> error naming path", StandardError,
                  "/no/such/dir/snap.json") { empty.write_json("/no/such/dir/snap.json") }
assert_raise_with("load_json from missing path -> error naming path", StandardError,
                  "/no/such/dir/snap.json") { GPU::Profile.load_json("/no/such/dir/snap.json") }
if Object.const_defined?(:File)
  jpath = File.join(File.dirname(__FILE__), "snapshot_test.json")
  begin
    assert_true("#write_json and GPU::Profile.load_json round-trip through a file",
                empty.write_json(jpath) == jpath &&
                  GPU::Profile.load_json(jpath).to_json == empty_json)
  ensure
    File.delete(jpath) rescue nil
  end
end

# Deterministic cross-device optimization diff via JSON snapshots.
snap_before_json = '{"schema":"mruby-gpu-profile/1","device":"Raspberry Pi 5 V3D","clock":"gpu","asked_timestamps":true,' \
  '"duration_ns":2000000,"timestamp_period_ns":1.0,"timestamp_valid_bits":64,"lost":0,' \
  '"measured_bandwidth_gb_s":10.0,"measured_bandwidth_clock":"gpu",' \
  '"dispatches":[' \
    '{"label":"axpy","source":"app.rb:10","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":262144,"record_start_ns":1000,"record_end_ns":2000,"start_ns":100000,"end_ns":500000},' \
    '{"label":"axpy","source":"app.rb:10","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":262144,"record_start_ns":2000,"record_end_ns":3000,"start_ns":500000,"end_ns":900000},' \
    '{"label":"inc","source":"app.rb:11","batch":1,"clock":"gpu","groups":[64,1,1],"bytes":131072,"record_start_ns":950000,"record_end_ns":951000,"start_ns":1000000,"end_ns":1200000}' \
  '],"waits":[' \
    '{"reason":"buffer","dispatches":2,"start_ns":50000,"end_ns":920000,"gpu_ns":800000,"failed":false},' \
    '{"reason":"memory","dispatches":1,"start_ns":960000,"end_ns":1250000,"gpu_ns":200000,"failed":false}' \
  '],"transfers":[{"bytes":131072,"start_ns":1300000,"end_ns":1400000}],' \
  '"fusion_suggestions":[{"start":0,"count":2,"batch":0,"elements":16384,"bytes":65536,"time_ns":800000}],' \
  '"memory":{"start_live_bytes":0,"start_pool_bytes":0,"end_live_bytes":262144,"end_pool_bytes":0,' \
    '"events":[' \
      '{"time_ns":500,"kind":"alloc_miss","size":131072,"allocated":131072,"live_bytes":131072,"pool_bytes":0,"source":"app.rb:10"},' \
      '{"time_ns":600,"kind":"alloc_miss","size":131072,"allocated":131072,"live_bytes":262144,"pool_bytes":0,"source":"app.rb:11"}' \
    '],"gc_events":[' \
      '{"reason":"threshold","start_ns":930000,"end_ns":950000,"bytes_before":262144,"bytes_after":131072,"graveyard_bytes":0,"buffers_before":2,"buffers_after":1}' \
    ']},"counters":{"supported":false,"reason":"none","counters":[]}}'
snap_after_json = '{"schema":"mruby-gpu-profile/1","device":"Apple M6","clock":"gpu","asked_timestamps":true,' \
  '"duration_ns":800000,"timestamp_period_ns":1.0,"timestamp_valid_bits":64,"lost":0,' \
  '"measured_bandwidth_gb_s":100.0,"measured_bandwidth_clock":"gpu",' \
  '"dispatches":[' \
    '{"label":"axpy","source":"app.rb:10","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":262144,"record_start_ns":1000,"record_end_ns":2000,"start_ns":100000,"end_ns":300000},' \
    '{"label":"fuse","source":"app.rb:20","batch":0,"clock":"gpu","groups":[64,1,1],"bytes":131072,"record_start_ns":2000,"record_end_ns":3000,"start_ns":300000,"end_ns":350000}' \
  '],"waits":[' \
    '{"reason":"buffer","dispatches":2,"start_ns":50000,"end_ns":400000,"gpu_ns":250000,"failed":false}' \
  '],"transfers":[{"bytes":65536,"start_ns":410000,"end_ns":430000}],' \
  '"fusion_suggestions":[],' \
  '"memory":{"start_live_bytes":0,"start_pool_bytes":131072,"end_live_bytes":131072,"end_pool_bytes":0,' \
    '"events":[' \
      '{"time_ns":500,"kind":"alloc_hit","size":131072,"allocated":131072,"live_bytes":131072,"pool_bytes":0,"source":"app.rb:10"}' \
    '],"gc_events":[]},"counters":{"supported":false,"reason":"none","counters":[]}}'

sb_prof = GPU::Profile.from_json(snap_before_json)
sa_prof = GPU::Profile.from_json(snap_after_json)
assert_raise_with("GPU::Profile.diff with non-Profile -> TypeError", TypeError, "GPU::Profile") do
  GPU::Profile.diff("bad", sa_prof)
end
d_cmp = GPU::Profile.diff(sb_prof, sa_prof)
assert_true("GPU::Profile.diff returns a structured Hash with formatted #to_s",
            d_cmp.is_a?(Hash) && d_cmp.to_s == d_cmp[:table] &&
              d_cmp[:summary][:before_device] == "Raspberry Pi 5 V3D" &&
              d_cmp[:summary][:after_device] == "Apple M6" &&
              near?(d_cmp[:summary][:wall_us][:delta_us], -1200.0) &&
              near?(d_cmp[:summary][:wall_us][:delta_pct], -60.0) &&
              near?(d_cmp[:summary][:wall_us][:speedup], 2.5) &&
              near?(d_cmp[:summary][:gpu_us][:delta_us], -750.0) &&
              near?(d_cmp[:summary][:gpu_us][:delta_pct], -75.0) &&
              near?(d_cmp[:summary][:gpu_us][:speedup], 4.0) &&
              d_cmp[:summary][:dispatches] == { before: 3, after: 2, delta: -1 } &&
              d_cmp[:summary][:waits] == { before: 2, after: 1, delta: -1 } &&
              d_cmp[:summary][:fusion_suggestions] == { before: 1, after: 0, delta: -1 },
            d_cmp[:summary].inspect)
assert_true("GPU::Profile.diff aligns operations as faster, removed, and added",
            d_cmp[:operations].map { |o| [o[:label], o[:status], o[:delta_count]] } ==
              [["axpy", :faster, -1], ["inc", :removed, -1], ["fuse", :added, 1]],
            d_cmp[:operations].inspect)
assert_true("GPU::Profile.diff aligns Ruby source lines across profiles",
            d_cmp[:sources].map { |s| [s[:source], s[:status]] } ==
              [["app.rb:10", :faster], ["app.rb:11", :removed], ["app.rb:20", :added]],
            d_cmp[:sources].inspect)
assert_true("GPU::Profile.diff reports memory, pool hit rate, and GC deltas",
            d_cmp[:memory][:peak_bytes] == { before: 262144, after: 131072, delta: -131072 } &&
              d_cmp[:memory][:gc_count] == { before: 1, after: 0, delta: -1 } &&
              near?(d_cmp[:memory][:pool_hit_rate][:before], 0.0) &&
              near?(d_cmp[:memory][:pool_hit_rate][:after], 1.0) &&
              near?(d_cmp[:memory][:pool_hit_rate][:delta], 1.0),
            d_cmp[:memory].inspect)
assert_true("GPU::Profile.diff text table shows cross-device note, ops, source lines, and memory",
            d_cmp.to_s.include?("GPU::Profile.diff") &&
              d_cmp.to_s.include?("different devices") &&
              d_cmp.to_s.include?("axpy") && d_cmp.to_s.include?("fuse") &&
              d_cmp.to_s.include?("app.rb:10") && d_cmp.to_s.include?("pool hit rate"),
            d_cmp.to_s)
d_same = GPU::Profile.diff(sb_prof, sb_prof)
assert_true("self-diff reports zero deltas and :unchanged statuses",
            near?(d_same[:summary][:wall_us][:delta_us], 0.0) &&
              near?(d_same[:summary][:gpu_us][:delta_us], 0.0) &&
              d_same[:operations].all? { |o| o[:status] == :unchanged && o[:delta_count] == 0 } &&
              d_same[:sources].all? { |s| s[:status] == :unchanged && s[:delta_count] == 0 },
            d_same[:summary].inspect)

# ---- buffer memory: GPU.memory, GPU.gc_threshold=, GPU.memory_limit=, GPU.pool_limit= ----
mem = GPU.memory
puts "memory: #{mem.inspect}"
assert_true("GPU.memory has its thirteen keys",
            mem.keys.sort == [:buffers, :bytes, :gc_retries, :gc_runs, :gc_threshold, :heap_bytes, :limit, :peak_bytes,
                              :pool_buffers, :pool_bytes, :pool_hits, :pool_limit, :pool_misses],
            mem.keys.inspect)
assert_true("the heap has a size", mem[:heap_bytes].is_a?(Integer) && mem[:heap_bytes] > 0, mem.inspect)
mib = 1 << 20
default_step = [[mem[:heap_bytes] / 8, 256 * mib].min, mib].max
assert_true("the default gc_threshold is an eighth of the heap, at most 256 MiB",
            mem[:gc_threshold] == default_step, "#{mem[:gc_threshold]} vs #{default_step}")
assert_true("there is no memory limit by default", mem[:limit].nil?, mem.inspect)
assert_true("the counts are Integers that are not negative",
            [:bytes, :buffers, :peak_bytes, :gc_runs, :gc_retries,
             :pool_bytes, :pool_buffers, :pool_hits, :pool_misses].all? { |k| mem[k].is_a?(Integer) && mem[k] >= 0 },
            mem.inspect)
assert_true("the default pool_limit is the gc_threshold", mem[:pool_limit] == default_step, mem.inspect)
GPU.gc_threshold = 12345
assert_true("GPU.gc_threshold= sets the step", GPU.memory[:gc_threshold] == 12345)
GPU.gc_threshold = 0
assert_true("0 turns the early GC off", GPU.memory[:gc_threshold] == 0)
GPU.gc_threshold = nil
assert_true("nil is the default again", GPU.memory[:gc_threshold] == default_step)
GPU.memory_limit = 1 << 30
assert_true("GPU.memory_limit= sets the limit", GPU.memory[:limit] == 1 << 30)
GPU.memory_limit = nil
assert_true("nil is no limit again", GPU.memory[:limit].nil?)
big = 5 << 30   # past 32 bits: not an Integer where mruby's Integer has 32 bits
if big.is_a?(Integer) && big > 0
  GPU.memory_limit = big
  GPU.gc_threshold = big
  GPU.pool_limit = big
  assert_true("a limit past 32 bits stays as it is",
              GPU.memory[:limit] == big && GPU.memory[:gc_threshold] == big &&
              GPU.memory[:pool_limit] == big, GPU.memory.inspect)
  GPU.memory_limit = nil
  GPU.gc_threshold = nil
  GPU.pool_limit = nil
end
assert_raise_with("a negative gc_threshold is an ArgumentError", ArgumentError, "GPU.gc_threshold=", "negative") { GPU.gc_threshold = -1 }
assert_raise_with("a gc_threshold that is not an Integer is a TypeError", TypeError, "GPU.gc_threshold=", "String") { GPU.gc_threshold = "1" }
assert_raise_with("a negative memory_limit is an ArgumentError", ArgumentError, "GPU.memory_limit=", "negative") { GPU.memory_limit = -1 }
assert_raise_with("a memory_limit of 0 is an ArgumentError", ArgumentError, "GPU.memory_limit=", "above 0") { GPU.memory_limit = 0 }
assert_raise_with("a memory_limit that is not an Integer is a TypeError", TypeError, "GPU.memory_limit=", "Float") { GPU.memory_limit = 1.5 }
GPU.gc_threshold = 54321
assert_true("the pool_limit follows GPU.gc_threshold=", GPU.memory[:pool_limit] == 54321)
GPU.gc_threshold = 0
assert_true("and is the default threshold when the early GC is off", GPU.memory[:pool_limit] == default_step)
GPU.pool_limit = 12345
assert_true("GPU.pool_limit= sets the limit", GPU.memory[:pool_limit] == 12345)
GPU.gc_threshold = nil
assert_true("which GPU.gc_threshold= then leaves alone", GPU.memory[:pool_limit] == 12345)
GPU.pool_limit = 0
assert_true("0 turns the pool off", GPU.memory[:pool_limit] == 0)
GPU.pool_limit = nil
assert_true("nil is the default again", GPU.memory[:pool_limit] == default_step)
assert_raise_with("a negative pool_limit is an ArgumentError", ArgumentError, "GPU.pool_limit=", "negative") { GPU.pool_limit = -1 }
assert_raise_with("a pool_limit that is not an Integer is a TypeError", TypeError, "GPU.pool_limit=", "Symbol") { GPU.pool_limit = :off }
assert_true("a refused value changes nothing",
            GPU.memory[:gc_threshold] == default_step && GPU.memory[:limit].nil? &&
            GPU.memory[:pool_limit] == default_step, GPU.memory.inspect)

# ---- the C API, through test/capi ----
if Object.const_defined?(:GPURuntimeTest)
  T = GPURuntimeTest
  B = GPURuntimeTest::Buffer
  puts
  puts "C API #{T.api_version.join('.')}"

  def assert_raise_message(label, klass, *parts)
    begin
      yield
    rescue => e
      return ng(label, "expected #{klass}, got #{e.class}: #{e.message}") unless e.is_a?(klass)
      missing = parts.reject { |p| e.message.include?(p) }
      return ok(label) if missing.empty?
      return ng(label, "message lacks #{missing.inspect}: #{e.message.inspect}")
    end
    ng(label, "expected #{klass}, but nothing was raised")
  end

  # The master branch of mruby, after the release of 4.0.0.
  newer_mruby = (MRUBY_VERSION.split(".").map { |v| v.to_i } <=> [4, 1]) >= 0

  # That one also starts its GC by bytes: those that mrb_malloc hands out, and
  # those of the buffers, which the runtime reports to it (the last section
  # below). The tests of the GCs that the runtime starts need garbage that
  # waits for those, so there they turn mruby's off: with
  # GC.malloc_threshold = 0 mruby counts the bytes and starts nothing.
  malloc_threshold = GC.respond_to?(:malloc_threshold) ? GC.malloc_threshold : nil
  only_the_runtime_collects = lambda do |on|
    GC.malloc_threshold = on ? 0 : malloc_threshold if malloc_threshold
  end

  # -- version --
  major, minor = T.api_version
  assert_true("gpu_rt_require accepts the version it was built with", T.require_api(major, minor))
  assert_raise_message("gpu_rt_require refuses a newer minor", RuntimeError,
                       "#{major}.#{minor + 1}", "#{major}.#{minor}", "capi_test.c",
                       "Update mruby-gpu-runtime") { T.require_api(major, minor + 1) }
  assert_raise_message("gpu_rt_require refuses another major", RuntimeError,
                       "#{major + 1}.0", "Update mruby-gpu-runtime") { T.require_api(major + 1, 0) }
  if major == 0 && minor > 0
    assert_raise_message("gpu_rt_require refuses an older minor while the major is 0",
                         RuntimeError, "Update the gem") { T.require_api(0, minor - 1) }
  end
  # With __FILE_NAME__ the message names the file alone, so the path of the
  # gem's source tree is not built into the binary.
  if T.file_name_macro?
    begin
      T.require_api(major, minor + 1)
      ng("gpu_rt_require names the calling file without its directory", "nothing was raised")
    rescue RuntimeError => e
      assert_true("gpu_rt_require names the calling file without its directory",
                  e.message.start_with?("capi_test.c needs "), e.message.inspect)
    end
  end

  # -- two states --
  #
  # A program may open more than one mrb_state. Closing one runs every gem's
  # final function for it, and the runtime's must leave the states still open
  # as they were: the GC that the runtime starts when a buffer does not fit,
  # and the profiler. These come first among the C API tests because closing a
  # state also shuts the device down, as the runtime has always done: this
  # state must not hold anything on it yet, but for what the last of them
  # makes to outlive it. Closing a state also forgets the device chosen, so a
  # device that this script chose is chosen again.
  GC.start
  held = { buffers: GPU.memory[:buffers], pipelines: T.pipeline_count, pending: T.pending }
  if held.values.all? { |v| v == 0 }
    only_the_runtime_collects.call(true)
    T.open_and_close_state
    GPU.device = expected[:index] if default_fails
    GPU.gc_threshold = 0
    GPU.memory_limit = 4 << 20
    begin
      64.times { B.floats(1 << 16) }   # 256 KiB each, and one in use at a time
      ok("after another state is closed, the runtime still runs the GC when a buffer does not fit")
    rescue GPU::OutOfMemoryError => e
      ng("after another state is closed, the runtime still runs the GC when a buffer does not fit",
         "#{e.message} #{GPU.memory.inspect}")
    ensure
      GPU.memory_limit = nil
      GPU.gc_threshold = nil
    end

    # The same through the core, as the binding of a gem with a core creates
    # its buffers (binding_test.c). Such a buffer does not name the state
    # that asks for it, as gpu_rt_buffer_create does, so the binding names it
    # with gpu_mrb_collect_for. Another state is closed first, so that this
    # state is not named yet: the GC runs only if the binding names it.
    GC.start
    held = { buffers: GPU.memory[:buffers], pipelines: T.pipeline_count, pending: T.pending }
    if held.values.all? { |v| v == 0 }
      T.open_and_close_state
      GPU.device = expected[:index] if default_fails
      GPU.gc_threshold = 0
      GPU.memory_limit = 4 << 20
      begin
        64.times { T.core_floats(1 << 16) }
        ok("a gem's binding that creates buffers through the core gets the GC with gpu_mrb_collect_for")
      rescue GPU::OutOfMemoryError => e
        ng("a gem's binding that creates buffers through the core gets the GC with gpu_mrb_collect_for",
           "#{e.message} #{GPU.memory.inspect}")
      ensure
        GPU.memory_limit = nil
        GPU.gc_threshold = nil
      end
    else
      ng("a gem's binding that creates buffers through the core gets the GC with gpu_mrb_collect_for",
         "this state holds #{held.inspect} on the device, so another state is not closed")
    end
    only_the_runtime_collects.call(false)
    prof = GPU.profile { a = B.floats(256); T.inc(a); a.read }
    assert_true("and GPU.profile still records what runs",
                prof.is_a?(GPU::Profile) && prof.dispatches.map { |x| x[:label] } == ["inc"],
                prof.inspect)

    # What this state holds when another one is closed outlives its device,
    # and the next GPU operation starts a new one. Using it raises then, and
    # the GC frees it without a trace on the new device. (The core has more
    # tests of this, in C: test/core/restart_test.c.)
    def live_buffers
      n = 0
      ObjectSpace.each_object(B) { n += 1 }
      n
    end
    device_holds = [:bytes, :buffers, :pool_bytes, :pool_buffers]
    before_shutdown = "created before the last gpu_core_shutdown()"
    old = B.floats(256).write([1.0] * 256)
    old_inc = GPURuntimeTest::Pipeline.inc
    old_inc.inc(old)   # recorded, and not run when the device goes
    T.open_and_close_state
    GPU.device = expected[:index] if default_fails
    assert_raise_message("mapping a buffer whose device went with another state -> GPU::Error", GPU::Error,
                         "mapping a buffer: the device is gone") { old.map_and_raise }
    a = B.floats(256).write([1.0] * 256)   # starts the device again
    assert_raise_message("and once the device has started again, too", GPU::Error,
                         "mapping a buffer: the buffer is gone", before_shutdown) { old.map_and_raise }
    assert_raise_message("so does syncing it", GPU::Error,
                         "syncing a buffer: the buffer is gone", before_shutdown) { old.sync }
    assert_raise_message("and a dispatch that binds it", GPU::Error,
                         "gpu_rt_dispatch(inc): the buffer at binding 0 is gone", before_shutdown) { T.inc(old) }
    assert_raise_message("and a dispatch of a pipeline from before", GPU::Error,
                         "the pipeline is gone", before_shutdown) { old_inc.inc(a) }
    assert_true("its size and its shape can still be asked for", old.bytesize == 1024 && old.shape == [256],
                [old.bytesize, old.shape].inspect)
    GC.start
    live, before = live_buffers, GPU.memory
    old = old_inc = nil
    GC.start
    after = GPU.memory
    assert_true("the GC frees that buffer", live == 2 && live_buffers == 1, [live, live_buffers].inspect)
    assert_true("and the new device holds what it held before",
                device_holds.all? { |k| after[k] == before[k] } && after[:buffers] == 1, [before, after].inspect)
    b = B.floats(256).write([1.0] * 256)
    T.inc(b)
    assert_true("the next buffer of that size does not get its memory, and works",
                GPU.memory[:pool_hits] == before[:pool_hits] && b.read == [2.0] * 256,
                [GPU.memory, b.read.first(4)].inspect)
    T.open_and_close_state
    GPU.device = expected[:index] if default_fails
    a = b = nil
    GC.start
    after = GPU.memory   # starts the device again
    assert_true("a buffer that the GC frees while the device is down leaves nothing on the next one",
                live_buffers == 0 && device_holds.all? { |k| after[k] == 0 }, [live_buffers, after].inspect)
  else
    ng("after another state is closed, the runtime still runs the GC when a buffer does not fit",
       "this state holds #{held.inspect} on the device, so another state is not closed")
  end

  # -- context --
  assert_true("the context is ready once GPU.info has run", T.ready?)
  di = T.device_info
  assert_true("gpu_rt_context_info agrees with GPU.info",
              di[:name] == info[:device] && di[:backend] == info[:backend] &&
              di[:api].join(".") == info[:api_version] &&
              di[:max_workgroups] == info[:max_workgroups] &&
              di[:index] == info[:device_index] && di[:type] == info[:device_type], di.inspect)
  assert_true("gpu_rt_context_has_feature agrees with GPU.info[:features], in the enum's order",
              T.features[0, 4] == FEATURE_KEYS.map { |k| feats[k] }, T.features.inspect)
  assert_true("an unknown feature is false", T.features.size == 5 && T.features[4] == false,
              T.features.inspect)
  assert_raise_message("a context handle that is not the runtime's -> ArgumentError",
                       ArgumentError, "gpu_rt_sync", "gpu_rt_context_get") { T.sync_bad_context }

  # -- buffers --
  a = B.floats(5)
  assert_true("a buffer reports the size it was created with", a.bytesize == 20, a.bytesize.to_s)
  a.write([1, 2, 3, 4, 5])
  assert_true("what is written through a mapping is read back", a.read == [1.0, 2.0, 3.0, 4.0, 5.0],
              a.read.inspect)
  assert_raise_message("3 bytes with no dtype -> ArgumentError: not whole float32 elements",
                       ArgumentError, "3 bytes", "float32") { B.with_usage(3, 1) }
  e = B.floats(0)
  assert_true("an empty buffer has size 0 and reads as []", e.bytesize == 0 && e.read == [],
              "#{e.bytesize} #{e.read.inspect}")
  assert_raise_message("usage 0 -> ArgumentError", ArgumentError, "usage") { B.with_usage(16, 0) }
  assert_raise_message("unknown usage bits -> ArgumentError", ArgumentError, "usage") { B.with_usage(16, 6) }
  assert_true("a buffer can be released without being wrapped", B.create_and_release(64))
  assert_true("gpu_rt_buffer_check finds a wrapped buffer", T.buffer?(a))
  assert_true("gpu_rt_buffer_check returns NULL for other objects",
              !T.buffer?("x") && !T.buffer?(nil) && !T.buffer?(1) && !T.buffer?([a]))
  assert_true("gpu_rt_buffer_get reads a buffer passed in from Ruby", T.bytesize_of(a) == 20)
  assert_raise_message("gpu_rt_buffer_get of a String -> TypeError", TypeError, "String") { T.bytesize_of("x") }

  # -- dtype and shape --
  f32, u8, u16, i32 = 0, 1, 2, 3
  assert_true("the dtypes, their element sizes, and a value that is not one",
              T.dtypes == [["float32", 4], ["uint8", 1], ["uint16", 2], ["int32", 4], ["unknown", 0]],
              T.dtypes.inspect)
  assert_true("a shape has room for at least 3 dimensions", T.max_dims >= 3, T.max_dims.to_s)

  assert_true("a description with only a size is float32 with one dimension",
              a.dtype == f32 && a.ndim == 1 && a.shape == [5] && a.count == 5,
              [a.dtype, a.ndim, a.shape, a.count].inspect)
  assert_true("an empty buffer has shape [0]", e.shape == [0] && e.count == 0 && e.ndim == 1,
              e.shape.inspect)

  m = B.typed(f32, [2, 3])
  assert_true("the size comes from the shape: float32 [2, 3] is 24 bytes",
              m.bytesize == 24 && m.shape == [2, 3] && m.ndim == 2 && m.count == 6,
              [m.bytesize, m.shape, m.ndim, m.count].inspect)
  m.write([1, 2, 3, 4, 5, 6])
  assert_true("a two-dimensional buffer maps as its elements in row-major order",
              m.read == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], m.read.inspect)
  assert_true("a size that agrees with the shape is accepted",
              B.typed(f32, [2, 3], 24).shape == [2, 3])
  v = B.typed(u16, [2, 3, 4])
  assert_true("uint16 [2, 3, 4] is 48 bytes in 3 dimensions",
              v.bytesize == 48 && v.count == 24 && v.ndim == 3 && v.shape == [2, 3, 4] && v.dtype == u16,
              [v.bytesize, v.count, v.shape].inspect)
  w = B.typed(i32, [T.max_dims > 3 ? 2 : 1] + [1] * (T.max_dims - 1))
  assert_true("a buffer with the most dimensions", w.ndim == T.max_dims && w.shape.size == T.max_dims)
  assert_true("a zero extent makes an empty buffer and is kept in the shape",
              B.typed(i32, [3, 0, 2]).shape == [3, 0, 2] && B.typed(i32, [3, 0, 2]).bytesize == 0 &&
              B.typed(i32, [3, 0, 2]).count == 0)
  assert_true("a zero extent next to huge ones does not overflow",
              B.typed(f32, [0xffffffff, 0xffffffff, 0, 0xffffffff]).bytesize == 0) if T.max_dims >= 4

  bytes = B.typed(u8, nil, 3)
  assert_true("uint8 with only a size: 3 bytes are 3 elements",
              bytes.bytesize == 3 && bytes.shape == [3] && bytes.count == 3 && bytes.dtype == u8,
              [bytes.bytesize, bytes.shape].inspect)
  bytes.write_bytes("\x01\x80\xff")
  assert_true("uint8 elements are read back", bytes.read_values == [1, 128, 255], bytes.read_values.inspect)
  words = B.typed(u16, nil, 6).write_bytes("\x01\x00\x00\x01\xff\xff")
  assert_true("uint16 with only a size: 6 bytes are 3 elements", words.shape == [3], words.shape.inspect)
  assert_true("int32 with only a size: 8 bytes are 2 elements", B.typed(i32, nil, 8).shape == [2])

  assert_true("gpu_rt_buffer_get reads the dtype and shape of a buffer passed in from Ruby",
              T.describe(m) == ["float32", [2, 3], 6, 24] && T.describe(v) == ["uint16", [2, 3, 4], 24, 48] &&
              T.describe(bytes) == ["uint8", [3], 3, 3] && T.describe(a) == ["float32", [5], 5, 20],
              [T.describe(m), T.describe(v), T.describe(bytes), T.describe(a)].inspect)

  assert_raise_message("a size that disagrees with the shape -> ArgumentError naming both",
                       ArgumentError, "20 bytes", "[2, 3]", "float32", "24 bytes") { B.typed(f32, [2, 3], 20) }
  assert_raise_message("a size that is not whole elements -> ArgumentError",
                       ArgumentError, "5 bytes", "uint16") { B.typed(u16, nil, 5) }
  assert_raise_message("an empty shape with a size set still has to agree", ArgumentError,
                       "[0]", "8 bytes") { B.typed(f32, [0], 8) }
  assert_raise_message("more dimensions than the runtime has -> ArgumentError", ArgumentError,
                       "#{T.max_dims + 1} dimensions", "at most #{T.max_dims}") do
    B.typed(f32, [1] * T.max_dims, 0, T.max_dims + 1)
  end
  assert_raise_message("a value that is not a dtype -> ArgumentError", ArgumentError,
                       "#{T.dtypes.size - 1} is not a dtype") { B.typed(T.dtypes.size - 1, [2]) }
  assert_raise_message("a negative dtype -> ArgumentError", ArgumentError, "not a dtype") { B.typed(-1, [2]) }
  assert_raise_message("a shape whose bytes overflow -> ArgumentError", ArgumentError,
                       "int32", "[4294967295, 4294967295, 4294967295]", "size_t") do
    B.typed(i32, [0xffffffff, 0xffffffff, 0xffffffff])
  end

  # -- the largest storage buffer --
  #
  # A dispatch binds a storage buffer whole, and one binding covers at most
  # maxStorageBufferRange bytes, so the core refuses a larger storage buffer
  # when it is created (src/core/gpu_buffer.c, "The largest storage buffer").
  # The tests lower the limit to 64 KiB, as a device with that limit has it.
  #
  # assert_created is assert_true for a condition that creates a buffer: a
  # raise, such as a refusal that should not happen, fails that check, and
  # the tests after it still run.
  def assert_created(label, detail = "false")
    begin
      cond = yield
    rescue => e
      return ng(label, "#{e.class}: #{e.message}")
    end
    assert_true(label, cond, detail)
  end
  storage, uniform = 1, 2
  device_limit = info[:max_storage_buffer_size]
  T.limit_storage_buffers(65536)
  assert_true("a test can lower the largest storage buffer, and GPU.info reports the lower limit",
              GPU.info[:max_storage_buffer_size] == 65536, GPU.info[:max_storage_buffer_size].inspect)
  assert_created("a storage buffer at the limit is created") { B.with_usage(65536, storage).bytesize == 65536 }
  before = GPU.memory
  assert_raise_message("one word more -> ArgumentError naming the size and the limit", ArgumentError,
                       "gpu_rt_buffer_create", "a storage buffer of 65540 bytes", "the most on this device is 65536",
                       "gpu_core_test_limit_storage_buffers") { B.with_usage(65540, storage) }
  after = GPU.memory
  assert_true("a refused buffer asks the device for nothing, and takes nothing from the pool",
              [:buffers, :pool_hits, :pool_misses].all? { |k| after[k] == before[k] }, [before, after].inspect)
  assert_raise_message("a buffer for storage and uniform use is checked too", ArgumentError,
                       "65540 bytes") { B.with_usage(65540, storage | uniform) }
  assert_created("a uniform buffer is not a storage buffer: a dispatch checks its own limit") do
    B.with_usage(65540, uniform).bytesize == 65540
  end
  assert_raise_message("a shape whose bytes pass the limit -> ArgumentError", ArgumentError,
                       "a storage buffer of 66048 bytes") { B.typed(f32, [128, 129]) }
  assert_created("65533 uint8 take 65536 bytes of memory, in whole 32-bit words, and fit") do
    B.typed(u8, nil, 65533).bytesize == 65533
  end
  assert_raise_message("65537 uint8 do not", ArgumentError, "a storage buffer of 65537 bytes") { B.typed(u8, nil, 65537) }
  assert_raise_message("a buffer that a gem's core creates is refused the same way", ArgumentError,
                       "a storage buffer of 65540 bytes", "65536") { T.core_buffer(65540, storage) }
  # A limit that is not whole words, as MoltenVK's 4294967295 is: the
  # binding covers the buffer's memory, so the limit itself and sizes up to
  # 2 bytes below it do not fit either.
  T.limit_storage_buffers(65535)
  assert_raise_message("at a limit of 65535 bytes, 65533 uint8 take 65536 -> ArgumentError that says so",
                       ArgumentError, "65533 bytes takes 65536 in whole 32-bit words",
                       "the most on this device is 65535") { B.typed(u8, nil, 65533) }
  assert_created("and 65532 fit") { B.typed(u8, nil, 65532).bytesize == 65532 }
  T.limit_storage_buffers(device_limit + 1)
  assert_true("a limit above the device's leaves the device's",
              GPU.info[:max_storage_buffer_size] == device_limit, GPU.info[:max_storage_buffer_size].inspect)
  T.limit_storage_buffers(65536)
  T.limit_storage_buffers(0)
  assert_created("0 is the device's limit again", GPU.info[:max_storage_buffer_size].inspect) do
    GPU.info[:max_storage_buffer_size] == device_limit && B.with_usage(65540, storage).bytesize == 65540
  end
  T.limit_storage_buffers(65536)
  T.limit_storage_buffers(-1)
  assert_true("and so is a negative number", GPU.info[:max_storage_buffer_size] == device_limit)
  # Past the device's own limit. The core refuses these before it asks the
  # device for memory, so they cost nothing on any device.
  over = device_limit - device_limit % 4 + 4
  assert_raise_message("a storage buffer one word past the device's limit -> ArgumentError",
                       ArgumentError, "#{over} bytes", "the most on this device is #{device_limit}",
                       "maxStorageBufferRange") { B.with_usage(over, storage) }
  if device_limit % 4 != 0   # MoltenVK: 4294967295
    assert_raise_message("#{device_limit} uint8, at a limit that is not whole words, take one word more",
                         ArgumentError, "takes #{over} in whole 32-bit words") { B.typed(u8, nil, device_limit) }
  end

  GPU.sync
  img = B.typed(u8, [3, 3]).write_bytes("\x00\x01\x7f\x80\x81\xfe\xff\x10\x20")
  wide = T.widen(img)
  assert_true("a dispatch from a uint8 buffer makes an int32 buffer of the same shape",
              T.pending == 1 && T.describe(wide) == ["int32", [3, 3], 9, 36], T.describe(wide).inspect)
  assert_true("the shader reads 9 uint8 elements as words and writes int32",
              wide.read_values == [-128, -127, -1, 0, 1, 126, 127, -112, -96], wide.read_values.inspect)
  assert_true("the dispatch leaves its uint8 input alone",
              img.read_values == [0, 1, 127, 128, 129, 254, 255, 16, 32], img.read_values.inspect)
  assert_raise_message("a gem can refuse a buffer by its dtype", TypeError, "uint8", "float32") { T.widen(a) }

  # -- dispatch into the batch --
  GPU.sync
  b = B.floats(5).write([10, 20, 30, 40, 50])
  c = T.axpy(a, b, 2.0)
  assert_true("a dispatch is recorded, not run", T.pending == 1 && GPU.pending == 1,
              "pending = #{T.pending}")
  assert_true("mapping the result runs the batch", c.read == [12.0, 24.0, 36.0, 48.0, 60.0],
              c.read.inspect)
  assert_true("nothing is pending after the read", T.pending == 0, "pending = #{T.pending}")

  d = T.axpy(c, a, 0.5, "half-plus")      # 7 14 21 28 35
  T.inc(d)
  T.inc(d)
  assert_true("three dispatches wait in one batch", T.pending == 3, "pending = #{T.pending}")
  assert_true("mapping a buffer the batch does not touch leaves it pending",
              b.read == [10.0, 20.0, 30.0, 40.0, 50.0] && T.pending == 3, "pending = #{T.pending}")
  b.sync
  assert_true("gpu_rt_buffer_sync of an untouched buffer leaves it pending", T.pending == 3)
  assert_true("later dispatches see what earlier ones wrote", d.read == [9.0, 16.0, 23.0, 30.0, 37.0],
              d.read.inspect)

  T.inc(d)
  d.sync
  assert_true("gpu_rt_buffer_sync runs the batch that touches the buffer", T.pending == 0)
  T.inc(d)
  T.sync
  assert_true("gpu_rt_sync runs everything", T.pending == 0 && d.read == [11.0, 18.0, 25.0, 32.0, 39.0],
              d.read.inspect)

  big = B.floats(1000).write((0...1000).to_a)
  r = T.inc(T.axpy(big, big, 3.0)).read    # 4 workgroups, the last one partly past n
  assert_true("a dispatch over several workgroups", r[0] == 1.0 && r[255] == 1021.0 &&
              r[256] == 1025.0 && r[999] == 3997.0, [r[0], r[255], r[256], r[999]].inspect)

  z = T.inc(B.floats(0))
  assert_true("a dispatch of 0 workgroups is recorded and does nothing",
              T.pending == 1 && z.read == [])

  GPU.sync_mode = :eager
  f = T.inc(B.floats(2).write([1, 2]))
  assert_true(":eager runs a dispatch before gpu_rt_dispatch returns", T.pending == 0)
  GPU.sync_mode = :deferred
  assert_true(":eager gives the same result", f.read == [2.0, 3.0], f.read.inspect)

  # -- pipelines --
  g = B.floats(3).write([1, 2, 3])
  T.inc_and_release(g)
  assert_true("a pipeline released while its dispatch waits still runs",
              T.pending == 1 && g.read == [2.0, 3.0, 4.0], g.read.inspect)
  T.inc_and_release(g)
  GC.start
  assert_true("and again after a garbage collection", g.read == [3.0, 4.0, 5.0], g.read.inspect)

  assert_true("a layout by value: 1 buffer, 4 bytes of push constants", T.create_pipeline(1, 4, 0, false))
  assert_true("the same, reporting instead of raising, zeroes the error", T.create_pipeline(1, 4, 0, true))
  assert_raise_message("a layout of 0 buffers -> ArgumentError", ArgumentError, "probe", "storage buffers") do
    T.create_pipeline(0, 4, 0, false)
  end
  # What a layout may ask for is the device's limit, so the tests read it.
  lim = T.limits
  assert_true("gpu_rt_context_limits reports at least what Vulkan guarantees",
              lim[:max_storage_buffers] >= 4 && lim[:max_uniform_buffers] >= 12 &&
              lim[:max_push_constant_size] >= 128 && lim[:max_uniform_buffer_size] >= 16384,
              lim.inspect)
  puts "limits: #{lim.inspect}"
  if lim[:max_storage_buffers] < 0xffffffff
    assert_raise_message("more storage buffers than the device has -> ArgumentError, also when reporting",
                         ArgumentError, "storage buffers", lim[:max_storage_buffers].to_s) do
      T.create_pipeline(lim[:max_storage_buffers] + 1, 4, 0, true)
    end
  end
  if lim[:max_push_constant_size] < 0xfffffffc
    assert_raise_message("more push constants than the device has -> ArgumentError", ArgumentError,
                         "push constants", lim[:max_push_constant_size].to_s) do
      T.create_pipeline(1, lim[:max_push_constant_size] + 4, 0, false)
    end
  end
  if lim[:max_uniform_buffers] < 0xffffffff
    assert_raise_message("more uniform buffers than the device has -> ArgumentError", ArgumentError,
                         "uniform buffers", lim[:max_uniform_buffers].to_s) do
      T.create_pipeline(1, 4, 0, false, lim[:max_uniform_buffers] + 1)
    end
  end
  assert_raise_message("push constants that are not whole words -> ArgumentError", ArgumentError,
                       "push constants", "multiple of 4") { T.create_pipeline(1, 6, 0, false) }
  assert_true("layouts the three fixed ones did not have: 4 buffers, 20 bytes, a uniform buffer",
              T.create_pipeline(4, 4, 0, false) && T.create_pipeline(1, 20, 0, false) &&
              T.create_pipeline(1, 4, 0, true, 1))
  assert_true("a layout with no push constants", T.ones(B.floats(300)).read == [1.0] * 300)
  assert_raise_message("SPIR-V that is not whole words -> GPU::CompileError naming the pipeline",
                       GPU::CompileError, "probe", "SPIR-V", "VkResult") { T.create_pipeline(1, 4, 13, false) }
  rep = T.create_pipeline(1, 4, 13, true)
  assert_true("the same, reported through error_out", rep.is_a?(Array) && rep[0].include?("SPIR-V") &&
              rep[1].is_a?(String) && rep[2] == 0, rep.inspect)
  assert_true("error_out carries the kind, and it is the class that was raised",
              T.error_class(rep[3]) == GPU::CompileError, rep.inspect)

  # -- errors --
  kinds = T.error_kinds
  { generic: GPU::Error, device: GPU::DeviceError, out_of_memory: GPU::OutOfMemoryError,
    unsupported: GPU::UnsupportedError, compile: GPU::CompileError, shape: GPU::ShapeError }.each do |k, c|
    assert_true("gpu_rt_error_class(#{k}) is #{c}", T.error_class(kinds[k]) == c,
                T.error_class(kinds[k]).inspect)
  end
  assert_true("an unknown kind is GPU::Error",
              T.error_class(kinds[:count]) == GPU::Error && T.error_class(-1) == GPU::Error)
  assert_raise_message("a gem raises GPU::ShapeError through gpu_rt_error_class", GPU::ShapeError,
                       "shape mismatch: 3 vs 4") { T.raise_error(kinds[:shape], 3, 4) }
  assert_raise("and rescue ArgumentError still catches it", ArgumentError) { T.raise_error(kinds[:shape], 3, 4) }
  assert_raise("a gem raises GPU::UnsupportedError, caught as GPU::Error", GPU::Error) do
    T.raise_error(kinds[:unsupported], 0, 0)
  end

  # A buffer no device can provide: 2**50 bytes is past any address space, and
  # small enough that no driver's size arithmetic wraps around. As a matrix,
  # because one dimension holds less than that, and as a uniform buffer,
  # because the core refuses a storage buffer past maxStorageBufferRange
  # before it asks the device: the description is a valid one, and it is the
  # device that refuses.
  assert_raise_message("a buffer the device cannot provide -> GPU::OutOfMemoryError",
                       GPU::OutOfMemoryError, "creating a buffer of #{1 << 50} bytes", "failed",
                       "VkResult -") do
    B.typed(f32, [1 << 20, 1 << 28], 0, -1, uniform)
  end
  assert_true("and the device works after it", B.floats(2).write([1, 2]).read == [1.0, 2.0])

  # No host memory for a buffer: mruby's own NoMemoryError, which it made when
  # the state opened. mruby 3.4.0 and 4.0.0 drop its message in their first
  # GC, and later versions keep it (README.md, "The Spinel form").
  # test/spinel/test/errors_test.rb prints the two alike, so which one it is
  # is checked here.
  GC.start
  message = begin
    T.fail_then_raise(T::GPU_CORE_NO_MEMORY, "the message of the core")
  rescue NoMemoryError => e
    e.message
  end
  own_message = newer_mruby ? "Out of memory" : "NoMemoryError"
  assert_true("GPU_CORE_NO_MEMORY raises mruby's own NoMemoryError, which reads #{own_message.inspect} after a GC",
              message == own_message, message.inspect)

  # -- a gem with a core --
  #
  # binding_test.c is written as the binding of a gem whose core creates its
  # buffers, and raises what that core reports with gpu_mrb_raise_last, from
  # gpu_runtime.h. A failure must come out as the class and the message that
  # gpu_rt_buffer_create raises for it: a description that is not right, a
  # storage buffer past the device's limit, and a buffer the device cannot
  # provide.
  def raised_by
    yield
    nil
  rescue => e
    [e.class, e.message]
  end
  [["3 bytes with no dtype", [3, 1], -> { B.with_usage(3, 1) }],
   ["usage 0", [16, 0], -> { B.with_usage(16, 0) }],
   ["unknown usage bits", [16, 6], -> { B.with_usage(16, 6) }],
   ["a size that disagrees with the shape", [12, 1, u8, [4]], -> { B.typed(u8, [4], 12) }],
   ["a storage buffer past the device's limit", [over, storage], -> { B.with_usage(over, storage) }],
   ["a buffer the device cannot provide", [0, uniform, f32, [1 << 20, 1 << 28]],
    -> { B.typed(f32, [1 << 20, 1 << 28], 0, -1, uniform) }],
  ].each do |what, args, by_rt|
    expected_raise = raised_by(&by_rt)
    got = raised_by { T.core_buffer(*args) }
    assert_true("gpu_mrb_raise_last in another gem's binding raises as gpu_rt_buffer_create: #{what}",
                !expected_raise.nil? && got == expected_raise, "#{got.inspect} vs #{expected_raise.inspect}")
  end
  c = T.core_buffer(0, 1, i32, [2, 3])
  assert_true("a buffer that another gem's core created is a Buffer like the others",
              T.buffer?(c) && c.dtype == i32 && c.shape == [2, 3] && c.bytesize == 24,
              [c.dtype, c.shape, c.bytesize].inspect)

  # -- dispatches that do not fit the pipeline --
  GPU.sync
  assert_raise_message("too few buffers -> ArgumentError naming the label", ArgumentError,
                       "my-op", "2 buffers", "binds 3") { T.axpy(a, b, 1.0, "my-op", 2) }
  assert_raise_message("a missing buffer -> ArgumentError naming the binding", ArgumentError,
                       "axpy", "binding 1") { T.axpy(a, nil, 1.0) }
  assert_raise_message("more push constants than the layout -> ArgumentError", ArgumentError,
                       "push constants") { T.axpy(a, b, 1.0, nil, 3, 12) }
  assert_raise_message("more workgroups than the device allows -> ArgumentError", ArgumentError,
                       "workgroups") { T.inc_groups(a, info[:max_workgroups] + 1) } if info[:max_workgroups] < 0xffffffff
  assert_true("a refused dispatch records nothing", T.pending == 0, "pending = #{T.pending}")
  assert_true("and leaves its inputs alone", a.read == [1.0, 2.0, 3.0, 4.0, 5.0], a.read.inspect)

  # -- a layout with four storage buffers, a uniform buffer and 32 bytes of push constants --
  GPU.sync
  x = B.floats(5).write([1, 2, 3, 4, 5])
  y = B.floats(5).write([10, 20, 30, 40, 50])
  zz = B.floats(5).write([100, 200, 300, 400, 500])
  w = B.with_usage(16, 2).write([1, 0.5, 0.25, 2])        # GPU_RT_BUFFER_UNIFORM
  # (x + y/2 + zz/4 + 2) * 2 + offsets[i % 4]
  o = T.blend(x, y, zz, w, 2.0, [0, 1000, 2000, 3000])
  assert_true("a dispatch with a uniform buffer is recorded like any other", T.pending == 1,
              "pending = #{T.pending}")
  assert_true("4 storage buffers, a uniform buffer and 32 bytes of push constants",
              o.read == [66.0, 1128.0, 2190.0, 3252.0, 314.0], o.read.inspect)
  o1 = T.blend(x, y, zz, w, 1.0, [0, 0, 0, 0])            # 33 64 95 126 157
  assert_true("the next dispatch is pending", T.pending == 1, "pending = #{T.pending}")
  w.write([0, 0, 1, 0])                                   # mapping a bound uniform buffer runs the batch
  assert_true("writing a uniform buffer waits for the dispatch that reads it", T.pending == 0,
              "pending = #{T.pending}")
  o2 = T.blend(x, y, zz, w, 1.0, [0, 0, 0, 0])            # zz
  assert_true("each dispatch saw the uniform buffer as it was when recorded",
              o1.read == [33.0, 64.0, 95.0, 126.0, 157.0] &&
              o2.read == [100.0, 200.0, 300.0, 400.0, 500.0], "#{o1.read.inspect} #{o2.read.inspect}")
  both = B.with_usage(16, 3).write([1, 1, 1, 0])          # storage and uniform
  assert_true("a buffer with both usages binds as either",
              T.blend(both, both, both, both, 1.0, [0, 0, 0, 0]).read == [3.0, 3.0, 3.0, 0.0])
  GPU.sync
  assert_raise_message("no uniform buffer for a layout that has one -> ArgumentError", ArgumentError,
                       "blend", "0 uniform buffers", "binds 1") { T.blend(x, y, zz, w, 1.0, [0, 0, 0, 0], 0) }
  assert_raise_message("a missing uniform buffer -> ArgumentError naming the binding", ArgumentError,
                       "binding 4") { T.blend(x, y, zz, nil, 1.0, [0, 0, 0, 0]) }
  assert_raise_message("a storage buffer as the uniform buffer -> ArgumentError", ArgumentError,
                       "binding 4", "GPU_RT_BUFFER_UNIFORM") { T.blend(x, y, zz, x, 1.0, [0, 0, 0, 0]) }
  assert_raise_message("a uniform buffer as a storage buffer -> ArgumentError", ArgumentError,
                       "binding 2", "GPU_RT_BUFFER_STORAGE") { T.blend(x, y, w, w, 1.0, [0, 0, 0, 0]) }
  assert_true("a refused dispatch with a uniform buffer records nothing", T.pending == 0)
  w.write([1, 0, 0, 1])                                   # acc + 1
  acc4 = B.floats(4).write([0, 0, 0, 0])
  600.times { acc4 = T.blend(acc4, acc4, acc4, w, 1.0, [0, 0, 0, 0]) }
  assert_true("600 chained dispatches of the wider layout, more than the descriptor pool holds",
              acc4.read == [600.0, 600.0, 600.0, 600.0], acc4.read.inspect)
  # A batch carries at most 4096 bytes of push constants (GPU_BATCH_PUSH_BYTES in
  # src/gpu_internal.h): Mesa V3DV writes outside its buffer beyond that, when the
  # shader indexes its push constants as blend does. 128 dispatches of blend's 32
  # bytes fill a batch, so the 129th starts a new one.
  GPU.sync
  acc4 = B.floats(4).write([0, 0, 0, 0])
  128.times { acc4 = T.blend(acc4, acc4, acc4, w, 1.0, [0, 0, 0, 0]) }
  assert_true("128 dispatches with 32 bytes of push constants wait in one batch",
              T.pending == 128, "pending = #{T.pending}")
  acc4 = T.blend(acc4, acc4, acc4, w, 1.0, [0, 0, 0, 0])
  assert_true("the 129th runs them first: a batch carries 4096 bytes of push constants",
              T.pending == 1, "pending = #{T.pending}")
  assert_true("and no dispatch is lost at that point", acc4.read == [129.0, 129.0, 129.0, 129.0],
              acc4.read.inspect)
  # The 8 bytes of axpy below, { n = 4, s = 1.0 }, are also how blend's 32 bytes start, and
  # the rest of blend's block is zero. V3DV ignores a block that repeats what it holds, so the
  # runtime pushes a block that grows twice (dispatch_pipeline). Without that, blend reads stale
  # offsets here on V3DV.
  s8 = B.floats(4).write([0, 0, 0, 0])
  one4 = B.floats(4).write([1, 1, 1, 1])
  3.times { s8 = T.axpy(s8, one4, 1.0) }                  # 8 bytes each
  126.times { acc4 = T.blend(acc4, acc4, acc4, w, 1.0, [0, 0, 0, 0]) }
  # Counted as V3DV places the blocks: 8 + 8 after the first, 126 * 32, and 32 more for the last.
  assert_true("blocks of 8 bytes, then of 32: 3 and 126 of them fit in one batch",
              T.pending == 129, "pending = #{T.pending}")
  acc4 = T.blend(acc4, acc4, acc4, w, 1.0, [0, 0, 0, 0])
  assert_true("and the next 32 bytes do not", T.pending == 1 && s8.read == [3.0, 3.0, 3.0, 3.0] &&
              acc4.read == [256.0, 256.0, 256.0, 256.0], "#{T.pending} #{acc4.read.inspect}")
  assert_true("the three-buffer layout still works next to it",
              T.axpy(x, y, 2.0).read == [12.0, 24.0, 36.0, 48.0, 60.0])

  # -- the pipeline cache --
  P = GPURuntimeTest::Pipeline
  GPU.sync
  T.inc(B.floats(1).write([0])).read       # the test gem's own inc pipeline exists: 1 buffer, 4 bytes
  count = T.pipeline_count
  p1 = P.inc(1, 4, "first")
  p2 = P.inc(1, 4, "second")
  assert_true("the same SPIR-V with the same layout is not compiled again",
              T.pipeline_count == count, "#{T.pipeline_count} pipelines, #{count} before")
  q1 = P.inc(1, 8)
  assert_true("the same SPIR-V with another push-constant size is another pipeline",
              T.pipeline_count == count + 1, "#{T.pipeline_count} pipelines, #{count} before")
  q2 = P.inc(2, 4)
  assert_true("and so it is with another number of buffers",
              T.pipeline_count == count + 2, "#{T.pipeline_count} pipelines, #{count} before")
  q3 = P.inc(1, 8)
  assert_true("each of them is found again", T.pipeline_count == count + 2,
              "#{T.pipeline_count} pipelines, #{count} before")
  assert_raise_message("each handle keeps its own label", ArgumentError, "second") do
    p2.inc(x, 8)
  end
  h = B.floats(3).write([1, 2, 3])
  p1.inc(h)
  p1.release
  p2.inc(h)
  assert_true("releasing one handle leaves the others of the same pipeline working",
              h.read == [3.0, 4.0, 5.0] && T.pipeline_count == count + 2, h.read.inspect)
  q1.release
  assert_true("a cached pipeline stays while a handle is left", T.pipeline_count == count + 2,
              "#{T.pipeline_count} pipelines")
  q3.inc(h)
  assert_true("and still runs", h.read == [4.0, 5.0, 6.0], h.read.inspect)
  q3.release
  assert_true("it goes with its last handle", T.pipeline_count == count + 1,
              "#{T.pipeline_count} pipelines")

  # Released while a recorded dispatch uses it, then asked for again before the batch has run.
  r1 = P.inc(1, 8)
  r1.inc(h)
  r1.release
  assert_true("a pipeline released with its dispatch pending no longer counts",
              T.pending == 1 && T.pipeline_count == count + 1, "#{T.pipeline_count} pipelines")
  r2 = P.inc(1, 8)
  assert_true("asked for again before the batch has run, it is taken back from the cache",
              T.pending == 1 && T.pipeline_count == count + 2, "#{T.pipeline_count} pipelines")
  assert_true("the pending dispatch runs", h.read == [5.0, 6.0, 7.0], h.read.inspect)
  r2.inc(h)
  assert_true("and the pipeline outlives that batch", h.read == [6.0, 7.0, 8.0] &&
              T.pipeline_count == count + 2, h.read.inspect)
  r2.inc(h)
  r2.release
  assert_true("released with a dispatch pending and not asked for again, it runs and is destroyed",
              h.read == [7.0, 8.0, 9.0] && T.pipeline_count == count + 1, h.read.inspect)
  q2.release
  p2.release
  assert_true("with every handle released, the count is back where it was",
              T.pipeline_count == count, "#{T.pipeline_count} pipelines, #{count} before")
  assert_true("the test gem's own handle to the shared pipeline still works",
              T.inc(h).read == [8.0, 9.0, 10.0], h.read.inspect)
  P.inc(1, 12)                             # never released: the GC frees it after the device is gone

  # -- many buffers come and go with a batch pending --
  acc = B.floats(4).write([0, 0, 0, 0])
  one = B.floats(4).write([1, 1, 1, 1])
  600.times { acc = T.axpy(acc, one, 1.0) }   # more dispatches than the descriptor pool holds
  assert_true("600 chained dispatches, their intermediates garbage-collected",
              acc.read == [600.0, 600.0, 600.0, 600.0], acc.read.inspect)

  # -- the profiler --
  GPU.sync
  src = B.floats(5).write([1, 2, 3, 4, 5])
  before = T.axpy(src, src, 1.0)                 # recorded before the profile
  tail = nil
  prof = GPU.profile do
    c = T.axpy(src, src, 2.0)                    # axpy
    d = T.axpy(c, src, 0.5, "half-plus")         # its own label
    T.inc(d)
    T.inc(d)
    d.read                                       # a wait for these 4, then a transfer of 20 bytes
    tail = B.floats(3).write([1, 2, 3])          # a transfer of 12 bytes
    T.inc(tail)
    GPU.sync                                     # a wait for 1
    T.inc(tail)                                  # still pending when the block ends
  end
  labels = prof.dispatches.map { |x| x[:label] }
  assert_true("a profile records each dispatch of its block with its label, and none from before",
              labels == ["axpy", "half-plus", "inc", "inc", "inc", "inc"], labels.inspect)
  assert_true("with the batch it ran in", prof.dispatches.map { |x| x[:batch] } == [0, 0, 0, 0, 1, 2],
              prof.dispatches.map { |x| x[:batch] }.inspect)
  assert_true("and the workgroups it was dispatched with",
              prof.dispatches.all? { |x| x[:groups] == [1, 1, 1] }, prof.dispatches.inspect)
  waits = prof.waits.map { |w| [w[:reason], w[:dispatches]] }
  assert_true("each wait says why the batch ran, and the block's last dispatches run at its end",
              waits == [[:buffer, 4], [:sync, 1], [:profile, 1]], waits.inspect)
  assert_true("so nothing is pending after the block", T.pending == 0, "pending = #{T.pending}")
  assert_true("the dispatch from before the block ran at its start, without being recorded",
              before.read == [2.0, 4.0, 6.0, 8.0, 10.0] && tail.read == [3.0, 4.0, 5.0], before.read.inspect)
  bytes = prof.transfers.map { |t| t[:bytes] }
  assert_true("each mapping is a transfer of the buffer's bytes", bytes == [20, 12], bytes.inspect)
  assert_true("every time is a Float that is not negative",
              (prof.dispatches + prof.waits + prof.transfers).all? { |x| x[:time_us].is_a?(Float) && x[:time_us] >= 0 },
              prof.dispatches.inspect)
  assert_true("each dispatch says which kind of time it has",
              prof.dispatches.all? { |x| x[:clock] == CLOCK }, prof.dispatches.map { |x| x[:clock] }.inspect)
  busy = prof.waits.map { |w| CLOCK == :gpu ? w[:gpu_us] : w[:time_us] }
  sums = (0...prof.waits.size).map do |i|
    prof.dispatches.select { |x| x[:batch] == i }.inject(0.0) { |t, x| t + x[:time_us] }
  end
  assert_true(CLOCK == :gpu ? "a batch's dispatch times add up to its time on the GPU"
                            : "a batch's dispatch times add up to its wait",
              busy.size == sums.size && (0...sums.size).all? { |i| busy[i] && near?(busy[i], sums[i]) },
              [busy, sums].inspect)
  if CLOCK == :gpu
    # A batch whose timestamps the profiler did not believe has no GPU time
    # (gpu_us: nil; README.md, "Two clocks"). That fails here, and must not
    # stop the tests that follow.
    assert_true("with timestamps, a batch's GPU time fits in the host's wait for it",
                prof.waits.all? { |w| w[:gpu_us] && w[:gpu_us] <= w[:time_us] + 0.01 }, prof.waits.inspect)
  end
  table = prof.table
  assert_true("the table lists each operation, the waits and the transfers",
              ["axpy", "half-plus", "inc", "buffer", "sync", "profile", "32"].all? { |w| table.include?(w) },
              table)
  puts table

  slices = check_trace("the trace is Chrome trace JSON", prof)
  if slices
    names = lambda { |cat| slices.select { |s| s["cat"] == cat }.map { |s| s["name"] } }
    assert_true("the trace has a slice for each dispatch, named by its label", names.call("dispatch") == labels,
                names.call("dispatch").inspect)
    wait_tids = slices.select { |s| s["cat"] == "wait" }.map { |s| s["tid"] }.uniq
    assert_true("and one for each wait, on a track of its own",
                names.call("wait") == ["wait (buffer)", "wait (sync)", "wait (profile)"] && wait_tids.size == 1 &&
                  slices.none? { |s| s["cat"] != "wait" && s["tid"] == wait_tids[0] },
                names.call("wait").inspect)
    assert_true("and one for each transfer, with its bytes",
                slices.select { |s| s["cat"] == "transfer" }.map { |s| s["args"]["bytes"] } == [20, 12])
    block = slices.find { |s| s["name"] == "GPU.profile" }
    gpu = slices.select { |s| s["cat"] == "dispatch" }
    assert_true("ts and dur are in microseconds: the block's slice lasts #time_us, and a dispatch's its time_us",
                block && near?(block["dur"], prof.time_us) &&
                  (0...gpu.size).all? { |i| near?(gpu[i]["dur"], prof.dispatches[i][:time_us]) },
                [block, prof.time_us].inspect)
    assert_true("the slices of each track nest or follow one another", slices_nest?(slices))
    assert_true("a batch's dispatches lie within the wait for it, or end with it",
                (0...prof.waits.size).all? do |i|
                  wt = slices.select { |s| s["cat"] == "wait" }[i]
                  gpu.select { |s| s["args"]["batch"] == i }.all? do |s|
                    s["ts"] + 0.0005 >= wt["ts"] && (CLOCK == :gpu || s["ts"] + s["dur"] <= wt["ts"] + wt["dur"] + 0.0005)
                  end
                end)
  end

  frozen = prof.dispatches.size
  T.inc(tail).read
  assert_true("a profile does not change after its block", prof.dispatches.size == frozen && prof.trace == prof.trace)
  T.inc(tail)
  T.inc(tail)
  quiet = GPU.profile {}
  assert_true("work recorded outside any block is not recorded, though it runs when a block starts",
              quiet.dispatches.empty? && quiet.waits.empty? && T.pending == 0, quiet.inspect)

  # Without timestamps: each batch's wait in equal shares.
  cpu = GPU.profile(timestamps: false) { T.inc(T.inc(T.inc(B.floats(4).write([0, 0, 0, 0])))).read }
  shares = cpu.dispatches.map { |x| x[:time_us] }
  assert_true("timestamps: false gives each dispatch an equal share of its batch's wait",
              cpu.clock == :cpu && cpu.dispatches.all? { |x| x[:clock] == :cpu } && shares.size == 3 &&
                shares.all? { |t| near?(t, shares[0]) } &&
                near?(shares.inject(0.0) { |a, t| a + t }, cpu.waits[0][:time_us]) &&
                cpu.waits[0][:gpu_us].nil?, [shares, cpu.waits].inspect)
  assert_true("and the table and the trace say so",
              cpu.table.include?("CPU-side time") && cpu.table.include?("timestamps: false") &&
                cpu.trace.include?("CPU-side time"))
  check_trace("the trace with CPU-side time is Chrome trace JSON too", cpu)

  # Out-of-range timestamps (such as KosmicKrisp writing 0 from the fifth
  # timestamp on) and invalid periods fall back to CPU-side time without
  # converting an out-of-range double to uint64_t.
  if CLOCK == :gpu
    GPU.sync
    d4 = B.floats(4).write([0, 0, 0, 0])
    profile_with_ts = lambda do |ts, period, bits = 64|
      T.profile_timestamps(ts, period, bits)
      begin
        GPU.profile { 4.times { T.inc(d4) }; d4.read }
      ensure
        T.profile_timestamps(nil)
      end
    end
    cpu_fallback = lambda do |p|
      wt = p.waits[0]
      p.waits.size == 1 && wt[:dispatches] == 4 && wt[:gpu_us].nil? &&
        p.dispatches.size == 4 && p.dispatches.all? { |x| x[:clock] == :cpu } &&
        near?(p.dispatches.inject(0.0) { |s, x| s + x[:time_us] }, wt[:time_us]) &&
        p.table.include?("no usable timestamps")
    end

    zero_last = profile_with_ts.call([1000, 1000, 1000, 1000, 0], 41.666668, 64)
    assert_true("a zero last timestamp (KosmicKrisp) falls back to CPU-side time",
                cpu_fallback.call(zero_last), [zero_last.waits, zero_last.dispatches].inspect)
    check_trace("the trace of a batch with a zero last timestamp is Chrome trace JSON", zero_last)

    exact_boundary = profile_with_ts.call([1000, 1000, 1000, 1000, 0], 1.0, 64)
    assert_true("a wrapped difference that rounds up to 2^64 falls back to CPU-side time",
                cpu_fallback.call(exact_boundary), [exact_boundary.waits, exact_boundary.dispatches].inspect)

    small_period = profile_with_ts.call([1000, 1000, 1000, 1000, 0], 0.01, 64)
    assert_true("a wrapped difference that fits in uint64_t but exceeds the wait falls back",
                cpu_fallback.call(small_period), [small_period.waits, small_period.dispatches].inspect)

    zero_middle = profile_with_ts.call([1000, 0, 1000, 1000, 1050], 41.666668, 64)
    assert_true("a zero middle timestamp falls back to CPU-side time",
                cpu_fallback.call(zero_middle), [zero_middle.waits, zero_middle.dispatches].inspect)

    [-1.0, 0.0, 0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0].each do |bad_period|
      bad_p = profile_with_ts.call([1000, 1000, 1000, 1000, 1100], bad_period, 64)
      assert_true("a timestamp period of #{bad_period} falls back to CPU-side time",
                  cpu_fallback.call(bad_p), [bad_p.waits, bad_p.dispatches].inspect)
    end

    valid_p = profile_with_ts.call([1000, 1250, 1500, 1750, 2000], 2.0, 64)
    assert_true("normal timestamps still use GPU time",
                valid_p.waits.size == 1 && valid_p.waits[0][:gpu_us] && near?(valid_p.waits[0][:gpu_us], 2.0) &&
                  valid_p.dispatches.all? { |x| x[:clock] == :gpu && near?(x[:time_us], 0.5) },
                [valid_p.waits, valid_p.dispatches].inspect)

    if 0xffffffff.is_a?(Integer) && 0xffffffff > 0
      wrap32 = profile_with_ts.call([0xffffff00, 0xffffff80, 0x00000000, 0x00000080, 0x00000100], 1.0, 32)
      assert_true("a single wrap-around of a 32-bit counter still uses GPU time",
                  wrap32.waits.size == 1 && wrap32.waits[0][:gpu_us] && near?(wrap32.waits[0][:gpu_us], 0.512) &&
                    wrap32.dispatches.all? { |x| x[:clock] == :gpu && near?(x[:time_us], 0.128) },
                  [wrap32.waits, wrap32.dispatches].inspect)
    end
  end

  # One profile over many batches.
  many = GPU.profile do
    acc = B.floats(4).write([0, 0, 0, 0])
    600.times { acc = T.axpy(acc, one, 1.0) }
    acc.read
  end
  mw = many.waits.map { |w| [w[:reason], w[:dispatches]] }
  assert_true("a profile spans every batch its block runs: a full descriptor pool ends two of them",
              mw == [[:descriptor_sets, 256], [:descriptor_sets, 256], [:buffer, 88]], mw.inspect)
  assert_true("and every one of the 600 dispatches has its batch and its time",
              many.dispatches.size == 600 && many.dispatches.all? { |x| x[:batch] && x[:time_us] } &&
                many.dispatches.map { |x| x[:batch] }.uniq == [0, 1, 2], many.dispatches.size.to_s)
  push = GPU.profile do
    acc4 = B.floats(4).write([0, 0, 0, 0])
    129.times { acc4 = T.blend(acc4, acc4, acc4, w, 1.0, [0, 0, 0, 0]) }
    acc4.read
  end
  pw = push.waits.map { |x| [x[:reason], x[:dispatches]] }
  assert_true("and a batch ended by its push-constant budget",
              pw == [[:push_constants, 128], [:buffer, 1]], pw.inspect)
  GPU.sync_mode = :eager
  eager = GPU.profile { T.inc(T.inc(B.floats(2).write([1, 2]))) }
  GPU.sync_mode = :deferred
  ew = eager.waits.map { |x| [x[:reason], x[:dispatches]] }
  assert_true("in :eager mode, each dispatch is a batch and a wait", ew == [[:eager, 1], [:eager, 1]], ew.inspect)

  # A profile inside another.
  inner = nil
  outer = GPU.profile do
    T.inc(tail).read
    inner = GPU.profile { T.axpy(x, y, 1.0).read }
    T.inc(tail).read
  end
  assert_true("a profile inside another records its own block",
              inner.dispatches.map { |x| [x[:label], x[:batch]] } == [["axpy", 0]], inner.dispatches.inspect)
  assert_true("and the outer one records all of its block, the inner one's included",
              outer.dispatches.map { |x| [x[:label], x[:batch]] } == [["inc", 0], ["axpy", 1], ["inc", 2]],
              outer.dispatches.inspect)

  # An exception with a dispatch pending.
  assert_raise_with("an exception in the block goes on, with a dispatch pending", ArgumentError, "stop") do
    GPU.profile { T.inc(tail); raise ArgumentError, "stop" }
  end
  assert_true("the profile has ended, and the dispatch still waits", !GPU.profiling? && T.pending == 1)
  after = GPU.profile { T.axpy(x, y, 1.0).read }
  assert_true("the next profile records only its own block",
              after.dispatches.map { |x| x[:label] } == ["axpy"], after.dispatches.inspect)
  assert_raise("a GPU::OutOfMemoryError from the device in the block keeps its class", GPU::OutOfMemoryError) do
    GPU.profile { B.typed(f32, [1 << 20, 1 << 28], 0, -1, uniform) }   # see "a buffer the device cannot provide"
  end
  assert_true("and the profile has ended", !GPU.profiling?)

  # -- profiler features (#10): source lines, fusion, benchmark, bandwidth, counters --
  GPU.sync
  fsrc = B.floats(64).write((0...64).to_a)
  f_prof = GPU.profile do
    f1 = T.axpy(fsrc, fsrc, 2.0)                  # line A
    f2 = T.axpy(f1, fsrc, 0.5, "half-plus")       # line B
    T.inc(f2)                                     # line C
    T.inc(f2)                                     # line D
    f2.read
  end
  f_disps = f_prof.dispatches
  assert_true("each dispatch records its Ruby file:line source",
              f_disps.size == 4 && f_disps.all? { |x|
                s = x[:source]
                s.is_a?(String) && s.include?("runtime_test.rb:") && s.split(":")[-1].to_i > 0
              }, f_disps.map { |x| x[:source] }.inspect)
  assert_true("consecutive dispatches on different lines record distinct line numbers",
              f_disps.map { |x| x[:source] }.uniq.size == 4,
              f_disps.map { |x| x[:source] }.inspect)
  assert_true("each dispatch records distinct bound buffer bytes",
              f_disps.map { |x| x[:bytes] } == [512, 768, 256, 256],
              f_disps.map { |x| x[:bytes] }.inspect)
  assert_true("fusion_suggestions detects the 4-dispatch element-wise chain on same-sized arrays",
              f_prof.fusion_suggestions.size == 1 &&
                f_prof.fusion_suggestions[0][:start] == 0 &&
                f_prof.fusion_suggestions[0][:count] == 4 &&
                f_prof.fusion_suggestions[0][:labels] == ["axpy", "half-plus", "inc", "inc"] &&
                f_prof.fusion_suggestions[0][:batch] == 0 &&
                f_prof.fusion_suggestions[0][:elements] == 64 &&
                f_prof.fusion_suggestions[0][:bytes] == 256 &&
                f_prof.fusion_suggestions[0][:source] == f_disps[0][:source],
              f_prof.fusion_suggestions.inspect)
  assert_true("table shows source, bytes, fusion suggestion and counter status",
              f_prof.table.include?("runtime_test.rb:") &&
                f_prof.table.include?("fusion suggestions (GPU.fuse)") &&
                f_prof.table.include?("64 elements") &&
                f_prof.table.include?("VK_KHR_performance_query") &&
                f_prof.to_s == f_prof.table,
              f_prof.table)
  f_doc = MiniJSON.parse(f_prof.trace)
  f_gpu_slices = f_doc["traceEvents"].select { |ev| ev["cat"] == "dispatch" }
  f_other = f_doc["otherData"]
  assert_true("trace dispatch args include source, bytes, bandwidth fields and fusion_group",
              f_gpu_slices.size == 4 &&
                f_gpu_slices.each_with_index.all? { |ev, i|
                  a_ = ev["args"]
                  a_["source"] == f_disps[i][:source] &&
                    a_["bytes"] == f_disps[i][:bytes] &&
                    a_.key?("bandwidth_gb_s") &&
                    a_.key?("bandwidth_ratio") &&
                    a_["fusion_group"] == 0
                },
              f_gpu_slices.inspect)
  assert_true("trace otherData includes fusion_suggestions, bandwidth and performance_counters",
              f_other.is_a?(Hash) &&
                f_other["fusion_suggestions"].is_a?(Array) &&
                f_other["fusion_suggestions"].size == 1 &&
                f_other["fusion_suggestions"][0]["count"] == 4 &&
                f_other.key?("measured_bandwidth_gb_s") &&
                f_other["measured_bandwidth_gb_s"].nil? &&
                f_other["performance_counters"].is_a?(Hash) &&
                f_other["performance_counters"]["extension"] == "VK_KHR_performance_query" &&
                f_other["performance_counters"]["sampling"] == false,
              f_other.inspect)

  # Non-fusible cases: different sizes, disjoint buffers, different batches, non-element-wise labels.
  f_other_sz = B.floats(32).write((0...32).to_a)
  f_disjoint = B.floats(64).write((0...64).to_a)
  no_fuse = GPU.profile do
    T.inc(fsrc)
    T.inc(f_disjoint)
    T.inc(f_other_sz)
    fsrc.read
    T.inc(fsrc)
    s1 = T.axpy(fsrc, fsrc, 1.0, "sum")
    u1 = T.axpy(s1, fsrc, 1.0, "fuse")
    T.axpy(u1, fsrc, 1.0, "fuse")
    u1.read
  end
  assert_true("fusion_suggestions skips mismatched sizes, disjoint buffers, batch splits and non-element-wise ops",
              no_fuse.fusion_suggestions.empty?, no_fuse.fusion_suggestions.inspect)

  # Bandwidth measurement and ratio reporting.
  bw = GPU.measure_bandwidth(bytes: 1 << 20, iterations: 3)
  assert_true("GPU.measure_bandwidth returns measured copy bandwidth and caches it",
              bw.is_a?(Hash) && bw[:bytes] == (1 << 20) && bw[:transferred_bytes] == (2 << 20) &&
                bw[:iterations] == 3 && bw[:time_us].is_a?(Float) && bw[:time_us] >= 0 &&
                (bw[:clock] == :gpu || bw[:clock] == :cpu) &&
                (bw[:time_us] == 0.0 ? bw[:bandwidth_gb_s].nil? : bw[:bandwidth_gb_s] > 0.0) &&
                GPU.measured_bandwidth == bw[:bandwidth_gb_s],
              bw.inspect)
  bw_cpu = GPU.measure_bandwidth(bytes: 1 << 20, iterations: 2, timestamps: false)
  assert_true("GPU.measure_bandwidth(timestamps: false) uses CPU wall time",
              bw_cpu[:clock] == :cpu && bw_cpu[:time_us] >= 0 &&
                GPU.measured_bandwidth == bw_cpu[:bandwidth_gb_s],
              bw_cpu.inspect)
  bw_prof = GPU.profile(bandwidth: true) { T.inc(fsrc).read }
  bw_d = bw_prof.dispatches[0]
  assert_true("profile snapshots measured bandwidth and computes ratio against it",
              bw_prof.measured_bandwidth == GPU.measured_bandwidth &&
                (GPU.measured_bandwidth.nil? || bw_d[:time_us] == 0.0 ||
                  (bw_d[:bandwidth_gb_s] > 0.0 && bw_d[:bandwidth_ratio] > 0.0)) &&
                bw_prof.table.include?("GB/s (measured copy"),
              [bw_prof.measured_bandwidth, bw_d].inspect)
  bw_other = MiniJSON.parse(bw_prof.trace)["otherData"]
  assert_true("trace records measured_bandwidth_gb_s once measured",
              GPU.measured_bandwidth.nil? ||
                (bw_other["measured_bandwidth_gb_s"].is_a?(Float) &&
                  bw_other["measured_bandwidth_gb_s"] > 0.0 &&
                  (bw_other["measured_bandwidth_clock"] == "gpu" || bw_other["measured_bandwidth_clock"] == "cpu")),
              bw_other.inspect)

  # GPU.benchmark with real GPU dispatches.
  b_in = B.floats(1024).write(Array.new(1024, 1.0))
  bench = GPU.benchmark(n: 5, warmup: 2) { T.inc(T.axpy(b_in, b_in, 2.0)).read }
  assert_true("GPU.benchmark measures CPU mean/spread and GPU time when timestamps are available",
              bench.is_a?(Hash) && bench[:n] == 5 && bench[:warmup] == 2 &&
                bench[:cpu][:samples] == 5 && bench[:cpu][:times_us].size == 5 &&
                bench[:cpu][:mean_us] >= 0.0 && bench[:cpu][:stddev_us] >= 0.0 &&
                bench[:cpu][:min_us] <= bench[:cpu][:median_us] &&
                bench[:cpu][:median_us] <= bench[:cpu][:max_us] &&
                (CLOCK == :gpu ? (bench[:clock] == :gpu && bench[:gpu].is_a?(Hash) &&
                                  bench[:gpu][:samples] == 5 &&
                                  bench[:gpu][:min_us] <= bench[:gpu][:median_us] &&
                                  bench[:gpu][:median_us] <= bench[:gpu][:max_us])
                               : (bench[:clock] == :cpu && bench[:gpu].nil?)) &&
                bench.to_s.include?("GPU.benchmark on") && bench.to_s.include?("CPU:"),
              bench.inspect)
  puts bench.to_s
  bench_cpu = GPU.benchmark(n: 3, warmup: 0, timestamps: false) { T.inc(b_in).read }
  assert_true("GPU.benchmark(timestamps: false) reports nil GPU time and :cpu clock",
              bench_cpu[:clock] == :cpu && bench_cpu[:gpu].nil? && bench_cpu[:cpu][:samples] == 3,
              bench_cpu.inspect)
  assert_raise_with("exception inside GPU.benchmark propagates and clears profiling?", RuntimeError, "bench-boom") do
    GPU.benchmark(n: 3, warmup: 0) { raise "bench-boom" }
  end
  assert_true("GPU.profiling? is false after GPU.benchmark raises", !GPU.profiling?)
  assert_true("table counts distinct extra source lines accurately",
              f_prof.table.include?("inc") && !f_prof.table.include?("(+2)"))

  # -- profiler #46: roofline classification & HTML report --
  assert_true("before bandwidth measurement, roofline is unavailable and dispatch bottlenecks are nil",
              f_prof.roofline[:available] == false &&
                f_prof.dispatches.all? { |x| x[:bottleneck].nil? && x[:hint].nil? },
              f_prof.roofline.inspect)
  # After GPU.measure_bandwidth above, bw_prof has roofline classification enabled.
  bw_rf = bw_prof.roofline
  assert_true("after bandwidth measurement, roofline classifies dispatches with hints",
              bw_rf[:available] == true &&
                bw_rf[:measured_bandwidth_gb_s] == GPU.measured_bandwidth &&
                (bw_rf[:summary][:memory_bound] + bw_rf[:summary][:launch_bound] +
                  bw_rf[:summary][:compute_bound] + bw_rf[:summary][:unclassified]) == bw_prof.dispatches.size &&
                bw_rf[:operations].size == 1 &&
                bw_prof.table.include?("roofline classification"),
              bw_rf.inspect)

  if CLOCK == :gpu && GPU.measured_bandwidth && GPU.measured_bandwidth > 0.0
    # Deterministic roofline classification across all three classes using synthetic timestamps.
    # For a dispatch of `bytes` bytes taking `ns` ns, bw = bytes / ns (SI GB/s), ratio = bw / peak.
    # Use 9216 floats (36 KiB -> axpy(big, big) binds 2 distinct = 72 KiB > 64 KiB launch threshold)
    # so even on slow software runners (peak ~1 GB/s) the synthetic batch span stays under 1 ms.
    peak = GPU.measured_bandwidth
    big_buf = B.floats(9216).write(Array.new(9216, 1.0))      # 36 KiB -> 72 KiB total > 64 KiB
    small_buf = B.floats(16).write(Array.new(16, 1.0))       # 64 B -> inc(small) binds 64 B
    big_bytes = 73728.0
    # Desired durations (ns):
    #   d0 (big, memory_bound): ratio = 0.80 -> ns = big_bytes / (0.80 * peak)
    #   d1 (big, compute_bound): ratio = 0.20 -> ns = max(30_000, big_bytes / (0.20 * peak))
    #   d2 (small, launch_bound): 64 B, 50 us -> ratio tiny, bytes <= 64 KiB
    ns_mem  = [50, (big_bytes / (0.80 * peak)).to_i].max
    ns_comp = [30000, (big_bytes / (0.20 * peak)).to_i].max
    ns_lnch = 50000
    if ns_mem + ns_comp + ns_lnch > 850000
      # Keep total under 850 us (< 1 ms base margin in max_span = 2*window + 1ms) while keeping
      # ratio = 0.30 < 0.50 (:compute_bound).
      ns_comp = [30000, (big_bytes / (0.30 * peak)).to_i].max
    end
    ts_vec = [1000, 1000 + ns_mem, 1000 + ns_mem + ns_comp, 1000 + ns_mem + ns_comp + ns_lnch]
    T.profile_timestamps(ts_vec, 1.0, 64)
    rf_prof = begin
      GPU.profile do
        T.axpy(big_buf, big_buf, 1.0, "mem_op")
        T.axpy(big_buf, big_buf, 1.0, "comp_op")
        T.inc(small_buf)
        big_buf.read
        small_buf.read
      end
    ensure
      T.profile_timestamps(nil)
    end
    if rf_prof.waits[0][:gpu_us]
      bns = rf_prof.dispatches.map { |d| d[:bottleneck] }
      hints = rf_prof.dispatches.map { |d| d[:hint] }
      assert_true("roofline classifies memory_bound, compute_bound, and launch_bound dispatches",
                  bns == [:memory_bound, :compute_bound, :launch_bound] &&
                    hints.all? { |h_| h_.is_a?(String) && !h_.empty? } &&
                    rf_prof.roofline[:summary] == { memory_bound: 1, launch_bound: 1, compute_bound: 1, unclassified: 0 },
                  [bns, rf_prof.roofline].inspect)
    end
    big_buf = small_buf = rf_prof = nil
  end

  # HTML report with fusion suggestions, special characters escaping, and embedded JSON validation.
  esc_label = "op</script><b>&\"'"
  html_prof = GPU.profile(bandwidth: true) do
    hb1 = T.axpy(fsrc, fsrc, 2.0, esc_label)
    hb2 = T.axpy(hb1, fsrc, 0.5, "half-plus")
    T.inc(hb2)
    hb2.read
  end
  rep_html = html_prof.html
  assert_true("HTML report escapes special characters and </script> safely",
              rep_html.include?("&lt;b&gt;&amp;&quot;&#39;") &&
                !rep_html.include?("op</script>") &&
                rep_html.include?("op<\\/script>") &&
                rep_html.include?("Fusion Group #0") &&
                rep_html.include?("runtime_test.rb:") &&
                !rep_html.include?("<script src") && !rep_html.include?("<link ") &&
                !rep_html.include?("https://"))
  j_start = rep_html.index(html_json_marker)
  j_end = j_start ? rep_html.index("</script>", j_start + html_json_marker.size) : nil
  parsed_html_json = j_end ? MiniJSON.parse(rep_html[(j_start + html_json_marker.size)...j_end]) : nil
  assert_true("HTML report embedded JSON parses cleanly and contains dispatches and memory timeline",
              parsed_html_json.is_a?(Hash) &&
                parsed_html_json["dispatches"].size == 3 &&
                parsed_html_json["dispatches"][0]["label"] == 'op<\/script><b>&\"' + "'" &&
                parsed_html_json["memory"].size >= 2,
              parsed_html_json ? parsed_html_json["dispatches"].inspect : "parse failed")
  if Object.const_defined?(:File)
    hp = File.join(File.dirname(__FILE__), "rich_report_test.html")
    jp = File.join(File.dirname(__FILE__), "rich_snapshot_test.json")
    begin
      assert_true("#write_html saves the rich report identically to #html",
                  html_prof.write_html(hp) == hp && File.read(hp) == rep_html)
      assert_true("#write_json and load_json round-trip a rich profile with special characters and roofline",
                  html_prof.write_json(jp) == jp && begin
                    rt = GPU::Profile.load_json(jp)
                    rt.dispatches.size == html_prof.dispatches.size &&
                      rt.dispatches[0][:label] == esc_label &&
                      rt.dispatches[0][:source] == html_prof.dispatches[0][:source] &&
                      rt.dispatches[0][:bytes] == html_prof.dispatches[0][:bytes] &&
                      rt.dispatches[0][:bottleneck] == html_prof.dispatches[0][:bottleneck] &&
                      rt.fusion_suggestions.size == html_prof.fusion_suggestions.size &&
                      rt.waits.size == html_prof.waits.size &&
                      rt.transfers.size == html_prof.transfers.size &&
                      rt.roofline[:summary] == html_prof.roofline[:summary] &&
                      rt.html.include?("Fusion Group #0") &&
                      GPU::Profile.diff(html_prof, rt)[:summary][:dispatches][:delta] == 0
                  end)
    ensure
      File.delete(hp) rescue nil
      File.delete(jp) rescue nil
    end
  end
  html_prof = nil

  # -- memory and the GC --
  #
  # No test machine runs out of device memory the way a Raspberry Pi 5 does,
  # so GPU.memory_limit stands in for the device: past it, creating a buffer
  # fails as vkAllocateMemory would, and the runtime does what it does then.
  #
  # The tests that count the runtime's GCs need buffers that stay until the
  # runtime frees them. After GC.start, mruby runs no GC of its own for a
  # while, so that holds in a normal build, with only_the_runtime_collects up
  # to the last section. In a build with MRB_GC_STRESS,
  # mruby runs a full GC at every allocation and frees them first, and with
  # GPU_CORE_GC_STRESS=1 the core collects before every creation of a buffer:
  # `lazy` is then false, and those tests only check that nothing fails and
  # nothing in use is lost. What the switch's collection frees goes to the
  # device, not to the pool (README.md, "Memory and the GC"), so the tests of
  # the pool ask T.gc_stress? where that changes what they count.
  n = 1 << 16                                   # floats in one buffer: 256 KiB
  seq = (0...8).to_a
  fill = lambda { |b| b.write(Array.new(n, 0.0)); b }
  only_the_runtime_collects.call(true)
  GPU.gc_threshold = 0
  GC.start
  T.sync
  count0 = GPU.memory[:buffers]
  3.times { B.floats(8) }
  200.times { Object.new }
  lazy = GPU.memory[:buffers] >= count0 + 2
  puts "NOTE  a GC frees buffers at once here (GPU_CORE_GC_STRESS=1, or MRB_GC_STRESS): the counts of the runtime's GCs are not tested" unless lazy
  core_stress = T.gc_stress?
  # What one buffer of n floats counts for. The most of three: a GC of
  # mruby's that frees something else in between makes it look smaller.
  kept = []
  per = (0...3).map do
    before = GPU.memory[:bytes]
    kept << B.floats(n)
    GPU.memory[:bytes] - before
  end.max
  assert_true("a buffer counts in GPU.memory", per >= n * 4 && GPU.memory[:buffers] >= 3, "#{per} bytes")
  kept = nil
  # What the buffers hold when only those in use are left.
  settle = lambda do
    GC.start
    T.sync
    GC.start
    GPU.memory[:bytes]
  end

  # A buffer that nothing holds, and then a new one of its size: with the
  # stress switch, the collection before the new one frees the old one, and
  # the core must not hand the old struct or the old device buffer to the
  # new one (test/spinel/test/dangling_test.rb runs the same in Spinel).
  # Without the switch the old one is alive throughout. GPU.gc_threshold is
  # 0 here, and there is no limit: no GC of the core's runs in between.
  # In a build with MRB_GC_STRESS, mruby's own GC runs when the new buffer is
  # reported to it (mruby 4.1). It frees the old one like any other buffer, to
  # the pool, and the new one may then be made of it.
  GPU.pool_limit = 0                            # an empty pool that takes what is freed
  GPU.pool_limit = nil
  own_struct, own_memory, reads_old, freed = T.dangling
  freed_by_mruby = freed && !lazy && !core_stress
  assert_true("a new buffer has a struct and a device buffer of its own, and the handle of a freed one does not read as it",
              freed_by_mruby || (own_struct && own_memory && reads_old),
              [own_struct, own_memory, reads_old, freed].inspect)
  assert_true("with GPU_CORE_GC_STRESS=1, the collection before the new buffer freed the old one",
              !core_stress || freed)

  # The retry: unreachable buffers are freed when the limit is reached.
  base = settle.call
  GPU.memory_limit = base + 8 * per
  m0 = GPU.memory
  assert_true("setting the limit empties the pool", m0[:pool_buffers] == 0 && m0[:pool_bytes] == 0, m0.inspect)
  most = 0
  50.times do
    B.floats(n)
    m = GPU.memory
    most = m[:bytes] + m[:pool_bytes] if m[:bytes] + m[:pool_bytes] > most
  end
  m1 = GPU.memory
  assert_true("50 buffers that nothing keeps fit in a limit of 8: the runtime runs the GC and tries again",
              !lazy || m1[:gc_retries] > m0[:gc_retries], "#{m0.inspect} -> #{m1.inspect}")
  assert_true("each of those GCs is counted once", m1[:gc_runs] - m0[:gc_runs] == m1[:gc_retries] - m0[:gc_retries])
  assert_true("and the buffers never held more than the limit, with those in the pool",
              most <= base + 8 * per, "#{most} > #{base + 8 * per}")
  if core_stress
    # The switch's collection frees each buffer before the next is created,
    # and gives it to the device: the limit is never reached, and nothing
    # enters the pool.
    assert_true("with GPU_CORE_GC_STRESS=1 the collection before each creation frees the last buffer, and the device takes it back, not the pool",
                m1[:pool_hits] == m0[:pool_hits], "#{m1[:pool_hits] - m0[:pool_hits]} from the pool")
  else
    assert_true("the buffers that those GCs freed were used again, so the device created 8 of the 50",
                m1[:pool_hits] > m0[:pool_hits] &&
                (!lazy || m1[:pool_hits] - m0[:pool_hits] == 42), "#{m1[:pool_hits] - m0[:pool_hits]} from the pool")
  end

  # Buffers in use are not freed, and their contents stay.
  kept = (0...4).map { |i| B.floats(8).write(seq.map { |v| v + i }) }
  r0 = GPU.memory[:gc_retries]
  50.times { B.floats(n) }
  assert_true("the GC ran again", !lazy || GPU.memory[:gc_retries] > r0)
  assert_true("and buffers that are still in use keep their contents",
              (0...4).all? { |i| kept[i].read == seq.map { |v| (v + i).to_f } })
  kept = nil

  # Freed buffers that a recorded dispatch uses are released by running the batch.
  settle.call
  r0 = GPU.memory[:gc_retries]
  live = T.inc(B.floats(8).write(seq))
  20.times { T.inc(B.floats(n)) }
  assert_true("the batch ran when the freed buffers it used were needed back",
              (!lazy || GPU.memory[:gc_retries] > r0) && T.pending < 21, "pending #{T.pending}")
  assert_true("and a buffer of that batch that is still in use has its result",
              live.read == seq.map { |v| v + 1.0 })
  prof = GPU.profile { 20.times { T.inc(B.floats(n)) } }
  assert_true("GPU.profile shows that wait with the reason :memory",
              prof.waits.any? { |w| w[:reason] == :memory } && prof.table.include?("memory"),
              prof.waits.map { |w| w[:reason] }.inspect)
  check_trace("the trace with a :memory wait", prof)
  live = prof = nil

  # A caller's own buffers survive a GC inside gpu_rt_buffer_create.
  [true, false].each do |wrap_first|
    GPU.memory_limit = settle.call + 3 * per
    2.times { B.floats(n) }
    r0 = GPU.memory[:gc_retries]
    pair = B.pair(n, wrap_first)
    assert_true("a buffer #{wrap_first ? 'wrapped' : 'not yet wrapped'} in the same C call survives the GC that the next creation starts",
                (!lazy || GPU.memory[:gc_retries] == r0 + 1) && pair[0].read[0, 8] == seq.map { |v| v.to_f } && pair[1].count == n,
                "retries #{GPU.memory[:gc_retries] - r0}")
    pair = nil
  end

  # When the buffers in use fill the limit, the error is raised, after one GC.
  base = settle.call
  GPU.memory_limit = base + 8 * per
  kept = []
  8.times { kept << B.floats(n) }
  m0 = GPU.memory
  assert_raise_message("a buffer that does not fit after the GC either raises GPU::OutOfMemoryError",
                       GPU::OutOfMemoryError, "creating a buffer of #{n * 4} bytes", "GPU.memory_limit is #{base + 8 * per} bytes",
                       "bytes are in use by") { B.floats(n) }
  m1 = GPU.memory
  assert_true("after exactly one GC", m1[:gc_retries] == m0[:gc_retries] + 1, "#{m0.inspect} -> #{m1.inspect}")
  assert_true("the buffers in use are all still there",
              kept.all? { |b| b.count == n } && m1[:bytes] >= 8 * per && m1[:buffers] >= 8, m1.inspect)
  kept.clear
  assert_true("and once they are dropped, the next buffer fits without GC.start", B.floats(n).count == n)
  assert_raise("a buffer larger than the limit is refused", GPU::OutOfMemoryError) { B.floats(16 * n) }

  # While the GC is disabled the runtime starts none, and counts none.
  base = settle.call
  GPU.memory_limit = base + 4 * per
  m0 = GPU.memory
  GC.disable
  raised = begin
    10.times { B.floats(n) }
    false
  rescue GPU::OutOfMemoryError
    true
  end
  m1 = GPU.memory
  GC.enable
  assert_true("with GC.disable, unreachable buffers fill the limit and the error is raised", raised)
  assert_true("and no GC is counted, because none ran",
              m1[:gc_runs] == m0[:gc_runs] && m1[:gc_retries] == m0[:gc_retries], "#{m0.inspect} -> #{m1.inspect}")
  assert_true("after GC.enable the next buffer fits again", B.floats(n).count == n)
  GPU.memory_limit = nil

  # The early GC: no limit and no failure, only the threshold.
  base = settle.call
  GPU.gc_threshold = 4 * per
  m0 = GPU.memory
  most = 0
  kept = (0...4).map { |i| B.floats(8).write(seq.map { |v| v * 2 + i }) }
  small = GPU.memory[:bytes] - base
  40.times do
    B.floats(n)
    most = GPU.memory[:bytes] if GPU.memory[:bytes] > most
  end
  m1 = GPU.memory
  assert_true("with a gc_threshold of 4 buffers, 40 buffers that nothing keeps start the GC several times",
              !lazy || m1[:gc_runs] - m0[:gc_runs] >= 5, "#{m1[:gc_runs] - m0[:gc_runs]} GCs")
  assert_true("no allocation failed", m1[:gc_retries] == m0[:gc_retries])
  assert_true("the buffers never grew by more than the threshold",
              most <= base + small + 4 * per, "#{most - base} > #{small + 4 * per}")
  assert_true("and buffers in use keep their contents",
              (0...4).all? { |i| kept[i].read == seq.map { |v| (v * 2 + i).to_f } })
  kept = nil
  settle.call
  r0 = GPU.memory[:gc_runs]
  prof = GPU.profile { 12.times { T.inc(B.floats(n)) } }
  assert_true("an early GC runs the batch too, when the freed buffers that wait for it hold a threshold's worth",
              !lazy || (GPU.memory[:gc_runs] > r0 && prof.waits.any? { |w| w[:reason] == :memory }),
              prof.waits.map { |w| w[:reason] }.inspect)
  prof = nil
  settle.call
  r0 = GPU.memory[:gc_runs]
  kept = (0...40).map { fill.call(B.floats(n)) }
  runs = GPU.memory[:gc_runs] - r0
  assert_true("buffers that are all kept start a GC each time they have grown by the threshold, and stay",
              (!lazy || runs >= 5) && runs <= 10 && kept.all? { |b| b.read[n - 1] == 0.0 }, "#{runs} GCs")
  kept = nil

  # Buffers that are large next to the threshold: the step grows to four of
  # them, so not every creation starts a GC, and a batch is not cut short for
  # the few temporaries in it.
  settle.call
  GPU.gc_threshold = per                      # one buffer
  x4 = B.floats(n).write(Array.new(n, 1.0))
  r0 = GPU.memory[:gc_runs]
  most = 0
  last = nil
  prof = GPU.profile do
    20.times do
      last = T.axpy(T.axpy(T.axpy(T.axpy(x4, x4, 1.0), x4, 1.0), x4, 1.0), x4, 1.0)   # four temporaries, one batch
      most = GPU.memory[:bytes] if GPU.memory[:bytes] > most
      last.read
    end
  end
  runs = GPU.memory[:gc_runs] - r0
  assert_true("with buffers as large as the threshold, at most one creation in four starts a GC",
              runs <= 20 && (!lazy || runs >= 10), "#{runs} GCs for 80 creations")
  assert_true("no batch is cut short: 20 waits of 4 dispatches, none for :memory",
              prof.waits.map { |w| [w[:reason], w[:dispatches]] } == [[:buffer, 4]] * 20,
              prof.waits.map { |w| [w[:reason], w[:dispatches]] }.inspect)
  assert_true("the buffers stay within a few of them", most <= settle.call + 12 * per, "#{most} bytes")
  assert_true("and the results are right", last.read[n - 1] == 5.0, last.read[n - 1].inspect)
  x4 = last = prof = nil

  GPU.gc_threshold = 0
  settle.call
  r0 = GPU.memory[:gc_runs]
  40.times { B.floats(n) }
  assert_true("with gc_threshold 0 the runtime starts no GC while memory lasts", GPU.memory[:gc_runs] == r0)

  # -- the pool --
  #
  # A freed buffer waits in the pool, and the next buffer of its size and
  # usage takes it. The early GC is still off here, so only GC.start frees.
  empty_pool = lambda do
    settle.call
    GPU.pool_limit = 0
    GPU.pool_limit = nil
  end
  empty_pool.call
  assert_true("GPU.pool_limit = 0 empties the pool", GPU.memory[:pool_buffers] == 0 && GPU.memory[:pool_bytes] == 0)
  mark = seq.map { |v| v + 0.5 }
  m0 = GPU.memory
  1.times { B.floats(n).write(mark + Array.new(n - 8, 0.0)) }
  settle.call
  m1 = GPU.memory
  assert_true("a freed buffer waits in the pool, and no longer counts in :bytes",
              m1[:pool_buffers] == 1 && m1[:pool_bytes] == per && m1[:bytes] == m0[:bytes] && m1[:buffers] == m0[:buffers],
              "#{m0.inspect} -> #{m1.inspect}")
  other = B.floats(n / 2)
  uniform = B.with_usage(n * 4, 2)
  m2 = GPU.memory
  assert_true("a buffer of another size, or of another usage, does not take it",
              m2[:pool_buffers] == 1 && m2[:pool_hits] == m1[:pool_hits] && m2[:pool_misses] == m1[:pool_misses] + 2,
              "#{m1.inspect} -> #{m2.inspect}")
  again = B.floats(n)
  m3 = GPU.memory
  assert_true("a buffer of its size and usage takes it: a hit, and the device creates nothing",
              m3[:pool_buffers] == 0 && m3[:pool_bytes] == 0 && m3[:pool_hits] == m2[:pool_hits] + 1 &&
              m3[:pool_misses] == m2[:pool_misses] && m3[:bytes] == m2[:bytes] + per && m3[:buffers] == m2[:buffers] + 1 &&
              m3[:peak_bytes] == m2[:peak_bytes], "#{m2.inspect} -> #{m3.inspect}")
  assert_true("it is the same memory: its contents are what the last owner left",
              again.read[0, 8] == mark, again.read[0, 8].inspect)
  assert_true("and it works as a new buffer does", T.inc(again.write(Array.new(n, 2.0))).read[n - 1] == 3.0)
  other = uniform = again = nil

  # A buffer that a recorded dispatch uses is not handed out while the
  # batch is only recorded: it goes to the pool after the batch has run.
  empty_pool.call
  x1 = B.floats(n).write(Array.new(n, 1.0))
  wrong = []
  recorded = 0
  after_batch = 0
  8.times do |round|
    y = nil
    1.times do
      t = T.axpy(x1, x1, 1.0)                  # t = 2, recorded
      y = T.axpy(t, x1, 1.0)                   # y = t + 1 = 3, recorded; it reads t
    end
    GC.start                                   # t is garbage now, and the batch has not run
    recorded += 1 if T.pending == 2
    z = B.floats(n).write(Array.new(n, 100.0)) # the same size as t, written by the host at once
    yv = y.read                                # runs the batch
    zv = z.read
    wrong << round unless yv[0] == 3.0 && yv[n - 1] == 3.0 && zv[0] == 100.0 && zv[n - 1] == 100.0
    h0 = GPU.memory[:pool_hits]
    w = B.floats(n)                            # now t waits in the pool
    after_batch += 1 if GPU.memory[:pool_hits] == h0 + 1
    y = z = w = nil
  end
  assert_true("a buffer of the size of one that recorded work still uses does not get its memory",
              wrong.empty? && recorded == 8, "wrong rounds #{wrong.inspect}, #{recorded} of 8 batches were still recorded")
  assert_true("and after the batch has run, the next buffer of that size does", after_batch == 8, "#{after_batch} of 8")
  x1 = nil

  # A buffer left mapped by a function that raised can be mapped by its next owner.
  empty_pool.call
  1.times do
    left = B.floats(n)
    begin
      left.map_and_raise
    rescue RuntimeError
    end
  end
  settle.call
  h0 = GPU.memory[:pool_hits]
  again = B.floats(n)
  assert_true("a buffer that was freed while mapped is used again, and maps",
              GPU.memory[:pool_hits] == h0 + 1 && again.write(Array.new(n, 4.0)).read[n - 1] == 4.0)
  again = nil

  # The limit: a freed buffer that does not fit in the pool is given back
  # to the device.
  empty_pool.call
  GPU.pool_limit = 4 * per
  kept = (0...12).map { B.floats(n) }
  kept = nil
  settle.call
  assert_true("of 12 freed buffers, 4 wait in a pool whose limit is 4",
              GPU.memory[:pool_buffers] == 4 && GPU.memory[:pool_bytes] == 4 * per, GPU.memory.inspect)
  GPU.pool_limit = per
  assert_true("a lower limit gives the rest back at once", GPU.memory[:pool_buffers] == 1, GPU.memory.inspect)
  GPU.pool_limit = per - 4
  assert_true("also the last one", GPU.memory[:pool_buffers] == 0, GPU.memory.inspect)
  1.times { B.floats(n) }
  settle.call
  assert_true("a buffer larger than the limit does not wait in the pool", GPU.memory[:pool_buffers] == 0, GPU.memory.inspect)
  GPU.pool_limit = 0
  h0 = GPU.memory[:pool_hits]
  3.times { 1.times { B.floats(n) }; settle.call }
  assert_true("with GPU.pool_limit = 0 no buffer waits and none is used again",
              GPU.memory[:pool_buffers] == 0 && GPU.memory[:pool_hits] == h0, GPU.memory.inspect)
  GPU.pool_limit = nil

  # Buffers of several sizes: the oldest are given back first.
  empty_pool.call
  [n, 2 * n, n + 1].each do |count|            # put in this order
    1.times { B.floats(count) }
    settle.call
  end
  m0 = GPU.memory
  GPU.pool_limit = m0[:pool_bytes] - 4          # one buffer too many
  m1 = GPU.memory
  first = B.floats(n)
  m2 = GPU.memory
  second = B.floats(2 * n)
  third = B.floats(n + 1)
  m3 = GPU.memory
  assert_true("when the limit is lowered, the buffer that was put first is given back, whatever its size",
              m0[:pool_buffers] == 3 && m1[:pool_buffers] == 2 &&
              m2[:pool_hits] == m1[:pool_hits] && m2[:pool_misses] == m1[:pool_misses] + 1 &&
              m3[:pool_hits] == m2[:pool_hits] + 2 && m3[:pool_buffers] == 0,
              "#{m0.inspect} -> #{m1.inspect} -> #{m2.inspect} -> #{m3.inspect}")
  first = second = third = nil
  GPU.pool_limit = nil

  # Many small buffers. Each counts at least 4096 bytes against the limit,
  # and the pool keeps at most 4096 buffers.
  empty_pool.call
  GPU.pool_limit = 3 * 4096
  1.times { (0...5).map { B.floats(1) } }
  settle.call
  m = GPU.memory
  assert_true("a buffer of 4 bytes counts 4096 bytes against the limit",
              m[:pool_buffers] == 3 && m[:pool_bytes] <= 3 * 4096, m.inspect)
  GPU.pool_limit = nil
  empty_pool.call
  1.times { (0...5000).map { B.floats(1) } }
  settle.call
  assert_true("of 5000 freed buffers of one float, 4096 wait in the pool", GPU.memory[:pool_buffers] == 4096, GPU.memory.inspect)
  # Sizes that are no longer asked for are given back after 8192 creations,
  # two at each creation.
  kept = []
  8000.times { kept << B.floats(2) }
  waiting = GPU.memory[:pool_buffers]
  2400.times { kept << B.floats(2) }
  assert_true("they wait through 8000 creations of another size, and are gone after 10400",
              waiting == 4096 && GPU.memory[:pool_buffers] == 0, "#{waiting}, then #{GPU.memory[:pool_buffers]}")
  kept = nil
  GPU.pool_limit = 0                            # give the 10400 back to the device, not to the pool
  settle.call
  GPU.pool_limit = nil

  # When memory runs out, the pool is emptied before a GC is tried.
  base = settle.call
  GPU.memory_limit = base + 4 * per
  1.times { (0...3).map { B.floats(n) } }
  settle.call
  m0 = GPU.memory
  big = B.floats(2 * n)                        # 3 in the pool and this one are more than the limit
  m1 = GPU.memory
  assert_true("a buffer that does not fit next to the pool empties it, without a GC",
              m0[:pool_bytes] == 3 * per && m1[:pool_bytes] < per && m1[:gc_runs] == m0[:gc_runs] && big.count == 2 * n,
              "#{m0.inspect} -> #{m1.inspect}")
  big = nil

  # :pool_misses counts buffers that the device created, not attempts.
  base = settle.call
  GPU.memory_limit = base + 2 * per
  kept = [B.floats(n), B.floats(n)]            # the limit is full of buffers in use
  m0 = GPU.memory
  raised = (0...3).count do
    begin
      B.floats(n)
      false
    rescue GPU::OutOfMemoryError
      true
    end
  end
  m1 = GPU.memory
  assert_true("three creations that fail create no buffer, take none, and count no miss",
              raised == 3 && m1[:pool_misses] == m0[:pool_misses] && m1[:pool_hits] == m0[:pool_hits] &&
              m1[:buffers] == m0[:buffers], "#{m0.inspect} -> #{m1.inspect}")
  kept = nil

  # An early GC, and then no memory, in one creation: the buffers that the
  # GC freed wait for their batch, and the batch is run for them.
  x1 = B.floats(n).write(Array.new(n, 1.0))
  base = settle.call
  # The early GC counts the growth from the last GC that the runtime
  # started. Start one now, with a creation that cannot fit, so that the
  # growth counts from here.
  GPU.memory_limit = base
  begin
    B.floats(n)
  rescue GPU::OutOfMemoryError
  end
  # A threshold of four buffers, so that it is not raised to four times the
  # new buffer, and the limit full with the four of the batch. The fifth
  # creation is then past the threshold by more than a buffer, and the three
  # that the GC frees are less than a threshold's worth.
  GPU.gc_threshold = 4 * per
  GPU.memory_limit = base + 4 * per
  y = nil
  1.times do
    t1 = T.axpy(x1, x1, 1.0)
    t2 = T.axpy(t1, x1, 1.0)
    t3 = T.axpy(t2, x1, 1.0)
    y  = T.axpy(t3, x1, 1.0)                   # all four recorded; t1, t2 and t3 are garbage after the block
  end
  m0 = GPU.memory
  z = begin
    B.floats(n)                                # the early GC runs here, and the limit is full
  rescue GPU::OutOfMemoryError => e
    e
  end
  m1 = GPU.memory
  assert_true("a creation that fails after an early GC runs the batch for the freed buffers, and succeeds",
              !z.is_a?(Exception) && T.pending == 0 && y.read[n - 1] == 5.0 &&
              (!lazy || (m1[:gc_runs] == m0[:gc_runs] + 1 && m1[:gc_retries] == m0[:gc_retries])),
              "#{z.inspect}, #{m0.inspect} -> #{m1.inspect}")
  x1 = y = z = nil
  GPU.gc_threshold = 0
  GPU.memory_limit = nil

  # Buffers of a size that is no longer asked for are given back after two
  # GCs of the runtime.
  empty_pool.call
  1.times { B.floats(n + 1) }
  settle.call
  assert_true("a buffer of an odd size waits in the pool", GPU.memory[:pool_buffers] == 1)
  GPU.gc_threshold = 4 * per
  r0 = GPU.memory[:gc_runs]
  kept = (0...16).map { B.floats(n) }           # kept, so the GCs that these start free nothing
  m1 = GPU.memory
  assert_true("it is given back once the runtime has started two GCs and nothing took it",
              m1[:gc_runs] >= r0 + 2 && m1[:pool_buffers] == 0, "#{m1[:gc_runs] - r0} GCs, #{m1.inspect}")
  kept = nil

  # The loop that the pool is for: with the early GC, the temporaries of
  # each round come from the pool, and the device creates few.
  GPU.gc_threshold = 8 * per
  empty_pool.call
  x1 = B.floats(n).write(Array.new(n, 1.0))
  m0 = GPU.memory
  most = 0
  sums = (0...100).map do
    y = T.axpy(T.axpy(T.axpy(x1, x1, 1.0), x1, 1.0), x1, 1.0)   # three new buffers, one batch
    m = GPU.memory
    most = m[:bytes] + m[:pool_bytes] if m[:bytes] + m[:pool_bytes] > most
    y.read[n - 1]
  end
  m1 = GPU.memory
  assert_true("300 temporaries in a loop: right results, and the device and the pool hold a threshold's worth",
              sums == [4.0] * 100 && most <= m0[:bytes] + 12 * per, "#{most - m0[:bytes]} bytes")
  assert_true("the device created few of them",
              !lazy || (m1[:pool_misses] - m0[:pool_misses] <= 24 && m1[:pool_hits] - m0[:pool_hits] >= 276),
              "#{m1[:pool_misses] - m0[:pool_misses]} created, #{m1[:pool_hits] - m0[:pool_hits]} from the pool")
  assert_true("peak_bytes is at least what the buffers and the pool hold",
              m1[:peak_bytes] >= m1[:bytes] + m1[:pool_bytes] && m1[:peak_bytes] >= most, m1.inspect)
  x1 = nil
  GPU.gc_threshold = nil
  GC.start

  # A size that would wrap when it is rounded up to whole words.
  assert_raise_message("a buffer of 2**64 - 1 bytes is an ArgumentError, not 4 bytes of memory",
                       ArgumentError, "gpu_rt_buffer_create", "more bytes than a buffer can have") do
    B.typed(1, [4294967295, 641, 6700417])
  end

  # -- profiler #46: memory allocation sites, pool hit rate, and GC pause diagnostics --
  GPU.gc_threshold = 0
  GPU.memory_limit = nil
  empty_pool.call
  mem_prof = GPU.profile do
    ma = B.floats(n)                   # alloc site 1 (miss)
    mb = B.floats(n / 2)               # alloc site 2 (miss)
    ma = nil
    GC.start                           # returns ma to pool (unless core_stress)
    mc = B.floats(n)                   # alloc site 3 (pool hit unless core_stress)
    T.inc(mc).read
    mb = mc = nil
  end
  pm = mem_prof.memory
  assert_true("GPU::Profile#memory tracks allocations, bytes, peak memory, and timeline",
              pm[:allocs] >= 3 && pm[:alloc_bytes] >= 2 * per &&
                pm[:peak_bytes] >= pm[:peak_live_bytes] &&
                pm[:peak_bytes] >= pm[:start_bytes] + per &&
                !pm[:pool_hit_rate].nil? &&
                pm[:pool_hit_rate] >= 0.0 && pm[:pool_hit_rate] <= 1.0 &&
                pm[:timeline].size >= 3 &&
                pm[:timeline].all? { |ev_| ev_[:total_bytes] == ev_[:live_bytes] + ev_[:pool_bytes] },
              pm.inspect)
  assert_true("alloc_sites records Ruby file:line sorted descending by total_bytes",
              pm[:alloc_sites].size >= 2 &&
                pm[:alloc_sites].all? { |s| s[:source].is_a?(String) && s[:source].include?("runtime_test.rb:") } &&
                (1...pm[:alloc_sites].size).all? { |i| pm[:alloc_sites][i - 1][:total_bytes] >= pm[:alloc_sites][i][:total_bytes] },
              pm[:alloc_sites].inspect)
  if !core_stress
    assert_true("pool hits are recorded when a freed buffer is reused inside the profile",
                pm[:pool_hits] >= 1 && pm[:pool_hit_rate] > 0.0, pm.inspect)
  end
  assert_true("#table includes memory & GC summary when buffers were allocated",
              mem_prof.table.include?("memory & GC:"))
  assert_true("#html includes peak memory contributors and allocation sites",
              mem_prof.html.include?("Peak Memory Contributors") &&
                mem_prof.html.include?("runtime_test.rb:"))
  check_trace("trace with memory counter events is valid Chrome trace JSON", mem_prof)
  mem_trace = MiniJSON.parse(mem_prof.trace)
  assert_true("trace emits GPU Memory counter events (ph: C)",
              mem_trace["traceEvents"].any? { |ev_| ev_["ph"] == "C" && ev_["name"] == "GPU Memory" })
  mem_prof = nil

  # Trigger runtime GC pauses inside GPU.profile (skipped count checks under GC_STRESS / non-lazy).
  if lazy && !core_stress
    settle.call
    GPU.gc_threshold = 4 * per
    gc_prof = GPU.profile do
      20.times { T.inc(B.floats(n)) }
      GPU.sync
    end
    GPU.gc_threshold = nil
    gm = gc_prof.memory
    assert_true("GPU::Profile#memory records runtime GC pause events and durations",
                gm[:gc_count] >= 1 && gm[:gc_total_us] >= 0.0 && gm[:gc_max_us] >= 0.0 &&
                  gm[:gc_events].size == gm[:gc_count] &&
                  gm[:gc_events].all? { |g|
                    (g[:reason] == :threshold || g[:reason] == :oom_retry) &&
                      g[:start_us] >= 0.0 && g[:time_us] >= 0.0 && g[:bytes_before] > 0
                  },
                gm.inspect)
    gc_slices = check_trace("trace with runtime GC pauses is valid Chrome trace JSON", gc_prof)
    assert_true("trace includes GC slices that nest cleanly on the host track",
                gc_slices && gc_slices.any? { |s| s["cat"] == "gc" } && slices_nest?(gc_slices))
    assert_true("HTML report renders Runtime GC Pause Events table",
                gc_prof.html.include?("Runtime GC Pause Events"))
    gc_prof = nil
  end
  GPU.gc_threshold = nil
  GPU.memory_limit = nil
  GPU.pool_limit = nil

  # -- mruby's own GC and the buffers --
  #
  # mruby master (after 4.1.1) counts memory outside its heap that its objects own
  # (mrb_gc_adjust_memory_usage), and starts its GC by that count. The runtime
  # reports every buffer to it: the bytes that were asked for, before it gets
  # the memory for them, and the same taken back when the buffer is released
  # or cannot be created (README.md, "Memory and the GC"). The order of these
  # calls is tested in C, in test/core/memory_adjust_test.c.
  #
  # This section comes last, because it shuts the device down, for a
  # peak_bytes that starts from 0. GC.malloc_threshold is still 0
  # (only_the_runtime_collects) until a test sets another. And it is a block,
  # because the top level of this file has no room for it: mruby 3.4.0 and
  # 4.0.0 cannot compile a jump past 32 KiB of code in one piece.
  1.times do
    reports = T.gc_adjust_memory_usage?
    if newer_mruby
      assert_true("mruby #{MRUBY_VERSION} has mrb_gc_adjust_memory_usage, and the runtime is built to use it",
                  reports && T.external_bytes.is_a?(Integer), [reports, T.external_bytes].inspect)
    else
      assert_true("mruby #{MRUBY_VERSION} has no mrb_gc_adjust_memory_usage, and the runtime is built without it",
                  !reports && T.external_bytes.nil?, [reports, T.external_bytes].inspect)
    end
    next unless reports

    # What mruby counts beyond the buffers of the objects that are alive.
    # Garbage counts until its finalizer has run, so the GC runs first.
    excess = lambda do
      GC.start
      alive = 0
      ObjectSpace.each_object(B) { |buf| alive += buf.bytesize }
      T.external_bytes - alive
    end
    assert_exact = lambda do |label, also = true, detail = nil|
      extra = excess.call
      assert_true(label, also && extra == 0, "#{extra} bytes more than the live buffers have#{detail && ", #{detail}"}")
    end
    another_state = lambda do |&inside|
      T.open_and_close_state(&inside)
      GPU.device = expected[:index] if default_fails
      GPU.gc_threshold = 0                       # closing a state forgets both
    end
    u8, f32 = T::GPU_CORE_DTYPE_UINT8, T::GPU_CORE_DTYPE_FLOAT32
    storage, uniform = T::GPU_CORE_BUFFER_STORAGE, T::GPU_CORE_BUFFER_UNIFORM
    GPU.gc_threshold = 0
    assert_exact.call("after all of the tests above, mruby counts the bytes of the buffers that are alive, and none more")

    kept = [B.typed(u8, [5]), B.floats(1000), T.core_floats(1000), B.with_usage(64, uniform), B.floats(0)]
    sizes = kept.map { |buf| buf.bytesize }
    assert_exact.call("a buffer counts the bytes that were asked for, also one that a gem's core created",
                      sizes == [5, 4000, 4000, 64, 0] && T.external_bytes >= 8069, sizes.inspect)
    kept = nil
    assert_exact.call("until the GC frees it")
    B.create_and_release(4096)
    T.core_buffer_size(4096, storage, f32)
    assert_exact.call("or until C code releases it")

    refused = [-> { B.with_usage(16, 0) }, -> { B.typed(u8, [4], 12) }, -> { B.with_usage(over, storage) },
               -> { B.typed(u8, [4294967295, 641, 6700417]) }, -> { T.core_buffer(over, storage) }]
    raised = refused.map { |f| raised_by(&f)[0] }
    assert_exact.call("a description that is refused counts nothing", raised == [ArgumentError] * 5, raised.inspect)
    no_memory = [-> { B.typed(f32, [1 << 20, 1 << 28], 0, -1, uniform) },   # more than the device has
                 -> { GPU.memory_limit = 1; B.floats(n) },                  # more than the limit allows
                 -> { T.core_floats(n) }]                                   # the same for a gem's core
    raised = no_memory.map { |f| raised_by(&f)[0] }
    GPU.memory_limit = nil
    assert_exact.call("nor does a buffer that there is no memory for, after the GC and the second try",
                      raised == [GPU::OutOfMemoryError] * 3, raised.inspect)

    # The pool and the batch. A new object owns memory from the pool as it
    # owns new memory, and nothing owns what waits in the pool or for the batch.
    settle.call
    h0 = GPU.memory[:pool_hits]
    wrong = 0
    4.times do
      buf = B.floats(n)
      wrong += 1 unless excess.call == 0
      buf = nil
      wrong += 1 unless excess.call == 0
    end
    assert_true("a buffer counts the same when its memory comes from the pool, and not while it waits there",
                wrong == 0 && GPU.memory[:pool_hits] >= h0 + 3, "#{wrong} of 8 counts are wrong")
    held = GPU.memory[:bytes]
    1.times { T.inc(B.floats(n)) }
    waiting = [excess.call, T.pending, GPU.memory[:bytes] - held]
    T.sync
    assert_exact.call("a freed buffer that waits for its batch is taken back when it is freed, and not again after the batch",
                      waiting == [0, 1, per] && GPU.memory[:bytes] == held, waiting.inspect)

    # The retry, where the runtime's GC makes room and the creation succeeds.
    GPU.memory_limit = settle.call + 8 * per
    r0 = GPU.memory[:gc_retries]
    50.times { B.floats(n) }
    retries = GPU.memory[:gc_retries] - r0
    assert_exact.call("a creation that succeeds after the runtime's GC counts once", !lazy || retries > 0, "#{retries} retries")
    GPU.memory_limit = nil

    # A state's count is its own. This state's GC may free a buffer while
    # another state is the last that has asked for one, or when none is named
    # (src/gpu_runtime.c); and when the device has gone, or the next one runs.
    kept = B.floats(n)
    inside = nil
    another_state.call do
      kept = nil
      inside = excess.call
    end
    assert_exact.call("a buffer that is freed while another state is open is taken back from the state that owns it",
                      inside == 0, "#{inside} while it was open")
    another_state.call do
      kept = B.floats(n)
      inside = excess.call
    end
    assert_exact.call("one that is created then counts for the state that asks, also when its device has gone",
                      inside == 0 && T.external_bytes >= n * 4, "#{inside} while it was open")
    kept = nil
    assert_exact.call("until it is freed, with no device")
    kept = B.floats(n)
    another_state.call
    later = B.floats(n)                          # on the next device
    both = excess.call
    kept = nil
    assert_exact.call("or with the next device running", both == 0 && later.count == n, both.inspect)
    later = nil

    # mruby's GC alone: the runtime starts one only when an allocation fails.
    # 1200 buffers of 256 KiB are 300 MiB. mruby runs a minor GC for each
    # GC.malloc_threshold bytes that are added, and a full one when what is
    # alive reaches four times as much (more in a large heap).
    [1 << 20, malloc_threshold].each do |threshold|
      next if threshold == 0                     # built with MRB_GC_MALLOC_THRESHOLD=0
      another_state.call
      GC.malloc_threshold = threshold
      GC.start
      m0 = GPU.memory
      most = 0
      1200.times do
        B.floats(n)
        bytes = GPU.memory[:bytes]
        most = bytes if bytes > most
      end
      m1 = GPU.memory
      name = "with GC.malloc_threshold at #{threshold >> 20} MiB"
      puts "NOTE  #{name}, 300 MiB of temporaries held at most #{most >> 10} KiB, and #{m1[:peak_bytes] >> 10} KiB with the pool"
      assert_true("#{name}, mruby's GC frees the buffers that nothing keeps",
                  m1[:peak_bytes] >= most && m1[:peak_bytes] <= m0[:peak_bytes] + 4 * threshold,
                  "#{most} bytes in use, #{m1[:peak_bytes]} with the pool")
      assert_true("#{name}, the runtime starts none, and no allocation fails",
                  m1[:gc_runs] == m0[:gc_runs] && m1[:gc_retries] == m0[:gc_retries], "#{m0.inspect} -> #{m1.inspect}")
      created = m1[:pool_misses] - m0[:pool_misses]
      assert_true("#{name}, the freed buffers are used again",
                  core_stress || created <= 4 * threshold / per, "the device created #{created} of 1200")
      assert_exact.call("#{name}, the count is right after them")
    end

    # Without it they stay, so it was mruby's GC that freed them.
    GC.malloc_threshold = 0
    held = settle.call
    before = T.external_bytes
    r0 = GPU.memory[:gc_runs]
    40.times { B.floats(n) }
    stay = [GPU.memory[:bytes] - held, T.external_bytes - before, GPU.memory[:gc_runs] - r0]
    assert_true("with both thresholds at 0 the buffers stay, and mruby still counts them",
                !lazy || stay == [40 * per, 40 * n * 4, 0], stay.inspect)

    # Both together: the one whose threshold is reached first frees the
    # buffers, and leaves nothing to the other.
    [[1, 16, "mruby's"], [16, 1, "the runtime's"]].each do |mrubys, runtimes, whose|
      GC.malloc_threshold = mrubys << 20
      GPU.gc_threshold = runtimes << 20
      held = settle.call
      r0 = GPU.memory[:gc_runs]
      most = 0
      200.times do
        B.floats(n)
        most = GPU.memory[:bytes] if GPU.memory[:bytes] > most
      end
      runs = GPU.memory[:gc_runs] - r0
      assert_true("with GC.malloc_threshold at #{mrubys} MiB and GPU.gc_threshold at #{runtimes} MiB, #{whose} GC keeps 50 MiB of temporaries within 4 MiB",
                  most - held <= 4 << 20 && (!lazy || (mrubys < runtimes ? runs == 0 : runs >= 40)),
                  "#{most - held} bytes, #{runs} GCs of the runtime")
    end

    # Only the runtime runs the batch. mruby's GC frees the objects of these
    # temporaries, but their memory waits for the batch that uses them, until
    # it holds a GPU.gc_threshold's worth.
    GC.malloc_threshold = 1 << 20
    GPU.gc_threshold = 4 * per
    held = settle.call
    most = 0
    prof = GPU.profile do
      40.times do
        T.inc(B.floats(n))
        most = GPU.memory[:bytes] if GPU.memory[:bytes] > most
      end
    end
    waits = prof.waits.map { |w| w[:reason] }
    prof = nil
    assert_exact.call("freed buffers that wait for their batch are still the runtime's to get back",
                      waits.include?(:memory) && most - held <= 9 * per, "#{most - held} bytes, #{waits.inspect}")

    # While the GC is disabled mruby counts, and starts nothing.
    GPU.gc_threshold = 0
    settle.call
    before = T.external_bytes
    GC.disable
    10.times { B.floats(n) }
    disabled = T.external_bytes - before
    GC.enable
    B.floats(n)
    enabled = T.external_bytes - before
    assert_exact.call("with GC.disable the buffers count and stay, and the next one after GC.enable starts the GC",
                      disabled == 10 * n * 4 && enabled <= 2 * n * 4, [disabled, enabled].inspect)
    GPU.gc_threshold = nil
  end
  only_the_runtime_collects.call(false)
else
  puts
  puts "SKIP the C API tests: this mruby was built without test/capi (see the top of this file)"
end

# ---- summary ----
puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
