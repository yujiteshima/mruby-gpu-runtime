# mruby-gpu-scale -- test suite for the minimal sample GPU gem.
# Run from the repository root (or any directory):
#   mruby examples/minimal_gem/test/scale_test.rb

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

def assert_equal(label, expected, actual)
  if expected == actual
    ok(label)
  else
    ng(label, "expected #{expected.inspect}, got #{actual.inspect}")
  end
end

def assert_near_ary(label, expected, actual, eps = 1e-5)
  unless actual.is_a?(Array)
    return ng(label, "expected Array, got #{actual.class}")
  end
  if expected.size != actual.size
    return ng(label, "size #{expected.size} != #{actual.size}")
  end
  expected.each_index do |i|
    tol = eps * (1.0 + expected[i].abs)
    if (expected[i] - actual[i]).abs > tol
      return ng(label, "index #{i}: expected #{expected[i]}, got #{actual[i]} (tol #{tol})")
    end
  end
  ok(label)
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

puts "device: #{GPU.info[:device]} (#{GPU.info[:backend]})"
puts

# ---- fixture comparison ----
# Resolve fixture paths relative to this script (no /tmp assumptions for Android/embedded targets).
fixture_path = File.join(File.dirname(__FILE__), "fixtures", "scale_ref.txt")
lines = File.open(fixture_path, "r") { |f| f.read }.split("\n")
case_count = 0

lines.each do |line|
  line = line.strip
  next if line.empty? || line.start_with?("#")
  parts = line.split(" ")
  name = parts[0]
  scale = parts[1].to_f
  n = parts[2].to_i
  inputs = parts[3, n].map { |s| s.to_f }
  expected = parts[3 + n, n].map { |s| s.to_f }
  actual = GPU::Scale.scale(inputs, scale)
  assert_near_ary("fixture #{name} (n=#{n}, scale=#{scale})", expected, actual)
  case_count += 1
end
assert_true("loaded fixture cases", case_count >= 4, "got #{case_count}")

# ---- workgroup boundary sizes (local_size_x = 256) ----
[0, 1, 255, 256, 257, 513].each do |n|
  values = Array.new(n) { |i| (i - 100) * 0.25 }
  factor = -1.5
  expected = values.map { |v| v * factor }
  buf = GPU::Scale::Buffer.from_array(values)
  assert_equal("buffer size n=#{n}", n, buf.size)
  out = buf.scale(factor)
  assert_equal("output size n=#{n}", n, out.size)
  assert_near_ary("scale boundary n=#{n}", expected, out.to_a)
end

# ---- input immutability & chaining ----
orig = GPU::Scale::Buffer.from_array([1.0, -2.0, 3.5, 4.0])
doubled = orig.scale(2.0)
quadrupled = doubled.scale(2.0)
assert_near_ary("original unchanged", [1.0, -2.0, 3.5, 4.0], orig.to_a)
assert_near_ary("chained scale x2", [2.0, -4.0, 7.0, 8.0], doubled.to_a)
assert_near_ary("chained scale x4", [4.0, -8.0, 14.0, 16.0], quadrupled.to_a)

# ---- shared deferred batch & profiler integration ----
prev_mode = GPU.sync_mode
begin
  GPU.sync_mode = :deferred
  GPU.sync
  a = GPU::Scale::Buffer.from_array([1.0, 2.0, 3.0, 4.0])
  b = a.scale(3.0)
  assert_true("deferred dispatch is pending", GPU.pending >= 1, "pending=#{GPU.pending}")
  assert_near_ary("read flushes deferred dispatch", [3.0, 6.0, 9.0, 12.0], b.to_a)
  assert_equal("pending drained after read", 0, GPU.pending)

  GPU.sync_mode = :eager
  c = a.scale(0.5)
  assert_equal("eager dispatch leaves nothing pending", 0, GPU.pending)
  assert_near_ary("eager result", [0.5, 1.0, 1.5, 2.0], c.to_a)
ensure
  GPU.sync_mode = prev_mode
end

prof = GPU.profile do
  x = GPU::Scale::Buffer.from_array([2.0, 4.0, 6.0])
  x.scale(5.0).to_a
end
labels = prof.dispatches.map { |d| d[:label] }
assert_true("GPU.profile records 'scale' label", labels.include?("scale"), "labels=#{labels.inspect}")

# ---- error handling ----
assert_raise("from_array rejects non-Array", TypeError) { GPU::Scale::Buffer.from_array("abc") }
assert_raise("from_array rejects non-numeric element", TypeError) { GPU::Scale::Buffer.from_array([1.0, "x"]) }
assert_raise("scale rejects non-numeric factor", TypeError) { orig.scale("two") }
assert_raise("Buffer.new is undefined", NoMethodError) { GPU::Scale::Buffer.new }

# ---- GC safety across repeated allocations (also exercised with GPU_CORE_GC_STRESS=1) ----
seed = GPU::Scale::Buffer.from_array((0...128).map { |i| i * 0.5 })
last = nil
64.times do |k|
  last = seed.scale((k % 5) - 2.0)
end
expected_last = (0...128).map { |i| i * 0.5 * ((63 % 5) - 2.0) }
assert_near_ary("repeated allocations keep input alive", expected_last, last.to_a)

puts
puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
puts "ALL TESTS PASSED" if $fail == 0
