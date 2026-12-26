# Every kind of the core's last-error record, raised the way each binding
# raises the core's failures: the class, its ancestors and the message
# (docs/spinel.md, section 4). mruby runs this program too, and must print
# the same bytes. There GPURuntimeTest is test/capi (core_test.c), which
# raises with gpu_mrb_raise_last; in Spinel it is gpu_runtime_test.rb, which
# raises with GPU.raise_last.
require "gpu_runtime_test" if RUBY_ENGINE == "spinel"

# "GPU::ShapeError < ArgumentError < ... < BasicObject"
def ancestry(klass)
  names = []
  c = klass
  while c
    names << c.name
    c = c.superclass
  end
  names.join(" < ")
end

# The core's message is not in a NoMemoryError. Spinel raises one without a
# message, which reads "NoMemoryError". mruby raises the one it made when the
# state opened: mruby 3.4.0 and 4.0.0 drop its message in their first GC, so
# that it reads the same, and later versions keep it (README.md, "The Spinel
# form"). A program that mruby runs has seen a GC already; this makes sure.
# Which of the two it is in mruby, test/runtime_test.rb checks.
GC.start

MRUBYS_OWN_MESSAGE = "Out of memory"

kind = -1
while kind <= GPURuntimeTest::GPU_CORE_KIND_COUNT
  begin
    GPURuntimeTest.fail_then_raise(kind, "%s", "failure of kind #{kind}, 100%")
  rescue StandardError, NoMemoryError => e
    message = e.message
    if kind == GPURuntimeTest::GPU_CORE_NO_MEMORY && message == MRUBYS_OWN_MESSAGE
      message = "NoMemoryError"
    end
    puts "#{kind}: recorded as #{GPURuntimeTest.last_error_kind}"
    puts "  #{ancestry(e.class)}"
    puts "  #{message}"
  end
  kind += 1
end

puts "== the rest of the record"
begin
  GPURuntimeTest.fail_then_raise(GPURuntimeTest::GPU_CORE_SHAPE, "%s has %s of %s", "a shape", "3", "four")
rescue ArgumentError
end
puts GPURuntimeTest.last_error_message
puts GPURuntimeTest.last_error_vk_result
puts GPURuntimeTest.last_error_operation.inspect
puts GPURuntimeTest.last_error_reason.inspect

puts "== rescue"
begin
  GPURuntimeTest.fail_then_raise(GPURuntimeTest::GPU_CORE_SHAPE, "%s", "caught as an ArgumentError")
rescue ArgumentError => e
  puts "#{e.class}: #{e.message}"
end
begin
  GPURuntimeTest.fail_then_raise(GPURuntimeTest::GPU_CORE_OUT_OF_MEMORY, "%s", "caught as a GPU::Error")
rescue GPU::Error => e
  puts "#{e.class}: #{e.message}"
end
