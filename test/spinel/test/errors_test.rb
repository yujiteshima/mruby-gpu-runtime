# Every kind of the core's last-error record, through GPU.raise_last: the
# class, its ancestors and the message (docs/spinel.md, section 4). The
# table in the binding for mruby, gpu_mrb_raise_last, gives the same classes.
require "gpu_runtime_test"

kind = -1
while kind <= GPU::Native::GPU_CORE_KIND_COUNT
  message = "failure of kind #{kind}, 100%"
  # The IO kind takes errno as it is when the failure is recorded.
  LibC.open("/a/path/that/does/not/exist", 0) if kind == GPU::Native::GPU_CORE_IO
  r = GPU::Native.gpu_core_fail(kind, "%s", message)
  begin
    GPU.raise_last
  rescue StandardError, NoMemoryError => e
    puts "#{kind}: recorded as #{GPU::Native.gpu_core_last_error_kind}, returned #{r}"
    puts "  #{ancestry(e.class)}"
    puts "  #{e.message}"
  end
  kind += 1
end

puts "== the rest of the record"
GPU::Native.gpu_core_fail(GPU::Native::GPU_CORE_SHAPE, "%s has %d of %s", "a shape", 3, "four")
puts GPU::Native.gpu_core_last_error_message
puts GPU::Native.gpu_core_last_error_vk_result
puts GPU::Native.gpu_core_last_error_operation.inspect
puts GPU::Native.gpu_core_last_error_reason.inspect

puts "== rescue"
begin
  GPU::Native.gpu_core_fail(GPU::Native::GPU_CORE_SHAPE, "%s", "caught as an ArgumentError")
  GPU.raise_last
rescue ArgumentError => e
  puts "#{e.class}: #{e.message}"
end
begin
  GPU::Native.gpu_core_fail(GPU::Native::GPU_CORE_OUT_OF_MEMORY, "%s", "caught as a GPU::Error")
  GPU.raise_last
rescue GPU::Error => e
  puts "#{e.class}: #{e.message}"
end
