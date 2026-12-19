# gpu_runtime.rb -- the binding for Spinel (docs/spinel.md, section 8).
#
# This file is to Spinel what src/*.c are to mruby. It declares the core's
# functions (src/core/gpu_core.h) with ffi_func, gives the core the collect
# hook, and defines the GPU module in Ruby over the core: the same functions,
# the same error classes and the same messages as the binding for mruby. spin
# compiles the core (spin.toml), and never the binding for mruby.
#
#   require "gpu_runtime"
#
# What the Spinel form has, and what it does not have yet, is in README.md,
# "The Spinel form". The programs in test/spinel/ run this file.
#
# The Spinel rules that the bindings follow (docs/spinel.md, sections 5 and 8):
#
# - A handle (a buffer or a pipeline) is a :ptr. It lives in an instance
#   variable or a local, never in an Array or a Hash of mixed values.
# - An object whose handle is passed to a core function is held in a local,
#   in self or in an argument until the call returns: the core may run the
#   collect hook inside the call, and a finalizer must not free a buffer
#   that the call is using.
# - A class defines initialize, never self.new.
# - An ffi_func is called through its module: GPU::Native.gpu_core_sync.
module GPU
  # The core's functions and constants, for this file and for the bindings
  # for Spinel of the other gems. The C types are those of gpu_core.h.
  module Native
    ffi_lib "vulkan"

    # gpu_core_error_kind
    ffi_const :GPU_CORE_OK,            0
    ffi_const :GPU_CORE_ERROR,         1
    ffi_const :GPU_CORE_DEVICE,        2
    ffi_const :GPU_CORE_OUT_OF_MEMORY, 3
    ffi_const :GPU_CORE_UNSUPPORTED,   4
    ffi_const :GPU_CORE_COMPILE,       5
    ffi_const :GPU_CORE_SHAPE,         6
    ffi_const :GPU_CORE_ARGUMENT,      7
    ffi_const :GPU_CORE_TYPE,          8
    ffi_const :GPU_CORE_RANGE,         9
    ffi_const :GPU_CORE_INDEX,         10
    ffi_const :GPU_CORE_RUNTIME,       11
    ffi_const :GPU_CORE_IO,            12
    ffi_const :GPU_CORE_CAMERA,        13
    ffi_const :GPU_CORE_NO_MEMORY,     14
    ffi_const :GPU_CORE_KIND_COUNT,    15

    # gpu_core_feature
    ffi_const :GPU_CORE_FEATURE_STORAGE_8BIT,    0
    ffi_const :GPU_CORE_FEATURE_TIMESTAMP_QUERY, 1
    ffi_const :GPU_CORE_FEATURE_SUBGROUPS,       2
    ffi_const :GPU_CORE_FEATURE_MEMORY_BUDGET,   3

    # Buffer usage bits and gpu_core_dtype
    ffi_const :GPU_CORE_BUFFER_STORAGE, 1
    ffi_const :GPU_CORE_BUFFER_UNIFORM, 2
    ffi_const :GPU_CORE_DTYPE_FLOAT32,  0
    ffi_const :GPU_CORE_DTYPE_UINT8,    1
    ffi_const :GPU_CORE_DTYPE_UINT16,   2
    ffi_const :GPU_CORE_DTYPE_INT32,    3
    ffi_const :GPU_CORE_MAX_DIMS,       4

    # gpu_core_memory_stat
    ffi_const :GPU_CORE_MEMORY_BYTES,        0
    ffi_const :GPU_CORE_MEMORY_BUFFERS,      1
    ffi_const :GPU_CORE_MEMORY_PEAK_BYTES,   2
    ffi_const :GPU_CORE_MEMORY_HEAP_BYTES,   3
    ffi_const :GPU_CORE_MEMORY_GC_THRESHOLD, 4
    ffi_const :GPU_CORE_MEMORY_GC_RUNS,      5
    ffi_const :GPU_CORE_MEMORY_GC_RETRIES,   6
    ffi_const :GPU_CORE_MEMORY_LIMIT,        7
    ffi_const :GPU_CORE_MEMORY_POOL_BYTES,   8
    ffi_const :GPU_CORE_MEMORY_POOL_BUFFERS, 9
    ffi_const :GPU_CORE_MEMORY_POOL_LIMIT,   10
    ffi_const :GPU_CORE_MEMORY_POOL_HITS,    11
    ffi_const :GPU_CORE_MEMORY_POOL_MISSES,  12
    ffi_const :GPU_CORE_MEMORY_GC_STRESS,    13

    # The version of gpu_core.h that this file was written against.
    ffi_const :GPU_CORE_API_VERSION, 2    # (0 << 16) | 2
    ffi_func :gpu_core_api_version, [], :long

    # Errors
    ffi_func :gpu_core_last_error_kind,      [], :long
    ffi_func :gpu_core_last_error_message,   [], :str
    ffi_func :gpu_core_last_error_vk_result, [], :long
    ffi_func :gpu_core_last_error_errno,     [], :long
    ffi_func :gpu_core_last_error_operation, [], :str
    ffi_func :gpu_core_last_error_reason,    [], :str
    ffi_func :gpu_core_fail,                 [:long, :str, :varargs], :long

    # The collect hook: returns 1 when it collected, 0 when it could not.
    ffi_callback :collect_fn, [], :int
    ffi_func :gpu_core_set_collect, [:collect_fn], :void

    # The context
    ffi_func :gpu_core_start,    [], :long
    ffi_func :gpu_core_ready,    [], :long
    ffi_func :gpu_core_shutdown, [], :void

    ffi_func :gpu_core_device_name,      [], :str
    ffi_func :gpu_core_backend,          [], :str
    ffi_func :gpu_core_device_api_major, [], :long
    ffi_func :gpu_core_device_api_minor, [], :long
    ffi_func :gpu_core_device_api_patch, [], :long
    ffi_func :gpu_core_max_workgroups,   [], :int64
    ffi_func :gpu_core_device_index,     [], :int64
    ffi_func :gpu_core_device_type,      [], :long
    ffi_func :gpu_core_has_feature,      [:long], :long
    ffi_func :gpu_core_device_type_name, [:long], :str
    ffi_func :gpu_core_max_storage_buffers,    [], :int64
    ffi_func :gpu_core_max_uniform_buffers,    [], :int64
    ffi_func :gpu_core_max_push_constant_size, [], :int64
    ffi_func :gpu_core_max_uniform_buffer_size, [], :int64
    ffi_func :gpu_core_max_storage_buffer_size, [], :int64
    ffi_func :gpu_core_test_limit_storage_buffers, [:int64], :void   # for tests only

    ffi_func :gpu_core_devices,       [], :int64
    ffi_func :gpu_core_devices_name,  [:int64], :str
    ffi_func :gpu_core_devices_type,  [:int64], :long
    ffi_func :gpu_core_device_choose, [:long, :int64, :str], :long

    # Buffers
    ffi_func :gpu_core_dtype_size, [:long], :size_t
    ffi_func :gpu_core_dtype_name, [:long], :str
    ffi_func :gpu_core_buffer_create,
             [:size_t, :uint32, :long, :uint32, :uint32, :uint32, :uint32, :uint32], :ptr
    ffi_func :gpu_core_buffer_release, [:ptr], :void
    ffi_func :gpu_core_buffer_size,    [:ptr], :size_t
    ffi_func :gpu_core_buffer_dtype,   [:ptr], :long
    ffi_func :gpu_core_buffer_ndim,    [:ptr], :long
    ffi_func :gpu_core_buffer_dim,     [:ptr, :long], :int64
    ffi_func :gpu_core_buffer_count,   [:ptr], :size_t
    ffi_func :gpu_core_buffer_usage,   [:ptr], :long
    ffi_func :gpu_core_buffer_tag,     [:ptr], :uint32
    ffi_func :gpu_core_buffer_set_tag, [:ptr, :uint32], :void
    ffi_func :gpu_core_buffer_map,     [:ptr], :ptr
    ffi_func :gpu_core_buffer_unmap,   [:ptr], :void
    ffi_func :gpu_core_buffer_sync,    [:ptr], :long

    # Pipelines. The SPIR-V may be an IO::Buffer.
    ffi_func :gpu_core_pipeline_create, [:ptr, :size_t, :uint32, :uint32, :uint32, :str], :ptr
    ffi_func :gpu_core_pipeline_release, [:ptr], :void
    ffi_func :gpu_core_pipeline_count,   [], :long

    # The batch. gpu_core_dispatch takes a struct of handles, and only the
    # cores of the other gems call it.
    ffi_func :gpu_core_sync,          [], :long
    ffi_func :gpu_core_pending,       [], :long
    ffi_func :gpu_core_sync_mode,     [], :long
    ffi_func :gpu_core_set_sync_mode, [:long], :long

    # Memory
    ffi_func :gpu_core_memory,           [:long], :int64
    ffi_func :gpu_core_set_gc_threshold, [:int64], :void
    ffi_func :gpu_core_set_memory_limit, [:int64], :void
    ffi_func :gpu_core_set_pool_limit,   [:int64], :void
  end

  class Error < StandardError; end
  class DeviceError < Error; end
  class OutOfMemoryError < Error; end
  class UnsupportedError < Error; end
  class CompileError < Error; end
  class ShapeError < ArgumentError; end

  # Raise the core's last error. Call it only after a core function reported
  # a failure (NULL, nil or -1). This is the one place in the Spinel form where
  # a kind becomes a class, as gpu_mrb_raise_last (src/gpu_api.c, declared in
  # include/gpu_runtime.h) is in the mruby form, and the two tables give the
  # same classes.
  def self.raise_last
    kind = Native.gpu_core_last_error_kind
    message = Native.gpu_core_last_error_message
    raise DeviceError, message if kind == Native::GPU_CORE_DEVICE
    raise OutOfMemoryError, message if kind == Native::GPU_CORE_OUT_OF_MEMORY
    raise UnsupportedError, message if kind == Native::GPU_CORE_UNSUPPORTED
    raise CompileError, message if kind == Native::GPU_CORE_COMPILE
    raise ShapeError, message if kind == Native::GPU_CORE_SHAPE
    raise ArgumentError, message if kind == Native::GPU_CORE_ARGUMENT
    raise TypeError, message if kind == Native::GPU_CORE_TYPE
    raise RangeError, message if kind == Native::GPU_CORE_RANGE
    raise IndexError, message if kind == Native::GPU_CORE_INDEX
    raise RuntimeError, message if kind == Native::GPU_CORE_RUNTIME
    raise SystemCallError.new(message, Native.gpu_core_last_error_errno) if kind == Native::GPU_CORE_IO
    # mruby raises its own NoMemoryError here, the one it made when the state
    # opened, and the core's message is lost: its message is "NoMemoryError"
    # once mruby has run a GC (README.md, "The Spinel form"). This one is the
    # same.
    raise NoMemoryError if kind == Native::GPU_CORE_NO_MEMORY
    if kind == Native::GPU_CORE_CAMERA && defined?(GPU::Camera::Error)
      raise GPU::Camera::Error, message   # gpu_camera.rb defines it
    end
    raise Error, message
  end

  # The collect hook (docs/spinel.md, section 5). The core calls it when the
  # buffers have grown by GPU.memory[:gc_threshold], and when the device has
  # no memory left for a buffer. GC.start runs the finalizers of the buffers
  # that nothing holds, so their memory is back when the core goes on.
  def self.collect
    GC.start
    1
  end

  # Start the device, or raise why it cannot start.
  def self.start
    raise_last if Native.gpu_core_start != 0
  end
  private_class_method :start

  # GPU.device_name -> String
  def self.device_name
    start
    Native.gpu_core_device_name
  end

  # GPU.info -> { device:, api_version:, backend:, max_workgroups:,
  #               max_storage_buffer_size:, device_index:, device_type:,
  #               features: { ... } }
  def self.info
    start
    api = "#{Native.gpu_core_device_api_major}.#{Native.gpu_core_device_api_minor}." \
          "#{Native.gpu_core_device_api_patch}"
    features = {
      storage_8bit: Native.gpu_core_has_feature(Native::GPU_CORE_FEATURE_STORAGE_8BIT) != 0,
      timestamp_query: Native.gpu_core_has_feature(Native::GPU_CORE_FEATURE_TIMESTAMP_QUERY) != 0,
      subgroups: Native.gpu_core_has_feature(Native::GPU_CORE_FEATURE_SUBGROUPS) != 0,
      memory_budget: Native.gpu_core_has_feature(Native::GPU_CORE_FEATURE_MEMORY_BUDGET) != 0
    }
    {
      device: Native.gpu_core_device_name,
      api_version: api,
      backend: Native.gpu_core_backend,
      max_workgroups: Native.gpu_core_max_workgroups,
      max_storage_buffer_size: Native.gpu_core_max_storage_buffer_size,
      device_index: Native.gpu_core_device_index,
      device_type: Native.gpu_core_device_type_name(Native.gpu_core_device_type).to_sym,
      features: features
    }
  end

  # GPU.devices -> [{ index: 0, name: "V3D 7.1.10.2", type: :integrated }, ...]
  # Does not start the device.
  def self.devices
    count = Native.gpu_core_devices
    raise_last if count < 0
    list = []
    i = 0
    while i < count
      list << {
        index: i,
        name: Native.gpu_core_devices_name(i),
        type: Native.gpu_core_device_type_name(Native.gpu_core_devices_type(i)).to_sym
      }
      i += 1
    end
    list
  end

  # GPU.device = index | name | nil (README.md, "Devices and features")
  def self.device=(choice)
    r = 0
    if choice.nil?
      r = Native.gpu_core_device_choose(0, 0, nil)
    elsif choice.is_a?(Integer) && int64?(choice)
      r = Native.gpu_core_device_choose(1, choice, nil)
    elsif choice.is_a?(String)
      # The name goes to C, which would end it at the NUL. mruby refuses it
      # with this error (mrb_string_value_cstr).
      raise ArgumentError, "string contains null byte" if choice.include?("\0")
      r = Native.gpu_core_device_choose(0, 0, choice)
    else
      raise TypeError,
            "GPU.device= takes an index (Integer), a name (String) or nil, got #{choice.class}"
    end
    raise_last if r != 0
    choice
  end

  # GPU.sync -> nil. Run everything recorded so far and wait for it.
  def self.sync
    raise_last if Native.gpu_core_sync != 0
    nil
  end

  # GPU.pending -> Integer: dispatches recorded but not yet submitted.
  def self.pending
    Native.gpu_core_pending
  end

  # GPU.sync_mode -> :deferred | :eager
  def self.sync_mode
    Native.gpu_core_sync_mode != 0 ? :eager : :deferred
  end

  def self.sync_mode=(mode)
    unless mode.is_a?(Symbol) || mode.is_a?(String)
      raise TypeError, "#{mode.inspect} is not a symbol nor a string"
    end
    name = mode.to_s
    if name == "eager"
      raise_last if Native.gpu_core_set_sync_mode(1) != 0
    elsif name == "deferred"
      Native.gpu_core_set_sync_mode(0)
    else
      raise ArgumentError, "GPU.sync_mode must be :deferred or :eager, got :#{name}"
    end
    name.to_sym
  end

  # GPU.memory -> { bytes:, buffers:, peak_bytes:, heap_bytes:, gc_threshold:,
  #                 gc_runs:, gc_retries:, limit:, pool_bytes:, pool_buffers:,
  #                 pool_limit:, pool_hits:, pool_misses: }
  # README.md, "Memory and the GC". Starts the device, like GPU.info.
  def self.memory
    start
    limit = Native.gpu_core_memory(Native::GPU_CORE_MEMORY_LIMIT)
    {
      bytes: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_BYTES),
      buffers: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_BUFFERS),
      peak_bytes: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_PEAK_BYTES),
      heap_bytes: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_HEAP_BYTES),
      gc_threshold: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_GC_THRESHOLD),
      gc_runs: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_GC_RUNS),
      gc_retries: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_GC_RETRIES),
      limit: limit == 0 ? nil : limit,
      pool_bytes: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_POOL_BYTES),
      pool_buffers: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_POOL_BUFFERS),
      pool_limit: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_POOL_LIMIT),
      pool_hits: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_POOL_HITS),
      pool_misses: Native.gpu_core_memory(Native::GPU_CORE_MEMORY_POOL_MISSES)
    }
  end

  # Whether an Integer fits the int64_t of the core's functions. A larger one
  # is a bigint, which the binding for mruby does not take as an Integer
  # (mrb_integer_p): it raises the TypeError that any other class gets, and
  # so does this binding.
  def self.int64?(n)
    n >= -9223372036854775807 - 1 && n <= 9223372036854775807
  end
  private_class_method :int64?

  # The argument of GPU.gc_threshold=, GPU.memory_limit= and GPU.pool_limit=:
  # nil, or a number of bytes that is not negative. -1 for nil.
  def self.bytes_arg(name, bytes)
    return -1 if bytes.nil?
    unless bytes.is_a?(Integer) && int64?(bytes)
      raise TypeError, "#{name} takes a number of bytes (Integer) or nil, got #{bytes.class}"
    end
    raise ArgumentError, "#{name} takes a number of bytes, and #{bytes} is negative" if bytes < 0
    bytes
  end
  private_class_method :bytes_arg

  # GPU.gc_threshold = bytes | nil. Does not start the device.
  def self.gc_threshold=(bytes)
    Native.gpu_core_set_gc_threshold(bytes_arg("GPU.gc_threshold=", bytes))
    bytes
  end

  # GPU.memory_limit = bytes | nil. Does not start the device.
  def self.memory_limit=(bytes)
    n = bytes_arg("GPU.memory_limit=", bytes)
    if n == 0
      raise ArgumentError, "GPU.memory_limit= takes a number of bytes above 0, or nil"
    end
    Native.gpu_core_set_memory_limit(n < 0 ? 0 : n)    # 0 is none
    bytes
  end

  # GPU.pool_limit = bytes | nil. Does not start the device.
  def self.pool_limit=(bytes)
    Native.gpu_core_set_pool_limit(bytes_arg("GPU.pool_limit=", bytes))
    bytes
  end

  Native.gpu_core_set_collect(method(:collect))

  # Spinel runs no final functions of gems, as mruby does. The device goes at
  # the end of the program; a buffer released after that frees its host
  # record only (gpu_core_buffer_release).
  at_exit { Native.gpu_core_shutdown }
end
