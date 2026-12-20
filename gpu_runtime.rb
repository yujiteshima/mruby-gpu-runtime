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

    # Profiler (src/core/gpu_profile_core.h)
    ffi_func :gpu_core_profiling,               [], :long
    ffi_func :gpu_core_profile_depth,           [], :long
    ffi_func :gpu_core_profile_open,            [:long, :long], :long
    ffi_func :gpu_core_profile_finish_block,    [], :long
    ffi_func :gpu_core_profile_close,           [:long], :ptr
    ffi_func :gpu_core_profile_release,         [:ptr], :void

    ffi_func :gpu_core_profile_device,             [:ptr], :str
    ffi_func :gpu_core_profile_clock_gpu,          [:ptr], :long
    ffi_func :gpu_core_profile_time_us,            [:ptr], :double
    ffi_func :gpu_core_profile_has_bandwidth,      [:ptr], :long
    ffi_func :gpu_core_profile_measured_bandwidth, [:ptr], :double
    ffi_func :gpu_core_profile_table,              [:ptr], :str
    ffi_func :gpu_core_profile_trace,              [:ptr], :str
    ffi_func :gpu_core_profile_html,               [:ptr], :str
    ffi_func :gpu_core_profile_to_json,            [:ptr], :str
    ffi_func :gpu_core_profile_inspect,            [:ptr], :str
    ffi_func :gpu_core_profile_write_trace,        [:ptr, :str], :long
    ffi_func :gpu_core_profile_write_html,         [:ptr, :str], :long
    ffi_func :gpu_core_profile_write_json,         [:ptr, :str], :long
    ffi_func :gpu_core_profile_from_json,          [:str, :size_t], :ptr
    ffi_func :gpu_core_profile_load_json,          [:str], :ptr

    ffi_func :gpu_core_profile_diff_create,         [:ptr, :ptr], :ptr
    ffi_func :gpu_core_profile_diff_release,        [:ptr], :void
    ffi_func :gpu_core_profile_diff_table,          [:ptr], :str
    ffi_func :gpu_core_diff_before_device,          [:ptr], :str
    ffi_func :gpu_core_diff_after_device,           [:ptr], :str
    ffi_func :gpu_core_diff_before_clock_gpu,       [:ptr], :long
    ffi_func :gpu_core_diff_after_clock_gpu,        [:ptr], :long
    ffi_func :gpu_core_diff_metric_before_us,       [:ptr, :long], :double
    ffi_func :gpu_core_diff_metric_after_us,        [:ptr, :long], :double
    ffi_func :gpu_core_diff_metric_delta_us,        [:ptr, :long], :double
    ffi_func :gpu_core_diff_metric_has_delta_pct,   [:ptr, :long], :long
    ffi_func :gpu_core_diff_metric_delta_pct,       [:ptr, :long], :double
    ffi_func :gpu_core_diff_metric_has_speedup,     [:ptr, :long], :long
    ffi_func :gpu_core_diff_metric_speedup,         [:ptr, :long], :double
    ffi_func :gpu_core_diff_count_before,           [:ptr, :long], :int64
    ffi_func :gpu_core_diff_count_after,            [:ptr, :long], :int64
    ffi_func :gpu_core_diff_count_delta,            [:ptr, :long], :int64
    ffi_func :gpu_core_diff_mem_before,             [:ptr, :long], :int64
    ffi_func :gpu_core_diff_mem_after,              [:ptr, :long], :int64
    ffi_func :gpu_core_diff_mem_delta,              [:ptr, :long], :int64
    ffi_func :gpu_core_diff_mem_has_hit_rate_before, [:ptr], :long
    ffi_func :gpu_core_diff_mem_hit_rate_before,    [:ptr], :double
    ffi_func :gpu_core_diff_mem_has_hit_rate_after, [:ptr], :long
    ffi_func :gpu_core_diff_mem_hit_rate_after,     [:ptr], :double
    ffi_func :gpu_core_diff_gc_total_before_us,     [:ptr], :double
    ffi_func :gpu_core_diff_gc_total_after_us,      [:ptr], :double
    ffi_func :gpu_core_diff_gc_total_delta_us,      [:ptr], :double
    ffi_func :gpu_core_diff_gc_max_before_us,       [:ptr], :double
    ffi_func :gpu_core_diff_gc_max_after_us,        [:ptr], :double
    ffi_func :gpu_core_diff_gc_max_delta_us,        [:ptr], :double
    ffi_func :gpu_core_diff_op_count,               [:ptr], :long
    ffi_func :gpu_core_diff_op_label,               [:ptr, :long], :str
    ffi_func :gpu_core_diff_op_status,              [:ptr, :long], :str
    ffi_func :gpu_core_diff_op_before_count,        [:ptr, :long], :long
    ffi_func :gpu_core_diff_op_after_count,         [:ptr, :long], :long
    ffi_func :gpu_core_diff_op_delta_count,         [:ptr, :long], :long
    ffi_func :gpu_core_diff_op_before_us,           [:ptr, :long], :double
    ffi_func :gpu_core_diff_op_after_us,            [:ptr, :long], :double
    ffi_func :gpu_core_diff_op_delta_us,            [:ptr, :long], :double
    ffi_func :gpu_core_diff_op_has_delta_pct,       [:ptr, :long], :long
    ffi_func :gpu_core_diff_op_delta_pct,           [:ptr, :long], :double
    ffi_func :gpu_core_diff_op_has_speedup,         [:ptr, :long], :long
    ffi_func :gpu_core_diff_op_speedup,             [:ptr, :long], :double
    ffi_func :gpu_core_diff_op_before_bytes,        [:ptr, :long], :int64
    ffi_func :gpu_core_diff_op_after_bytes,         [:ptr, :long], :int64
    ffi_func :gpu_core_diff_op_delta_bytes,         [:ptr, :long], :int64
    ffi_func :gpu_core_diff_source_count,           [:ptr], :long
    ffi_func :gpu_core_diff_source_name,            [:ptr, :long], :str
    ffi_func :gpu_core_diff_source_status,          [:ptr, :long], :str
    ffi_func :gpu_core_diff_source_before_count,    [:ptr, :long], :long
    ffi_func :gpu_core_diff_source_after_count,     [:ptr, :long], :long
    ffi_func :gpu_core_diff_source_delta_count,     [:ptr, :long], :long
    ffi_func :gpu_core_diff_source_before_us,       [:ptr, :long], :double
    ffi_func :gpu_core_diff_source_after_us,        [:ptr, :long], :double
    ffi_func :gpu_core_diff_source_delta_us,        [:ptr, :long], :double
    ffi_func :gpu_core_diff_source_has_delta_pct,   [:ptr, :long], :long
    ffi_func :gpu_core_diff_source_delta_pct,       [:ptr, :long], :double
    ffi_func :gpu_core_diff_source_has_speedup,     [:ptr, :long], :long
    ffi_func :gpu_core_diff_source_speedup,         [:ptr, :long], :double
    ffi_func :gpu_core_diff_wait_count,             [:ptr], :long
    ffi_func :gpu_core_diff_wait_reason,            [:ptr, :long], :str
    ffi_func :gpu_core_diff_wait_before_count,      [:ptr, :long], :long
    ffi_func :gpu_core_diff_wait_after_count,       [:ptr, :long], :long
    ffi_func :gpu_core_diff_wait_delta_count,       [:ptr, :long], :long
    ffi_func :gpu_core_diff_wait_before_us,         [:ptr, :long], :double
    ffi_func :gpu_core_diff_wait_after_us,          [:ptr, :long], :double
    ffi_func :gpu_core_diff_wait_delta_us,          [:ptr, :long], :double
    ffi_func :gpu_core_diff_wait_has_delta_pct,     [:ptr, :long], :long
    ffi_func :gpu_core_diff_wait_delta_pct,         [:ptr, :long], :double

    ffi_func :gpu_core_profile_dispatch_count,               [:ptr], :long
    ffi_func :gpu_core_profile_dispatch_label,               [:ptr, :long], :str
    ffi_func :gpu_core_profile_dispatch_source,              [:ptr, :long], :str
    ffi_func :gpu_core_profile_dispatch_batch,               [:ptr, :long], :long
    ffi_func :gpu_core_profile_dispatch_time_us,             [:ptr, :long], :double
    ffi_func :gpu_core_profile_dispatch_clock_gpu,           [:ptr, :long], :long
    ffi_func :gpu_core_profile_dispatch_group,               [:ptr, :long, :long], :long
    ffi_func :gpu_core_profile_dispatch_bytes,               [:ptr, :long], :int64
    ffi_func :gpu_core_profile_dispatch_has_bandwidth,       [:ptr, :long], :long
    ffi_func :gpu_core_profile_dispatch_bandwidth_gb_s,      [:ptr, :long], :double
    ffi_func :gpu_core_profile_dispatch_has_bandwidth_ratio, [:ptr, :long], :long
    ffi_func :gpu_core_profile_dispatch_bandwidth_ratio,     [:ptr, :long], :double
    ffi_func :gpu_core_profile_dispatch_bottleneck,          [:ptr, :long], :str
    ffi_func :gpu_core_profile_dispatch_hint,                [:ptr, :long], :str

    ffi_func :gpu_core_profile_roofline_available,     [:ptr], :long
    ffi_func :gpu_core_profile_roofline_bw_clock_gpu,  [:ptr], :long
    ffi_func :gpu_core_profile_roofline_count,         [:ptr, :long], :long
    ffi_func :gpu_core_profile_roofline_op_count,      [:ptr], :long
    ffi_func :gpu_core_profile_roofline_op_label,      [:ptr, :long], :str
    ffi_func :gpu_core_profile_roofline_op_calls,      [:ptr, :long], :long
    ffi_func :gpu_core_profile_roofline_op_time_us,    [:ptr, :long], :double
    ffi_func :gpu_core_profile_roofline_op_bytes,      [:ptr, :long], :int64
    ffi_func :gpu_core_profile_roofline_op_has_bw,     [:ptr, :long], :long
    ffi_func :gpu_core_profile_roofline_op_bw_gb_s,    [:ptr, :long], :double
    ffi_func :gpu_core_profile_roofline_op_has_ratio,  [:ptr, :long], :long
    ffi_func :gpu_core_profile_roofline_op_ratio,      [:ptr, :long], :double
    ffi_func :gpu_core_profile_roofline_op_bottleneck, [:ptr, :long], :str
    ffi_func :gpu_core_profile_roofline_op_hint,       [:ptr, :long], :str

    ffi_func :gpu_core_profile_mem_start_bytes,       [:ptr], :int64
    ffi_func :gpu_core_profile_mem_end_bytes,         [:ptr], :int64
    ffi_func :gpu_core_profile_mem_start_live_bytes,  [:ptr], :int64
    ffi_func :gpu_core_profile_mem_end_live_bytes,    [:ptr], :int64
    ffi_func :gpu_core_profile_mem_peak_bytes,        [:ptr], :int64
    ffi_func :gpu_core_profile_mem_peak_live_bytes,   [:ptr], :int64
    ffi_func :gpu_core_profile_mem_allocs,            [:ptr], :long
    ffi_func :gpu_core_profile_mem_frees,             [:ptr], :long
    ffi_func :gpu_core_profile_mem_alloc_bytes,       [:ptr], :int64
    ffi_func :gpu_core_profile_mem_pool_hits,         [:ptr], :long
    ffi_func :gpu_core_profile_mem_pool_misses,       [:ptr], :long
    ffi_func :gpu_core_profile_mem_has_pool_hit_rate, [:ptr], :long
    ffi_func :gpu_core_profile_mem_pool_hit_rate,     [:ptr], :double

    ffi_func :gpu_core_profile_gc_count,           [:ptr], :long
    ffi_func :gpu_core_profile_gc_total_us,        [:ptr], :double
    ffi_func :gpu_core_profile_gc_max_us,          [:ptr], :double
    ffi_func :gpu_core_profile_gc_reason,          [:ptr, :long], :str
    ffi_func :gpu_core_profile_gc_start_us,        [:ptr, :long], :double
    ffi_func :gpu_core_profile_gc_time_us,         [:ptr, :long], :double
    ffi_func :gpu_core_profile_gc_bytes_before,    [:ptr, :long], :int64
    ffi_func :gpu_core_profile_gc_bytes_after,     [:ptr, :long], :int64
    ffi_func :gpu_core_profile_gc_bytes_freed,     [:ptr, :long], :int64
    ffi_func :gpu_core_profile_gc_buffers_freed,   [:ptr, :long], :long
    ffi_func :gpu_core_profile_gc_graveyard_bytes, [:ptr, :long], :int64

    ffi_func :gpu_core_profile_alloc_site_count,       [:ptr], :long
    ffi_func :gpu_core_profile_alloc_site_source,      [:ptr, :long], :str
    ffi_func :gpu_core_profile_alloc_site_allocs,      [:ptr, :long], :long
    ffi_func :gpu_core_profile_alloc_site_total_bytes, [:ptr, :long], :int64
    ffi_func :gpu_core_profile_alloc_site_max_bytes,   [:ptr, :long], :int64
    ffi_func :gpu_core_profile_alloc_site_pool_hits,   [:ptr, :long], :long
    ffi_func :gpu_core_profile_alloc_site_pool_misses, [:ptr, :long], :long

    ffi_func :gpu_core_profile_mem_event_count,       [:ptr], :long
    ffi_func :gpu_core_profile_mem_event_time_us,     [:ptr, :long], :double
    ffi_func :gpu_core_profile_mem_event_kind,        [:ptr, :long], :str
    ffi_func :gpu_core_profile_mem_event_bytes,       [:ptr, :long], :int64
    ffi_func :gpu_core_profile_mem_event_live_bytes,  [:ptr, :long], :int64
    ffi_func :gpu_core_profile_mem_event_pool_bytes,  [:ptr, :long], :int64
    ffi_func :gpu_core_profile_mem_event_total_bytes, [:ptr, :long], :int64
    ffi_func :gpu_core_profile_mem_event_source,      [:ptr, :long], :str

    ffi_func :gpu_core_profile_mem_warning_count, [:ptr], :long
    ffi_func :gpu_core_profile_mem_warning,       [:ptr, :long], :str

    ffi_func :gpu_core_profile_fusion_count,    [:ptr], :long
    ffi_func :gpu_core_profile_fusion_start,    [:ptr, :long], :long
    ffi_func :gpu_core_profile_fusion_len,      [:ptr, :long], :long
    ffi_func :gpu_core_profile_fusion_batch,    [:ptr, :long], :long
    ffi_func :gpu_core_profile_fusion_elements, [:ptr, :long], :int64
    ffi_func :gpu_core_profile_fusion_bytes,    [:ptr, :long], :int64
    ffi_func :gpu_core_profile_fusion_time_us,  [:ptr, :long], :double
    ffi_func :gpu_core_profile_fusion_source,   [:ptr, :long], :str

    ffi_func :gpu_core_profile_wait_count,      [:ptr], :long
    ffi_func :gpu_core_profile_wait_reason,     [:ptr, :long], :str
    ffi_func :gpu_core_profile_wait_dispatches, [:ptr, :long], :long
    ffi_func :gpu_core_profile_wait_time_us,    [:ptr, :long], :double
    ffi_func :gpu_core_profile_wait_has_gpu_us, [:ptr, :long], :long
    ffi_func :gpu_core_profile_wait_gpu_us,     [:ptr, :long], :double

    ffi_func :gpu_core_profile_transfer_count,   [:ptr], :long
    ffi_func :gpu_core_profile_transfer_bytes,   [:ptr, :long], :int64
    ffi_func :gpu_core_profile_transfer_time_us, [:ptr, :long], :double

    ffi_func :gpu_core_profile_counters_supported,  [:ptr], :long
    ffi_func :gpu_core_profile_counters_reason,     [:ptr], :str
    ffi_func :gpu_core_profile_counter_count,       [:ptr], :long
    ffi_func :gpu_core_profile_counter_index,       [:ptr, :long], :long
    ffi_func :gpu_core_profile_counter_name,        [:ptr, :long], :str
    ffi_func :gpu_core_profile_counter_category,    [:ptr, :long], :str
    ffi_func :gpu_core_profile_counter_description, [:ptr, :long], :str
    ffi_func :gpu_core_profile_counter_unit,        [:ptr, :long], :str
    ffi_func :gpu_core_profile_counter_scope,       [:ptr, :long], :str
    ffi_func :gpu_core_profile_counter_storage,     [:ptr, :long], :str

    ffi_func :gpu_core_measure_bandwidth,        [:int64, :long, :long], :long
    ffi_func :gpu_core_bw_last_bytes,            [], :int64
    ffi_func :gpu_core_bw_last_transferred,      [], :int64
    ffi_func :gpu_core_bw_last_iterations,       [], :long
    ffi_func :gpu_core_bw_last_time_us,          [], :double
    ffi_func :gpu_core_bw_last_valid,            [], :long
    ffi_func :gpu_core_bw_last_gb_s,             [], :double
    ffi_func :gpu_core_bw_last_clock_gpu,        [], :long
    ffi_func :gpu_core_measured_bandwidth_valid, [], :long
    ffi_func :gpu_core_measured_bandwidth,       [], :double

    ffi_func :gpu_core_counters_query,       [], :long
    ffi_func :gpu_core_counters_supported,   [], :long
    ffi_func :gpu_core_counters_reason,      [], :str
    ffi_func :gpu_core_counters_count,       [], :long
    ffi_func :gpu_core_counters_index,       [:long], :long
    ffi_func :gpu_core_counters_name,        [:long], :str
    ffi_func :gpu_core_counters_category,    [:long], :str
    ffi_func :gpu_core_counters_description, [:long], :str
    ffi_func :gpu_core_counters_unit,        [:long], :str
    ffi_func :gpu_core_counters_scope,       [:long], :str
    ffi_func :gpu_core_counters_storage,     [:long], :str

    ffi_func :gpu_core_bench_begin,       [:long, :long, :long], :long
    ffi_func :gpu_core_bench_warmup_done, [], :long
    ffi_func :gpu_core_bench_iter_begin,  [], :void
    ffi_func :gpu_core_bench_iter_end,    [:long], :long
    ffi_func :gpu_core_bench_abort,       [], :void
    ffi_func :gpu_core_bench_finish,      [], :ptr
    ffi_func :gpu_core_bench_release,     [:ptr], :void
    ffi_func :gpu_core_bench_n,           [:ptr], :long
    ffi_func :gpu_core_bench_warmup,      [:ptr], :long
    ffi_func :gpu_core_bench_device,      [:ptr], :str
    ffi_func :gpu_core_bench_has_gpu,     [:ptr], :long
    ffi_func :gpu_core_bench_to_s,        [:ptr], :str
    ffi_func :gpu_core_bench_samples,     [:ptr, :long], :long
    ffi_func :gpu_core_bench_mean_us,     [:ptr, :long], :double
    ffi_func :gpu_core_bench_stddev_us,   [:ptr, :long], :double
    ffi_func :gpu_core_bench_min_us,      [:ptr, :long], :double
    ffi_func :gpu_core_bench_median_us,   [:ptr, :long], :double
    ffi_func :gpu_core_bench_max_us,      [:ptr, :long], :double
    ffi_func :gpu_core_bench_time_us_at,  [:ptr, :long, :long], :double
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

  # ---- Profiler (src/core/gpu_profile_core.h) ----

  class BenchmarkResult < Hash
    def initialize(summary)
      super()
      @summary = summary
    end

    def to_s
      @summary
    end
  end

  class Profile
    # A profile comes from GPU.profile. mruby undefines new; here it is
    # private, so GPU::Profile.new raises NoMethodError too.
    private_class_method :new

    def self.wrap(handle)
      p = allocate
      p.adopt(handle)
      p
    end

    def self.releaser(handle)
      proc { GPU::Native.gpu_core_profile_release(handle) }
    end

    def adopt(handle)
      raise TypeError, "#{self.class} already has a profile" unless @handle.nil?
      @handle = handle
      ObjectSpace.define_finalizer(self, Profile.releaser(handle))
    end

    def handle
      @handle
    end

    def self.from_json(str)
      if str.is_a?(String)
        raise ArgumentError, "GPU::Profile.from_json: string contains null byte" if str.include?("\0")
        h = GPU::Native.gpu_core_profile_from_json(str, str.bytesize)
        GPU.raise_last if h == nil
        Profile.wrap(h)
      else
        raise TypeError, "GPU::Profile.from_json expects a String, got #{str.class}"
      end
    end

    def self.load_json(path)
      if path.is_a?(String)
        raise ArgumentError, "string contains null byte" if path.include?("\0")
        h = GPU::Native.gpu_core_profile_load_json(path)
        GPU.raise_last if h == nil
        Profile.wrap(h)
      else
        raise TypeError, "GPU::Profile.load_json expects a String, got #{path.class}"
      end
    end

    def self.diff_metric_hash(dh, m)
      {
        before_us: GPU::Native.gpu_core_diff_metric_before_us(dh, m),
        after_us: GPU::Native.gpu_core_diff_metric_after_us(dh, m),
        delta_us: GPU::Native.gpu_core_diff_metric_delta_us(dh, m),
        delta_pct: GPU::Native.gpu_core_diff_metric_has_delta_pct(dh, m) != 0 ?
          GPU::Native.gpu_core_diff_metric_delta_pct(dh, m) : nil,
        speedup: GPU::Native.gpu_core_diff_metric_has_speedup(dh, m) != 0 ?
          GPU::Native.gpu_core_diff_metric_speedup(dh, m) : nil
      }
    end
    private_class_method :diff_metric_hash

    def self.diff_count_hash(before, after, delta)
      { before: before, after: after, delta: delta }
    end
    private_class_method :diff_count_hash

    def self.diff(before, after)
      unless before.is_a?(Profile) && after.is_a?(Profile)
        raise TypeError,
              "GPU::Profile.diff expects two GPU::Profile objects, got #{before.class} and #{after.class}"
      end
      dh = GPU::Native.gpu_core_profile_diff_create(before.handle, after.handle)
      GPU.raise_last if dh == nil
      begin
        table_str = GPU::Native.gpu_core_profile_diff_table(dh)
        GPU.raise_last if table_str == nil

        tr = diff_count_hash(
          GPU::Native.gpu_core_diff_count_before(dh, 2),
          GPU::Native.gpu_core_diff_count_after(dh, 2),
          GPU::Native.gpu_core_diff_count_delta(dh, 2)
        )
        tr[:before_bytes] = GPU::Native.gpu_core_diff_count_before(dh, 3)
        tr[:after_bytes] = GPU::Native.gpu_core_diff_count_after(dh, 3)
        tr[:delta_bytes] = GPU::Native.gpu_core_diff_count_delta(dh, 3)

        summary = {
          before_device: GPU::Native.gpu_core_diff_before_device(dh),
          after_device: GPU::Native.gpu_core_diff_after_device(dh),
          before_clock: GPU::Native.gpu_core_diff_before_clock_gpu(dh) != 0 ? :gpu : :cpu,
          after_clock: GPU::Native.gpu_core_diff_after_clock_gpu(dh) != 0 ? :gpu : :cpu,
          wall_us: diff_metric_hash(dh, 0),
          gpu_us: diff_metric_hash(dh, 1),
          wait_us: diff_metric_hash(dh, 2),
          dispatches: diff_count_hash(
            GPU::Native.gpu_core_diff_count_before(dh, 0),
            GPU::Native.gpu_core_diff_count_after(dh, 0),
            GPU::Native.gpu_core_diff_count_delta(dh, 0)
          ),
          waits: diff_count_hash(
            GPU::Native.gpu_core_diff_count_before(dh, 1),
            GPU::Native.gpu_core_diff_count_after(dh, 1),
            GPU::Native.gpu_core_diff_count_delta(dh, 1)
          ),
          transfers: tr,
          fusion_suggestions: diff_count_hash(
            GPU::Native.gpu_core_diff_count_before(dh, 4),
            GPU::Native.gpu_core_diff_count_after(dh, 4),
            GPU::Native.gpu_core_diff_count_delta(dh, 4)
          )
        }

        hb = GPU::Native.gpu_core_diff_mem_has_hit_rate_before(dh) != 0
        ha = GPU::Native.gpu_core_diff_mem_has_hit_rate_after(dh) != 0
        rb = hb ? GPU::Native.gpu_core_diff_mem_hit_rate_before(dh) : nil
        ra = ha ? GPU::Native.gpu_core_diff_mem_hit_rate_after(dh) : nil
        mem = {
          peak_bytes: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 0),
            GPU::Native.gpu_core_diff_mem_after(dh, 0),
            GPU::Native.gpu_core_diff_mem_delta(dh, 0)
          ),
          peak_live_bytes: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 1),
            GPU::Native.gpu_core_diff_mem_after(dh, 1),
            GPU::Native.gpu_core_diff_mem_delta(dh, 1)
          ),
          allocs: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 2),
            GPU::Native.gpu_core_diff_mem_after(dh, 2),
            GPU::Native.gpu_core_diff_mem_delta(dh, 2)
          ),
          alloc_bytes: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 3),
            GPU::Native.gpu_core_diff_mem_after(dh, 3),
            GPU::Native.gpu_core_diff_mem_delta(dh, 3)
          ),
          pool_hits: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 4),
            GPU::Native.gpu_core_diff_mem_after(dh, 4),
            GPU::Native.gpu_core_diff_mem_delta(dh, 4)
          ),
          pool_misses: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 5),
            GPU::Native.gpu_core_diff_mem_after(dh, 5),
            GPU::Native.gpu_core_diff_mem_delta(dh, 5)
          ),
          gc_count: diff_count_hash(
            GPU::Native.gpu_core_diff_mem_before(dh, 6),
            GPU::Native.gpu_core_diff_mem_after(dh, 6),
            GPU::Native.gpu_core_diff_mem_delta(dh, 6)
          ),
          pool_hit_rate: {
            before: rb,
            after: ra,
            delta: (hb && ha) ? (ra - rb) : nil
          },
          gc_total_us: {
            before_us: GPU::Native.gpu_core_diff_gc_total_before_us(dh),
            after_us: GPU::Native.gpu_core_diff_gc_total_after_us(dh),
            delta_us: GPU::Native.gpu_core_diff_gc_total_delta_us(dh)
          },
          gc_max_us: {
            before_us: GPU::Native.gpu_core_diff_gc_max_before_us(dh),
            after_us: GPU::Native.gpu_core_diff_gc_max_after_us(dh),
            delta_us: GPU::Native.gpu_core_diff_gc_max_delta_us(dh)
          }
        }

        nops = GPU::Native.gpu_core_diff_op_count(dh)
        ops = []
        i = 0
        while i < nops
          ops << {
            label: GPU::Native.gpu_core_diff_op_label(dh, i),
            status: GPU::Native.gpu_core_diff_op_status(dh, i).to_sym,
            before_count: GPU::Native.gpu_core_diff_op_before_count(dh, i),
            after_count: GPU::Native.gpu_core_diff_op_after_count(dh, i),
            delta_count: GPU::Native.gpu_core_diff_op_delta_count(dh, i),
            before_us: GPU::Native.gpu_core_diff_op_before_us(dh, i),
            after_us: GPU::Native.gpu_core_diff_op_after_us(dh, i),
            delta_us: GPU::Native.gpu_core_diff_op_delta_us(dh, i),
            delta_pct: GPU::Native.gpu_core_diff_op_has_delta_pct(dh, i) != 0 ?
              GPU::Native.gpu_core_diff_op_delta_pct(dh, i) : nil,
            speedup: GPU::Native.gpu_core_diff_op_has_speedup(dh, i) != 0 ?
              GPU::Native.gpu_core_diff_op_speedup(dh, i) : nil,
            before_bytes: GPU::Native.gpu_core_diff_op_before_bytes(dh, i),
            after_bytes: GPU::Native.gpu_core_diff_op_after_bytes(dh, i),
            delta_bytes: GPU::Native.gpu_core_diff_op_delta_bytes(dh, i)
          }
          i += 1
        end

        nsrcs = GPU::Native.gpu_core_diff_source_count(dh)
        srcs = []
        i = 0
        while i < nsrcs
          srcs << {
            source: GPU::Native.gpu_core_diff_source_name(dh, i),
            status: GPU::Native.gpu_core_diff_source_status(dh, i).to_sym,
            before_count: GPU::Native.gpu_core_diff_source_before_count(dh, i),
            after_count: GPU::Native.gpu_core_diff_source_after_count(dh, i),
            delta_count: GPU::Native.gpu_core_diff_source_delta_count(dh, i),
            before_us: GPU::Native.gpu_core_diff_source_before_us(dh, i),
            after_us: GPU::Native.gpu_core_diff_source_after_us(dh, i),
            delta_us: GPU::Native.gpu_core_diff_source_delta_us(dh, i),
            delta_pct: GPU::Native.gpu_core_diff_source_has_delta_pct(dh, i) != 0 ?
              GPU::Native.gpu_core_diff_source_delta_pct(dh, i) : nil,
            speedup: GPU::Native.gpu_core_diff_source_has_speedup(dh, i) != 0 ?
              GPU::Native.gpu_core_diff_source_speedup(dh, i) : nil
          }
          i += 1
        end

        nw = GPU::Native.gpu_core_diff_wait_count(dh)
        waits = []
        i = 0
        while i < nw
          waits << {
            reason: GPU::Native.gpu_core_diff_wait_reason(dh, i).to_sym,
            before_count: GPU::Native.gpu_core_diff_wait_before_count(dh, i),
            after_count: GPU::Native.gpu_core_diff_wait_after_count(dh, i),
            delta_count: GPU::Native.gpu_core_diff_wait_delta_count(dh, i),
            before_us: GPU::Native.gpu_core_diff_wait_before_us(dh, i),
            after_us: GPU::Native.gpu_core_diff_wait_after_us(dh, i),
            delta_us: GPU::Native.gpu_core_diff_wait_delta_us(dh, i),
            delta_pct: GPU::Native.gpu_core_diff_wait_has_delta_pct(dh, i) != 0 ?
              GPU::Native.gpu_core_diff_wait_delta_pct(dh, i) : nil
          }
          i += 1
        end

        res = BenchmarkResult.new(table_str)
        res[:summary] = summary
        res[:memory] = mem
        res[:operations] = ops
        res[:sources] = srcs
        res[:waits] = waits
        res[:table] = table_str
        res
      ensure
        GPU::Native.gpu_core_profile_diff_release(dh)
      end
    end

    def dispatches
      count = GPU::Native.gpu_core_profile_dispatch_count(@handle)
      ary = []
      i = 0
      while i < count
        batch = GPU::Native.gpu_core_profile_dispatch_batch(@handle, i)
        ran = batch >= 0
        bw = GPU::Native.gpu_core_profile_dispatch_has_bandwidth(@handle, i) != 0 ?
               GPU::Native.gpu_core_profile_dispatch_bandwidth_gb_s(@handle, i) : nil
        ratio = GPU::Native.gpu_core_profile_dispatch_has_bandwidth_ratio(@handle, i) != 0 ?
                  GPU::Native.gpu_core_profile_dispatch_bandwidth_ratio(@handle, i) : nil
        bn = GPU::Native.gpu_core_profile_dispatch_bottleneck(@handle, i)
        ary << {
          label: GPU::Native.gpu_core_profile_dispatch_label(@handle, i),
          source: GPU::Native.gpu_core_profile_dispatch_source(@handle, i),
          batch: ran ? batch : nil,
          time_us: ran ? GPU::Native.gpu_core_profile_dispatch_time_us(@handle, i) : nil,
          clock: ran ? (GPU::Native.gpu_core_profile_dispatch_clock_gpu(@handle, i) != 0 ? :gpu : :cpu) : nil,
          groups: [
            GPU::Native.gpu_core_profile_dispatch_group(@handle, i, 0),
            GPU::Native.gpu_core_profile_dispatch_group(@handle, i, 1),
            GPU::Native.gpu_core_profile_dispatch_group(@handle, i, 2)
          ],
          bytes: GPU::Native.gpu_core_profile_dispatch_bytes(@handle, i),
          bandwidth_gb_s: bw,
          bandwidth_ratio: ratio,
          bottleneck: bn ? bn.to_sym : nil,
          hint: GPU::Native.gpu_core_profile_dispatch_hint(@handle, i)
        }
        i += 1
      end
      ary
    end

    def fusion_suggestions
      count = GPU::Native.gpu_core_profile_fusion_count(@handle)
      ary = []
      i = 0
      while i < count
        start_idx = GPU::Native.gpu_core_profile_fusion_start(@handle, i)
        len = GPU::Native.gpu_core_profile_fusion_len(@handle, i)
        labels = []
        k = 0
        while k < len
          labels << GPU::Native.gpu_core_profile_dispatch_label(@handle, start_idx + k)
          k += 1
        end
        bytes = GPU::Native.gpu_core_profile_fusion_bytes(@handle, i)
        ary << {
          start: start_idx,
          count: len,
          labels: labels,
          batch: GPU::Native.gpu_core_profile_fusion_batch(@handle, i),
          elements: GPU::Native.gpu_core_profile_fusion_elements(@handle, i),
          bytes: bytes > 0 ? bytes : nil,
          time_us: GPU::Native.gpu_core_profile_fusion_time_us(@handle, i),
          source: GPU::Native.gpu_core_profile_fusion_source(@handle, i)
        }
        i += 1
      end
      ary
    end

    def measured_bandwidth
      GPU::Native.gpu_core_profile_has_bandwidth(@handle) != 0 ?
        GPU::Native.gpu_core_profile_measured_bandwidth(@handle) : nil
    end

    def counters
      count = GPU::Native.gpu_core_profile_counter_count(@handle)
      list = []
      i = 0
      while i < count
        list << {
          index: GPU::Native.gpu_core_profile_counter_index(@handle, i),
          name: GPU::Native.gpu_core_profile_counter_name(@handle, i),
          category: GPU::Native.gpu_core_profile_counter_category(@handle, i),
          description: GPU::Native.gpu_core_profile_counter_description(@handle, i),
          unit: GPU::Native.gpu_core_profile_counter_unit(@handle, i).to_sym,
          scope: GPU::Native.gpu_core_profile_counter_scope(@handle, i).to_sym,
          storage: GPU::Native.gpu_core_profile_counter_storage(@handle, i).to_sym
        }
        i += 1
      end
      {
        supported: GPU::Native.gpu_core_profile_counters_supported(@handle) != 0,
        extension: "VK_KHR_performance_query",
        sampling: false,
        reason: GPU::Native.gpu_core_profile_counters_reason(@handle),
        count: count,
        counters: list
      }
    end

    def waits
      count = GPU::Native.gpu_core_profile_wait_count(@handle)
      ary = []
      i = 0
      while i < count
        gpu_us = GPU::Native.gpu_core_profile_wait_has_gpu_us(@handle, i) != 0 ?
                   GPU::Native.gpu_core_profile_wait_gpu_us(@handle, i) : nil
        ary << {
          reason: GPU::Native.gpu_core_profile_wait_reason(@handle, i).to_sym,
          batch: i,
          dispatches: GPU::Native.gpu_core_profile_wait_dispatches(@handle, i),
          time_us: GPU::Native.gpu_core_profile_wait_time_us(@handle, i),
          gpu_us: gpu_us
        }
        i += 1
      end
      ary
    end

    def transfers
      count = GPU::Native.gpu_core_profile_transfer_count(@handle)
      ary = []
      i = 0
      while i < count
        ary << {
          bytes: GPU::Native.gpu_core_profile_transfer_bytes(@handle, i),
          time_us: GPU::Native.gpu_core_profile_transfer_time_us(@handle, i)
        }
        i += 1
      end
      ary
    end

    def clock
      GPU::Native.gpu_core_profile_clock_gpu(@handle) != 0 ? :gpu : :cpu
    end

    def time_us
      GPU::Native.gpu_core_profile_time_us(@handle)
    end

    def table
      s = GPU::Native.gpu_core_profile_table(@handle)
      GPU.raise_last if s == nil
      s
    end

    def to_s
      table
    end

    def trace
      s = GPU::Native.gpu_core_profile_trace(@handle)
      GPU.raise_last if s == nil
      s
    end

    def write_trace(path)
      if path.is_a?(String)
        raise ArgumentError, "string contains null byte" if path.include?("\0")
        GPU.raise_last if GPU::Native.gpu_core_profile_write_trace(@handle, path) != 0
        path
      else
        raise TypeError, "GPU::Profile#write_trace expects a String, got #{path.class}"
      end
    end

    def html
      s = GPU::Native.gpu_core_profile_html(@handle)
      GPU.raise_last if s == nil
      s
    end

    def write_html(path)
      if path.is_a?(String)
        raise ArgumentError, "string contains null byte" if path.include?("\0")
        GPU.raise_last if GPU::Native.gpu_core_profile_write_html(@handle, path) != 0
        path
      else
        raise TypeError, "GPU::Profile#write_html expects a String, got #{path.class}"
      end
    end

    def to_json
      s = GPU::Native.gpu_core_profile_to_json(@handle)
      GPU.raise_last if s == nil
      s
    end

    def write_json(path)
      if path.is_a?(String)
        raise ArgumentError, "string contains null byte" if path.include?("\0")
        GPU.raise_last if GPU::Native.gpu_core_profile_write_json(@handle, path) != 0
        path
      else
        raise TypeError, "GPU::Profile#write_json expects a String, got #{path.class}"
      end
    end

    def roofline
      avail = GPU::Native.gpu_core_profile_roofline_available(@handle) != 0
      nops = GPU::Native.gpu_core_profile_roofline_op_count(@handle)
      ops = []
      i = 0
      while i < nops
        bn = GPU::Native.gpu_core_profile_roofline_op_bottleneck(@handle, i)
        ops << {
          label: GPU::Native.gpu_core_profile_roofline_op_label(@handle, i),
          count: GPU::Native.gpu_core_profile_roofline_op_calls(@handle, i),
          time_us: GPU::Native.gpu_core_profile_roofline_op_time_us(@handle, i),
          bytes: GPU::Native.gpu_core_profile_roofline_op_bytes(@handle, i),
          bandwidth_gb_s: GPU::Native.gpu_core_profile_roofline_op_has_bw(@handle, i) != 0 ?
            GPU::Native.gpu_core_profile_roofline_op_bw_gb_s(@handle, i) : nil,
          bandwidth_ratio: GPU::Native.gpu_core_profile_roofline_op_has_ratio(@handle, i) != 0 ?
            GPU::Native.gpu_core_profile_roofline_op_ratio(@handle, i) : nil,
          bottleneck: bn ? bn.to_sym : nil,
          hint: GPU::Native.gpu_core_profile_roofline_op_hint(@handle, i)
        }
        i += 1
      end
      {
        available: avail,
        measured_bandwidth_gb_s: avail ? GPU::Native.gpu_core_profile_measured_bandwidth(@handle) : nil,
        measured_bandwidth_clock: avail ?
          (GPU::Native.gpu_core_profile_roofline_bw_clock_gpu(@handle) != 0 ? :gpu : :cpu) : nil,
        summary: {
          memory_bound: GPU::Native.gpu_core_profile_roofline_count(@handle, 1),
          launch_bound: GPU::Native.gpu_core_profile_roofline_count(@handle, 2),
          compute_bound: GPU::Native.gpu_core_profile_roofline_count(@handle, 3),
          unclassified: GPU::Native.gpu_core_profile_roofline_count(@handle, 0)
        },
        operations: ops
      }
    end

    def memory
      ng = GPU::Native.gpu_core_profile_gc_count(@handle)
      gcs = []
      i = 0
      while i < ng
        gcs << {
          reason: GPU::Native.gpu_core_profile_gc_reason(@handle, i).to_sym,
          start_us: GPU::Native.gpu_core_profile_gc_start_us(@handle, i),
          time_us: GPU::Native.gpu_core_profile_gc_time_us(@handle, i),
          bytes_before: GPU::Native.gpu_core_profile_gc_bytes_before(@handle, i),
          bytes_after: GPU::Native.gpu_core_profile_gc_bytes_after(@handle, i),
          bytes_freed: GPU::Native.gpu_core_profile_gc_bytes_freed(@handle, i),
          buffers_freed: GPU::Native.gpu_core_profile_gc_buffers_freed(@handle, i),
          graveyard_bytes: GPU::Native.gpu_core_profile_gc_graveyard_bytes(@handle, i)
        }
        i += 1
      end

      ns = GPU::Native.gpu_core_profile_alloc_site_count(@handle)
      sites = []
      i = 0
      while i < ns
        sites << {
          source: GPU::Native.gpu_core_profile_alloc_site_source(@handle, i),
          count: GPU::Native.gpu_core_profile_alloc_site_allocs(@handle, i),
          total_bytes: GPU::Native.gpu_core_profile_alloc_site_total_bytes(@handle, i),
          max_bytes: GPU::Native.gpu_core_profile_alloc_site_max_bytes(@handle, i),
          pool_hits: GPU::Native.gpu_core_profile_alloc_site_pool_hits(@handle, i),
          pool_misses: GPU::Native.gpu_core_profile_alloc_site_pool_misses(@handle, i)
        }
        i += 1
      end

      nm = GPU::Native.gpu_core_profile_mem_event_count(@handle)
      tl = []
      i = 0
      while i < nm
        tl << {
          time_us: GPU::Native.gpu_core_profile_mem_event_time_us(@handle, i),
          kind: GPU::Native.gpu_core_profile_mem_event_kind(@handle, i).to_sym,
          bytes: GPU::Native.gpu_core_profile_mem_event_bytes(@handle, i),
          live_bytes: GPU::Native.gpu_core_profile_mem_event_live_bytes(@handle, i),
          pool_bytes: GPU::Native.gpu_core_profile_mem_event_pool_bytes(@handle, i),
          total_bytes: GPU::Native.gpu_core_profile_mem_event_total_bytes(@handle, i),
          source: GPU::Native.gpu_core_profile_mem_event_source(@handle, i)
        }
        i += 1
      end

      nw = GPU::Native.gpu_core_profile_mem_warning_count(@handle)
      warns = []
      i = 0
      while i < nw
        warns << GPU::Native.gpu_core_profile_mem_warning(@handle, i)
        i += 1
      end

      {
        start_bytes: GPU::Native.gpu_core_profile_mem_start_bytes(@handle),
        end_bytes: GPU::Native.gpu_core_profile_mem_end_bytes(@handle),
        start_live_bytes: GPU::Native.gpu_core_profile_mem_start_live_bytes(@handle),
        end_live_bytes: GPU::Native.gpu_core_profile_mem_end_live_bytes(@handle),
        peak_bytes: GPU::Native.gpu_core_profile_mem_peak_bytes(@handle),
        peak_live_bytes: GPU::Native.gpu_core_profile_mem_peak_live_bytes(@handle),
        allocs: GPU::Native.gpu_core_profile_mem_allocs(@handle),
        frees: GPU::Native.gpu_core_profile_mem_frees(@handle),
        alloc_bytes: GPU::Native.gpu_core_profile_mem_alloc_bytes(@handle),
        pool_hits: GPU::Native.gpu_core_profile_mem_pool_hits(@handle),
        pool_misses: GPU::Native.gpu_core_profile_mem_pool_misses(@handle),
        pool_hit_rate: GPU::Native.gpu_core_profile_mem_has_pool_hit_rate(@handle) != 0 ?
          GPU::Native.gpu_core_profile_mem_pool_hit_rate(@handle) : nil,
        gc_count: ng,
        gc_total_us: GPU::Native.gpu_core_profile_gc_total_us(@handle),
        gc_max_us: GPU::Native.gpu_core_profile_gc_max_us(@handle),
        gc_events: gcs,
        alloc_sites: sites,
        timeline: tl,
        warnings: warns
      }
    end

    def inspect
      s = GPU::Native.gpu_core_profile_inspect(@handle)
      GPU.raise_last if s == nil
      s
    end
  end

  def self.profiling?
    GPU::Native.gpu_core_profiling != 0
  end

  def self.measured_bandwidth
    GPU::Native.gpu_core_measured_bandwidth_valid != 0 ? GPU::Native.gpu_core_measured_bandwidth : nil
  end

  def self.measure_bandwidth(bytes: 4 << 20, iterations: 10, timestamps: true)
    unless bytes.is_a?(Integer) && int64?(bytes)
      raise TypeError, "GPU.measure_bandwidth: bytes must be an Integer, got #{bytes.class}"
    end
    unless iterations.is_a?(Integer) && int64?(iterations)
      raise TypeError, "GPU.measure_bandwidth: iterations must be an Integer, got #{iterations.class}"
    end
    raise_last if GPU::Native.gpu_core_measure_bandwidth(bytes, iterations, timestamps ? 1 : 0) != 0
    {
      bytes: GPU::Native.gpu_core_bw_last_bytes,
      transferred_bytes: GPU::Native.gpu_core_bw_last_transferred,
      iterations: GPU::Native.gpu_core_bw_last_iterations,
      time_us: GPU::Native.gpu_core_bw_last_time_us,
      bandwidth_gb_s: GPU::Native.gpu_core_bw_last_valid != 0 ? GPU::Native.gpu_core_bw_last_gb_s : nil,
      clock: GPU::Native.gpu_core_bw_last_clock_gpu != 0 ? :gpu : :cpu
    }
  end

  def self.counters
    raise_last if GPU::Native.gpu_core_counters_query != 0
    count = GPU::Native.gpu_core_counters_count
    list = []
    i = 0
    while i < count
      list << {
        index: GPU::Native.gpu_core_counters_index(i),
        name: GPU::Native.gpu_core_counters_name(i),
        category: GPU::Native.gpu_core_counters_category(i),
        description: GPU::Native.gpu_core_counters_description(i),
        unit: GPU::Native.gpu_core_counters_unit(i).to_sym,
        scope: GPU::Native.gpu_core_counters_scope(i).to_sym,
        storage: GPU::Native.gpu_core_counters_storage(i).to_sym
      }
      i += 1
    end
    {
      supported: GPU::Native.gpu_core_counters_supported != 0,
      extension: "VK_KHR_performance_query",
      sampling: false,
      reason: GPU::Native.gpu_core_counters_reason,
      count: count,
      counters: list
    }
  end

  def self.profile(timestamps: :__gpu_profile_default__, bandwidth: false)
    raise ArgumentError, "GPU.profile needs a block: GPU.profile { ... }" unless block_given?
    ts_given = timestamps == :__gpu_profile_default__ ? 0 : 1
    ts_want = (ts_given == 0 || timestamps) ? 1 : 0
    if bandwidth && measured_bandwidth.nil?
      if GPU::Native.gpu_core_profile_depth > 0
        raise ArgumentError,
              "GPU.profile(bandwidth: true) cannot run the bandwidth probe inside another GPU.profile block"
      end
      measure_bandwidth(timestamps: ts_want != 0)
    end
    raise_last if GPU::Native.gpu_core_profile_open(ts_given, ts_want) != 0
    ok = false
    handle = nil
    begin
      yield
      raise_last if GPU::Native.gpu_core_profile_finish_block != 0
      ok = true
    ensure
      handle = GPU::Native.gpu_core_profile_close(ok ? 1 : 0)
    end
    raise_last if handle == nil
    Profile.wrap(handle)
  end

  def self.bench_stats_hash(handle, is_gpu)
    count = GPU::Native.gpu_core_bench_samples(handle, is_gpu)
    times = []
    i = 0
    while i < count
      times << GPU::Native.gpu_core_bench_time_us_at(handle, is_gpu, i)
      i += 1
    end
    {
      samples: count,
      mean_us: GPU::Native.gpu_core_bench_mean_us(handle, is_gpu),
      stddev_us: GPU::Native.gpu_core_bench_stddev_us(handle, is_gpu),
      min_us: GPU::Native.gpu_core_bench_min_us(handle, is_gpu),
      median_us: GPU::Native.gpu_core_bench_median_us(handle, is_gpu),
      max_us: GPU::Native.gpu_core_bench_max_us(handle, is_gpu),
      times_us: times
    }
  end
  private_class_method :bench_stats_hash

  def self.benchmark(n: 100, warmup: 5, timestamps: true)
    raise ArgumentError, "GPU.benchmark needs a block: GPU.benchmark { ... }" unless block_given?
    unless n.is_a?(Integer) && int64?(n)
      raise TypeError, "GPU.benchmark: n must be an Integer, got #{n.class}"
    end
    unless warmup.is_a?(Integer) && int64?(warmup)
      raise TypeError, "GPU.benchmark: warmup must be an Integer, got #{warmup.class}"
    end
    raise_last if GPU::Native.gpu_core_bench_begin(n, warmup, timestamps ? 1 : 0) != 0
    ok = false
    begin
      w = 0
      while w < warmup
        yield
        raise_last if GPU::Native.gpu_core_bench_warmup_done != 0
        w += 1
      end
      i = 0
      while i < n
        GPU::Native.gpu_core_bench_iter_begin
        yield
        raise_last if GPU::Native.gpu_core_bench_iter_end(i) != 0
        i += 1
      end
      ok = true
    ensure
      GPU::Native.gpu_core_bench_abort unless ok
    end
    handle = GPU::Native.gpu_core_bench_finish
    raise_last if handle == nil
    begin
      summary = GPU::Native.gpu_core_bench_to_s(handle)
      raise_last if summary == nil
      has_gpu = GPU::Native.gpu_core_bench_has_gpu(handle) != 0
      result = BenchmarkResult.new(summary)
      result[:n] = GPU::Native.gpu_core_bench_n(handle)
      result[:warmup] = GPU::Native.gpu_core_bench_warmup(handle)
      result[:device] = GPU::Native.gpu_core_bench_device(handle)
      result[:clock] = has_gpu ? :gpu : :cpu
      result[:cpu] = bench_stats_hash(handle, 0)
      result[:gpu] = has_gpu ? bench_stats_hash(handle, 1) : nil
      result
    ensure
      GPU::Native.gpu_core_bench_release(handle)
    end
  end

  Native.gpu_core_set_collect(method(:collect))

  # Spinel runs no final functions of gems, as mruby does. The device goes at
  # the end of the program; a buffer released after that frees its host
  # record only (gpu_core_buffer_release).
  at_exit { Native.gpu_core_shutdown }
end
