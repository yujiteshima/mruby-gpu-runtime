# The gem behind the C API section of test/runtime_test.rb. It is also the
# smallest gem written on gpu_runtime.h: read src/capi_test.c next to the
# usage example in the header. src/core_test.c is for the tests alone: it
# goes past the header, to the core. src/binding_test.c is written as the
# binding of a gem with a core: the core, and the two functions of the
# header for such a gem.
MRuby::Gem::Specification.new('mruby-gpu-runtime-capi-test') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.summary = 'Test bindings for the C API of mruby-gpu-runtime'

  spec.add_dependency 'mruby-gpu-runtime'

  # Where mruby counts memory outside its heap, src/core_test.c reads the
  # count (GPURuntimeTest.external_bytes). The runtime's mrbgem.rake looks for
  # the function on its own, and the tests compare the two.
  gc_h = File.join(MRUBY_ROOT, 'include/mruby/gc.h')
  if File.file?(gc_h) && File.read(gc_h).include?('mrb_gc_adjust_memory_usage')
    spec.cc.defines << 'GPU_MRB_HAS_GC_ADJUST_MEMORY_USAGE=1'
  end
end
