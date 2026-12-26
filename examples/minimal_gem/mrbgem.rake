MRuby::Gem::Specification.new('mruby-gpu-scale') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.1.0'
  spec.summary = 'Minimal sample GPU gem: scales a float32 buffer on Vulkan via mruby-gpu-runtime'

  # mruby-gpu-runtime is on mgem-list, so its name is enough.
  # The include path (gpu_runtime.h) and the Vulkan loader come with it.
  spec.add_dependency 'mruby-gpu-runtime'

  # No include paths, extra sources, or build steps are needed for the shader:
  # src/shader/scale_spv.h is committed and included by relative path from
  # src/gpu_scale.c, so building this gem does not need glslangValidator.
end
