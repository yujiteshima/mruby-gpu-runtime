MRuby::Gem::Specification.new('mruby-gpu-runtime') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.1.0'
  spec.summary = 'Vulkan Compute runtime shared by mruby GPU gems: device, buffers, batched dispatch'

  # Only dependency is the Vulkan loader.
  spec.linker.libraries << 'vulkan'

  # The core (src/core/, gpu_core.h): plain C with no mruby header, under the
  # binding for mruby in src/ and the binding for Spinel (docs/spinel.md).
  # mruby compiles src/*.c by itself; the core is added.
  spec.cc.include_paths << File.join(dir, 'src/core')
  spec.objs += Dir.glob(File.join(dir, 'src/core/*.c')).map { |f|
    objfile(f.relative_path_from(dir).pathmap("#{build_dir}/%X"))
  }
  spec.export_include_paths << File.join(dir, 'src/core')

  # The tests are test/*.rb. mruby reads test/**/*.rb by default, and
  # test/spinel/ holds the programs that `spin test` runs on the binding for
  # Spinel (test/spinel/README.md).
  spec.test_rbfiles = Dir.glob(File.join(dir, 'test/*.rb')).sort

  # gpu_runtime.h is for the gems built on this one. mruby 4.0 adds a
  # dependency's include/ only to the gems that list it directly, so export it
  # explicitly: mruby-gpu-kernel reaches it through mruby-gpu-narray.
  spec.export_include_paths << File.join(File.dirname(File.expand_path(__FILE__)), 'include')
end
