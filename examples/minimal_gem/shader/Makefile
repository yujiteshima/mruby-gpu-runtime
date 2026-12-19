# After editing a shader: make -C shader, with glslang 16.6.0, the
# GLSLANG_VERSION of .github/workflows/ci.yml. Commit the headers.
GLSLANG ?= glslangValidator

all: $(patsubst %.comp,../src/shader/%_spv.h,$(wildcard *.comp))

../src/shader/%_spv.h: %.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --vn gpu_scale_$*_spv $< -o $@

.PHONY: all
