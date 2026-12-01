# Regenerate the embedded SPIR-V after editing a shader:  make -C test/capi/shader
# The generated headers are committed, so building the test gem needs no
# glslangValidator.
#
# Use glslang 16.6.0, the GLSLANG_VERSION of .github/workflows/ci.yml. CI makes
# the headers again with that version and fails if they differ from the commit.
GLSLANG ?= glslangValidator

# One header for every .comp here.
all: $(patsubst %.comp,../src/%_spv.h,$(wildcard *.comp))

../src/%_spv.h: %.comp
	$(GLSLANG) -V --vn $*_spv $< -o $@

.PHONY: all
