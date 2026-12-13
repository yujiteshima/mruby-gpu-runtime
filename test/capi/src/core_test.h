/* core_test.h -- the part of this gem that goes past gpu_runtime.h
 * (core_test.c). */
#ifndef CORE_TEST_H
#define CORE_TEST_H

#include <mruby.h>

/* Defines the functions and constants of core_test.c in `t`, the module
 * GPURuntimeTest. */
void core_test_init(mrb_state *mrb, struct RClass *t);

#endif
