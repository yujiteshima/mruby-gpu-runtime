/* binding_test.h -- the part of this gem that is written as the binding of a
 * gem with a core (binding_test.c). */
#ifndef BINDING_TEST_H
#define BINDING_TEST_H

#include <mruby.h>

/* Defines the functions of binding_test.c in `t`, the module GPURuntimeTest. */
void binding_test_init(mrb_state *mrb, struct RClass *t);

#endif
