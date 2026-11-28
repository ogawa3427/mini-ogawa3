#pragma once
#include <stdlib.h>
#define MALLOC_CAP_INTERNAL 0
#define MALLOC_CAP_8BIT 0
static inline void* heap_caps_malloc(size_t n, int) { return malloc(n); }
static inline void* ps_malloc(size_t n) { return malloc(n); }
