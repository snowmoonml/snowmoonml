#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The caller releases the returned PNG with snowmoon_free_plot. */
unsigned char* snowmoon_line_plot(const double* values, size_t count, int* png_size);
void snowmoon_free_plot(unsigned char* png);

#ifdef __cplusplus
}
#endif
