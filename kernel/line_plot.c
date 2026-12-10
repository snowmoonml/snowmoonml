#include "line_plot.h"

#include <gd.h>
#include <gdfontl.h>
#include <math.h>
#include <stdio.h>

unsigned char* snowmoon_line_plot(const double* values, size_t count, int* png_size)
{
    enum { width = 560, height = 290, left = 100, right = 538, top = 22, bottom = 254 };
    gdImagePtr image = gdImageCreateTrueColor(width, height);
    if (!image) return NULL;

    const int background = gdTrueColor(250, 251, 253);
    const int grid = gdTrueColor(219, 225, 234);
    const int text = gdTrueColor(60, 75, 96);
    const int series = gdTrueColor(63, 101, 161);
    gdFontPtr font = gdFontGetLarge();
    gdImageFilledRectangle(image, 0, 0, width - 1, height - 1, background);

    double low = values[0];
    double high = values[0];
    for (size_t i = 1; i < count; ++i)
    {
        if (values[i] < low) low = values[i];
        if (values[i] > high) high = values[i];
    }

    const double range = high - low;
    const double scale = isfinite(range) ? 1.0 : fmax(fabs(low), fabs(high));
    const double scaled_low = low / scale;
    const double scaled_range = high / scale - scaled_low;
    const int y_ticks = low == high ? 1 : 5;
    for (int tick = 0; tick < y_ticks; ++tick)
    {
        const double fraction = y_ticks == 1 ? 0.5 : tick / 4.0;
        const int y = bottom - (int)round(fraction * (bottom - top));
        const double value = fraction * high + (1.0 - fraction) * low;
        unsigned char label[32];
        snprintf((char*)label, sizeof(label), "%.5g", value);
        int label_width = 0;
        for (const unsigned char* p = label; *p; ++p) label_width += font->w;
        gdImageLine(image, left, y, right, y, grid);
        gdImageString(image, font, left - 8 - label_width, y - font->h / 2, label, text);
    }
    gdImageLine(image, left, top, left, bottom, grid);
    gdImageLine(image, left, bottom, right, bottom, grid);

    const size_t x_ticks = count < 5 ? count : 5;
    for (size_t tick = 0; tick < x_ticks; ++tick)
    {
        const size_t index = tick * (count - 1) / (x_ticks - 1);
        const int x = left + (int)round((double)index / (count - 1) * (right - left));
        unsigned char label[32];
        const int length = snprintf((char*)label, sizeof(label), "%zu", index + 1);
        gdImageLine(image, x, bottom, x, bottom + 5, grid);
        gdImageString(image, font, x - length * font->w / 2, bottom + 9, label, text);
    }

    gdImageSetAntiAliased(image, series);
    int previous_x = left, previous_y = bottom;
    for (size_t i = 0; i < count; ++i)
    {
        const double fraction = scaled_range == 0 ? 0.5 : (values[i] / scale - scaled_low) / scaled_range;
        const int x = left + (int)round((double)i / (count - 1) * (right - left));
        const int y = bottom - (int)round(fraction * (bottom - top));
        if (i) gdImageLine(image, previous_x, previous_y, x, y, gdAntiAliased);
        previous_x = x;
        previous_y = y;
    }

    unsigned char* png = gdImagePngPtr(image, png_size);
    gdImageDestroy(image);
    return png;
}

void snowmoon_free_plot(unsigned char* png)
{
    gdFree(png);
}
