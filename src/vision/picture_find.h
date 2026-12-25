// Pictures on page images: photographs, charts, drawings, stamps and signatures, found as large connected ink that is not text.
#pragma once
#include <vector>

#include "vision/line_detect.h"

namespace binnocr {

struct PictureBox {
    float x0, y0, x1, y1;
    bool bar = false;  // one solid upright rectangle: may be the bar of a chart
    bool photo = false;  // mostly ink: a photograph or a painted area, not a drawing
};

// `text` holds the lines that were read with confidence, `tables` the tables of the page; both in pixels of `img`.
std::vector<PictureBox> find_pictures(const GrayImage& img, const std::vector<PictureBox>& text, const std::vector<PictureBox>& tables);

}  // namespace binnocr
