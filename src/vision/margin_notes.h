// Notes beside the text of a scanned page: names and dates in the margin of law reports, line letters, line numbers.
#pragma once
#include <vector>

#include "structure/reading_order.h"
#include "vision/line_detect.h"

namespace binnocr {

// The left and right edge of the only column of a page. They may lean a little: x = a + b * y.
struct TextEdges {
    bool found = false;
    float la = 0.f, lb = 0.f, ra = 0.f, rb = 0.f;
    float h = 0.f;  // usual height of a line
    float top = 1e9f, bottom = -1e9f;  // of the rows as wide as the column
    float left(float y) const { return la + lb * y; }
    float right(float y) const { return ra + rb * y; }
};

// Needs at least ten long rows, of which many share both edges, as in justified text.
TextEdges find_text_edges(const std::vector<LineBox>& lines, float page_width);

// Gives notes in the margin the role "margin". A note that the line finder joined to a line of the text is cut off at the edge.
void mark_margin_notes(const GrayImage& img, std::vector<LineBox>& lines);

}  // namespace binnocr
