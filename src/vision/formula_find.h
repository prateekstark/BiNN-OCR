// Finds display formulas on page images from the ink itself: signs that only formulas have (equals signs, fraction
// bars, tall operators) and the ink that stands next to them, outside the lines of running text.
#pragma once
#include <utility>
#include <vector>

#include "structure/reading_order.h"
#include "vision/line_detect.h"

namespace binnocr {

// `prose` marks the boxes that hold running text; their ink is ignored. `line_h` is the usual height of a text line.
std::vector<LineBox> find_display_formulas(const GrayImage& img, const std::vector<LineBox>& boxes,
                                           const std::vector<char>& prose, float line_h);

// Joins boxes that stand on one row with less than about one line height between them.
// `keep[i]` stays true for boxes that are still in use; a grown box has `grown[i]` set and must be read again.
void merge_row_pieces(std::vector<LineBox>& boxes, const std::vector<char>& prose, float line_h, std::vector<char>& keep, std::vector<char>& grown);

// Horizontal ranges of the equations inside a line of running text, found from their equals signs. Ranges are in page
// pixels, sorted, and do not overlap.
std::vector<std::pair<float, float>> find_inline_formulas(const GrayImage& img, const LineBox& line, float line_h);

}  // namespace binnocr
