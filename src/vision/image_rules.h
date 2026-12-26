// Ruling lines and table cells on page images, in the form the table builder (structure/rule_table.h) expects.
#pragma once
#include <vector>

#include "structure/rule_table.h"
#include "vision/line_detect.h"

namespace binnocr {

// Straight horizontal and vertical lines, and the edges of filled bands (shaded header rows), in pixels.
std::vector<TRule> detect_image_rules(const GrayImage& img);

// Cuts a line box into cells: at vertical rules, and at white gaps wider than `min_gap` pixels.
std::vector<LineBox> split_line_cells(const GrayImage& img, const LineBox& line, const std::vector<TRule>& rules, float min_gap);

}  // namespace binnocr
